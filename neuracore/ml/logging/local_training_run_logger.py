"""Training logger that reports a local training run to the Neuracore backend.

Each compute licence of an organization covers one training run at a time, in
the cloud or on the user's own machine. A local run registers with the backend
when it logs its first metrics, then sends a heartbeat that carries the metrics
logged since the last heartbeat that got through. Training pauses while the
backend cannot be reached and stops when the backend refuses the run.
"""

import logging
import math
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

import numpy as np
import requests
import torch
from neuracore_types import LocalTrainingJobRequest, TrainingJobStatus

import neuracore as nc
from neuracore.core.auth import get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import API_URL
from neuracore.core.exceptions import (
    AuthenticationError,
    ComputeLicenceError,
    ServerUnreachableError,
    TrainingRunError,
)
from neuracore.core.utils.http_errors import extract_error_detail, extract_error_type
from neuracore.core.utils.http_session import thread_local_session
from neuracore.core.utils.training_input_args_validation import get_algorithm_id
from neuracore.ml.logging.cloud_training_logger import (
    METRICS_SYNC_INTERVAL_SECONDS,
    metrics_body,
)
from neuracore.ml.logging.training_logger import TrainingLogger

if TYPE_CHECKING:
    from neuracore.ml.logging.tensorboard_training_logger import (
        TensorboardTrainingLogger,
    )

logger = logging.getLogger(__name__)

PAUSED_MESSAGE = (
    "Training paused: the Neuracore server cannot be reached. Training continues "
    "once the server answers."
)
RESUMED_MESSAGE = "Training resumed: the Neuracore server answered."
COMPUTE_LICENCE_ERROR_TYPE = "INSUFFICIENT_COMPUTE_LICENCES"
COMPUTE_LICENCE_MESSAGE = (
    "Your organization has no free compute licence. Open the Neuracore web app "
    "or contact us to get more licences."
)
NETWORK_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def raise_for_backend_reply(response: requests.Response) -> None:
    """Raise the error a backend reply about a local training run stands for.

    Raises:
        ServerUnreachableError: The backend answered with a server error or was
            too busy to answer.
        ComputeLicenceError: Every compute licence of the organization is in use.
        TrainingRunError: The backend refused the call for any other reason.
    """
    if response.ok:
        return
    status_code = response.status_code
    if status_code >= 500 or status_code == HTTPStatus.TOO_MANY_REQUESTS:
        raise ServerUnreachableError(
            f"The Neuracore server answered with status {status_code}."
        )
    if extract_error_type(response) == COMPUTE_LICENCE_ERROR_TYPE:
        raise ComputeLicenceError(COMPUTE_LICENCE_MESSAGE)
    raise TrainingRunError(
        "The Neuracore server refused the local training run with status "
        f"{status_code}: {extract_error_detail(response)}"
    )


class LocalTrainingRunClient:
    """Calls the Neuracore backend about one local training run.

    Each call returns when the backend accepts it, and raises the errors of
    raise_for_backend_reply otherwise. A call that cannot reach the backend
    raises ServerUnreachableError.
    """

    def __init__(
        self,
        algorithm_id: str | None,
        algorithm_name: str | None,
        create_request: Callable[[str], LocalTrainingJobRequest],
    ):
        """Initialize the client.

        Args:
            algorithm_id: ID of the run's algorithm, or None to find it by name.
            algorithm_name: Name of the run's algorithm on Neuracore.
            create_request: Builds the request that creates the training job of
                the run, from the ID of its algorithm.
        """
        self._algorithm_id = algorithm_id
        self._algorithm_name = algorithm_name
        self._create_request = create_request
        self._training_job_url: str | None = None

    def register(self) -> None:
        """Create the training job of the run."""
        org_id = get_current_org()
        algorithm_id = self._algorithm_id or self._find_algorithm_id(org_id)
        response = self._call_backend(
            "POST",
            f"{API_URL}/org/{org_id}/training/local-jobs",
            self._create_request(algorithm_id).model_dump(mode="json"),
        )
        training_job_id = response.json()["id"]
        self._training_job_url = (
            f"{API_URL}/org/{org_id}/training/jobs/{training_job_id}"
        )

    # Not api.training._get_algorithms: that raises plain requests errors, while
    # this goes through _call_backend, so the run pauses while the backend is down.
    # Shared first: a Hydra run trains the packaged algorithm, whatever the
    # organization uploaded under the same name.
    def _find_algorithm_id(self, org_id: str) -> str:
        """Find the ID of the uploaded algorithm that has the run's algorithm name.

        Raises:
            TrainingRunError: No algorithm with that name is uploaded to Neuracore.
        """
        algorithms = [
            algorithm
            for shared in ("true", "false")
            for algorithm in self._call_backend(
                "GET", f"{API_URL}/org/{org_id}/algorithms?shared={shared}"
            ).json()
        ]
        assert self._algorithm_name is not None, "a run without an ID has a name"
        algorithm_id = get_algorithm_id(self._algorithm_name, algorithms)
        if algorithm_id is None:
            raise TrainingRunError(
                f"No algorithm named {self._algorithm_name} is uploaded to "
                "Neuracore, so this local run cannot be recorded. Upload the "
                "algorithm to train it locally."
            )
        return algorithm_id

    def send_heartbeat(self, scalars: dict[str, dict[int, float]]) -> None:
        """Tell the backend the run is alive and hand it the new scalars."""
        # JSON cannot carry NaN or infinity, so those values stay in TensorBoard.
        finite_scalars = {
            name: {
                step: value for step, value in points.items() if math.isfinite(value)
            }
            for name, points in scalars.items()
        }
        self._call_backend(
            "PUT", f"{self._training_job_url}/metrics", metrics_body(finite_scalars)
        )

    def end(self, status: TrainingJobStatus, error: str | None) -> None:
        """Report the status the run ended on, with the error of a failed run."""
        body: dict[str, Any] = {"status": status.value}
        if error is not None:
            body["error"] = error
        self._call_backend("PUT", f"{self._training_job_url}/update", body)

    def _call_backend(
        self, method: str, url: str, body: dict[str, Any] | None = None
    ) -> requests.Response:
        """Send one request, logging in again when needed, and check its reply."""
        if not get_auth().is_authenticated:
            nc.login()
        response = self._request(method, url, body)
        if response.status_code == HTTPStatus.UNAUTHORIZED:
            nc.login()
            response = self._request(method, url, body)
        raise_for_backend_reply(response)
        return response

    def _request(
        self, method: str, url: str, body: dict[str, Any] | None
    ) -> requests.Response:
        """Send one request, raising ServerUnreachableError on a network error."""
        headers = get_auth().get_headers()
        try:
            return thread_local_session(retry_transient=True).request(
                method, url, headers=headers, json=body
            )
        except NETWORK_ERRORS as error:
            raise ServerUnreachableError(
                f"Could not reach the Neuracore server: {error}"
            ) from error


def how_training_stopped() -> tuple[TrainingJobStatus, str | None]:
    """Return the final status, and the traceback of a failed run."""
    # The trainer closes its logger in a finally block, where sys.exc_info()
    # holds the exception that is stopping training, if there is one.
    error = sys.exc_info()[1]
    if error is None:
        return TrainingJobStatus.COMPLETED, None
    if isinstance(error, KeyboardInterrupt):
        return TrainingJobStatus.CANCELLED, None
    return TrainingJobStatus.FAILED, "".join(traceback.format_exception(error))


class LocalTrainingRunLogger(TrainingLogger):
    """Logs to TensorBoard and reports the local training run to the backend.

    The first scalar registers the run. A background thread then sends a
    heartbeat every interval with the scalars logged since the last heartbeat
    that got through. Logging a scalar blocks while the backend cannot be
    reached, which pauses training, and raises once the backend refuses the run.
    """

    def __init__(
        self,
        tensorboard_logger: "TensorboardTrainingLogger",
        client: LocalTrainingRunClient,
        heartbeat_interval: float = METRICS_SYNC_INTERVAL_SECONDS,
    ):
        """Initialize the logger.

        Args:
            tensorboard_logger: Logger that writes everything to TensorBoard.
            client: Client that reports the run to the backend.
            heartbeat_interval: Seconds between heartbeats, and between attempts
                to reach the backend while training is paused.
        """
        self._tensorboard_logger = tensorboard_logger
        self._client = client
        self._heartbeat_interval = heartbeat_interval
        self._registered = False
        self._unsent_scalars: dict[str, dict[int, float]] = {}
        self._unsent_scalars_lock = threading.Lock()
        # Cleared while heartbeats cannot reach the backend.
        self._backend_answering = threading.Event()
        self._backend_answering.set()
        self._refusal: Exception | None = None
        self._stop_heartbeats = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    @property
    def supports_histograms(self) -> bool:
        """Whether the TensorBoard logger persists histograms."""
        return self._tensorboard_logger.supports_histograms

    def log_scalar(self, name: str, value: float, step: int) -> None:
        """Log a scalar to TensorBoard and keep it for the next heartbeat."""
        if not self._registered:
            self._register()
        self._wait_while_backend_unreachable()
        if self._refusal is not None:
            raise self._refusal
        with self._unsent_scalars_lock:
            self._unsent_scalars.setdefault(name, {})[step] = value
        self._tensorboard_logger.log_scalar(name, value, step)

    def log_image(
        self,
        name: str,
        image: np.ndarray | torch.Tensor,
        step: int,
        dataformats: str = "CHW",
    ) -> None:
        """Log an image to TensorBoard."""
        self._tensorboard_logger.log_image(name, image, step, dataformats)

    def log_images(
        self,
        name: str,
        images: np.ndarray | torch.Tensor,
        step: int,
        dataformats: str = "NCHW",
    ) -> None:
        """Log a grid of images to TensorBoard."""
        self._tensorboard_logger.log_images(name, images, step, dataformats)

    def log_histogram(
        self,
        name: str,
        values: np.ndarray | torch.Tensor | Mapping[str, torch.Tensor],
        step: int,
    ) -> None:
        """Log a histogram, or one per tensor of a mapping, to TensorBoard."""
        self._tensorboard_logger.log_histogram(name, values, step)

    def log_text(self, name: str, text: str, step: int) -> None:
        """Log text to TensorBoard."""
        self._tensorboard_logger.log_text(name, text, step)

    def log_hyperparameters(self, hparams: dict[str, Any]) -> None:
        """Log hyperparameters to TensorBoard."""
        self._tensorboard_logger.log_hyperparameters(hparams)

    def log_model_graph(
        self, model: torch.nn.Module, input_to_model: torch.Tensor | None = None
    ) -> None:
        """Log the model graph to TensorBoard."""
        self._tensorboard_logger.log_model_graph(model, input_to_model)

    def flush(self) -> None:
        """Flush pending TensorBoard writes to disk."""
        self._tensorboard_logger.flush()

    def close(self) -> None:
        """End the run with the status training stopped on, then close TensorBoard."""
        try:
            if self._registered:
                self._end_run()
        finally:
            self._tensorboard_logger.close()

    def _register(self) -> None:
        """Register the run, retrying while the backend cannot be reached."""
        paused = False
        while True:
            try:
                self._client.register()
                break
            except ServerUnreachableError:
                if not paused:
                    logger.warning(PAUSED_MESSAGE)
                    paused = True
                time.sleep(self._heartbeat_interval)
        if paused:
            logger.info(RESUMED_MESSAGE)
        self._registered = True
        self._heartbeat_thread = threading.Thread(
            target=self._send_heartbeats, daemon=True
        )
        self._heartbeat_thread.start()

    def _wait_while_backend_unreachable(self) -> None:
        """Pause training until a heartbeat reaches the backend again."""
        if self._backend_answering.is_set():
            return
        logger.warning(PAUSED_MESSAGE)
        self._backend_answering.wait()
        if self._refusal is None:
            logger.info(RESUMED_MESSAGE)

    def _send_heartbeats(self) -> None:
        """Send a heartbeat every interval until the run ends or is refused."""
        while not self._stop_heartbeats.wait(self._heartbeat_interval):
            self._send_heartbeat()
            if self._refusal is not None:
                return

    def _send_heartbeat(self) -> None:
        """Send the unsent scalars, keeping them when the backend is unreachable."""
        with self._unsent_scalars_lock:
            scalars, self._unsent_scalars = self._unsent_scalars, {}
        try:
            self._client.send_heartbeat(scalars)
        except ServerUnreachableError:
            with self._unsent_scalars_lock:
                for name, points in scalars.items():
                    self._unsent_scalars[name] = {
                        **points,
                        **self._unsent_scalars.get(name, {}),
                    }
            self._backend_answering.clear()
            return
        except Exception as error:
            self._refusal = error
        self._backend_answering.set()

    def _end_run(self) -> None:
        """Let a heartbeat being sent finish, then send the last scalars and end."""
        self._stop_heartbeats.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join()
        status, error = how_training_stopped()
        if self._refusal is None:
            self._send_heartbeat()
        if self._refusal is not None and status is TrainingJobStatus.COMPLETED:
            logger.error("The Neuracore server refused the run: %s", self._refusal)
            status, error = TrainingJobStatus.FAILED, str(self._refusal)
        try:
            self._client.end(status, error)
        except (AuthenticationError, TrainingRunError, ComputeLicenceError):
            logger.warning(
                "Could not report the end of the local training run.", exc_info=True
            )
