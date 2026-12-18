"""Client that reports a local training run to Neuracore.

One compute license lets an organization run one local training run at a time.
The run registers as a training job, then reports its metrics, and a report
with no metrics is the heartbeat that keeps the license. While Neuracore cannot
be reached, the client tries again until the lease of the license has passed.
"""

import logging
import math
import re
import time
from collections.abc import Callable
from functools import partial
from http import HTTPStatus
from typing import Any, TypeVar
from uuid import uuid4

import requests
from neuracore_types import (
    LOCAL_TRAINING_RUN_LEASE_SECONDS,
    LocalTrainingJobRequest,
    TrainingJobStatus,
)

import neuracore as nc
from neuracore.core.auth import get_auth
from neuracore.core.const import API_URL
from neuracore.core.exceptions import (
    AuthenticationError,
    ComputeLicenseError,
    LocalTrainingRunUnreachableError,
    ServerUnreachableError,
    TrainingRunError,
)
from neuracore.core.utils.http_errors import extract_error_detail, extract_error_type
from neuracore.core.utils.http_session import thread_local_session
from neuracore.core.utils.training_input_args_validation import get_algorithm_id
from neuracore.ml.logging.cloud_training_logger import metrics_body

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_SECONDS = 30
"""Seconds between two reports, and between two tries to reach Neuracore.

Well under the lease, so that a few lost reports do not lapse the license.
"""
INSUFFICIENT_COMPUTE_LICENSES = "INSUFFICIENT_COMPUTE_LICENSES"
_LEASE_MINUTES = LOCAL_TRAINING_RUN_LEASE_SECONDS // 60
COMPUTE_LICENSE_MESSAGE = (
    "All compute licenses of your organization are in use. A stopped run frees "
    f"its license within {_LEASE_MINUTES} minutes. To get more licenses, upgrade "
    "your plan in the Neuracore web app or contact Neuracore."
)
UNREACHABLE_MESSAGE = (
    f"Training stopped: Neuracore could not be reached for {_LEASE_MINUTES} "
    "minutes, so the compute license of this run has lapsed."
)
PAUSED_MESSAGE = (
    "Training paused: Neuracore cannot be reached. Training continues when "
    "Neuracore answers."
)
RESUMED_MESSAGE = "Training resumed: Neuracore answered."
RUN_REPORT_PARAMS = {"run_report": "true"}
NETWORK_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)

# The login raises a failed API key check with the status only in its message.
LOGIN_STATUS_PATTERN = re.compile(r"HTTP (\d{3})")

Result = TypeVar("Result")


def _is_unanswered_status(status_code: int) -> bool:
    """Return whether a status means that Neuracore could not answer the call."""
    return (
        status_code >= HTTPStatus.INTERNAL_SERVER_ERROR
        or status_code == HTTPStatus.TOO_MANY_REQUESTS
    )


def _is_unanswered_login(error: AuthenticationError) -> bool:
    """Return whether a login failed because Neuracore could not answer it."""
    cause = error.__cause__ or error.__context__
    if isinstance(cause, NETWORK_ERRORS):
        return True
    response = getattr(cause, "response", None)
    if response is not None:
        return _is_unanswered_status(response.status_code)
    status = LOGIN_STATUS_PATTERN.search(str(error))
    return status is not None and _is_unanswered_status(int(status.group(1)))


def raise_for_backend_reply(response: requests.Response) -> None:
    """Raise the error that a reply about a local training run stands for.

    Raises:
        ServerUnreachableError: Neuracore answered with a server error or was
            too busy to answer.
        ComputeLicenseError: All compute licenses of the organization are in use.
        TrainingRunError: Neuracore refused the call for a different reason.
    """
    if response.ok:
        return
    status_code = response.status_code
    if _is_unanswered_status(status_code):
        raise ServerUnreachableError(f"Neuracore answered with status {status_code}.")
    if extract_error_type(response) == INSUFFICIENT_COMPUTE_LICENSES:
        raise ComputeLicenseError(COMPUTE_LICENSE_MESSAGE)
    raise TrainingRunError(
        f"Neuracore refused the local training run with status {status_code}: "
        f"{extract_error_detail(response)}"
    )


def _is_missing_route(response: requests.Response) -> bool:
    """Return whether a reply is the 404 of a backend that has no such route."""
    if response.status_code != HTTPStatus.NOT_FOUND:
        return False
    try:
        body = response.json()
    except ValueError:
        return True
    return not (isinstance(body, dict) and isinstance(body.get("detail"), dict))


class LocalTrainingRunClient:
    """Calls Neuracore about one local training run.

    The client keeps the time of the last answer that Neuracore accepted. That
    time starts when the client is made. A process that takes over a registered
    run gives its job ID and the time of the last answer it knows of.
    """

    def __init__(
        self,
        org_id: str,
        job_id: str | None = None,
        last_answer_time: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """Initialize the client.

        Args:
            org_id: ID of the organization the run belongs to.
            job_id: ID of the training job of a registered run.
            last_answer_time: Time of the last accepted answer, from ``clock``,
                or None to start the lease clock now.
            clock: Monotonic clock in seconds, the same in every process.
            sleep: Waits the given seconds between two tries.
        """
        self._org_url = f"{API_URL}/org/{org_id}"
        self.job_id = job_id
        self._clock = clock
        self._sleep = sleep
        self.last_answer_time = (
            clock() if last_answer_time is None else last_answer_time
        )

    def lapsed(self) -> bool:
        """Return whether the lease has passed since the last accepted answer."""
        elapsed = self._clock() - self.last_answer_time
        return elapsed >= LOCAL_TRAINING_RUN_LEASE_SECONDS

    def find_algorithm_id(self, algorithm_name: str) -> str:
        """Find the ID of an uploaded algorithm, shared algorithms first.

        Shared first, because a run of a packaged algorithm trains that
        algorithm, whatever the organization uploaded under the same name.

        Raises:
            TrainingRunError: No algorithm with that name is uploaded.
        """
        for shared in ("true", "false"):
            algorithms = self._until_lapsed(partial(self._list_algorithms, shared))
            algorithm_id = get_algorithm_id(algorithm_name, algorithms)
            if algorithm_id is not None:
                return algorithm_id
        raise TrainingRunError(
            f"No algorithm named {algorithm_name} is uploaded to Neuracore. "
            "Upload the algorithm to train it locally."
        )

    def _list_algorithms(self, shared: str) -> list[dict]:
        """List the shared algorithms, or the algorithms of the organization."""
        return self._call("GET", "/algorithms", params={"shared": shared}).json()

    def register(self, request: LocalTrainingJobRequest) -> bool:
        """Create the training job of the run.

        Every try sends the same idempotency key. Thus a retry after a lost
        answer gets back the job that the earlier try made, and that job does
        not cause a license refusal of its own run.

        Returns:
            False when Neuracore does not record local runs, so the run goes on
            unreported.
        """
        keyed_request = request.model_copy(
            update={"idempotency_key": request.idempotency_key or str(uuid4())}
        )
        return self._until_lapsed(lambda: self._register_once(keyed_request))

    def report_metrics(self, scalars: dict[str, dict[int, float]]) -> None:
        """Send the new scalars of the run. No scalars makes a heartbeat."""
        # JSON cannot carry NaN or infinity, so those values stay in TensorBoard.
        finite_scalars = {
            name: {
                step: value for step, value in points.items() if math.isfinite(value)
            }
            for name, points in scalars.items()
        }
        self._call(
            "PUT",
            f"/training/jobs/{self.job_id}/metrics",
            body=metrics_body(finite_scalars),
            params=RUN_REPORT_PARAMS,
        )

    def report_phase(self, status: TrainingJobStatus) -> None:
        """Report the phase the run is in, with one try."""
        self._report_status({"status": status.value})

    def report_end(self, status: TrainingJobStatus, error: str | None) -> None:
        """Report the status the run ended on, with the error of a failed run."""
        body: dict[str, Any] = {"status": status.value}
        if error is not None:
            body["error"] = error
        self._until_lapsed(lambda: self._report_status(body))

    def _report_status(self, body: dict[str, Any]) -> None:
        """Send one status report of the run."""
        self._call(
            "PUT",
            f"/training/jobs/{self.job_id}/update",
            body=body,
            params=RUN_REPORT_PARAMS,
        )

    def _register_once(self, request: LocalTrainingJobRequest) -> bool:
        """Try once to create the training job of the run."""
        response = self._send(
            "POST", "/training/local-jobs", request.model_dump(mode="json")
        )
        if _is_missing_route(response):
            logger.warning(
                "This Neuracore server does not record local training runs. "
                "The run goes on without a report to Neuracore."
            )
            return False
        raise_for_backend_reply(response)
        self.last_answer_time = self._clock()
        self.job_id = response.json()["id"]
        return True

    def _until_lapsed(self, call: Callable[[], Result]) -> Result:
        """Try a call until Neuracore answers or the lease passes.

        Raises:
            LocalTrainingRunUnreachableError: The lease passed with no answer.
        """
        paused = False
        while True:
            try:
                result = call()
            except ServerUnreachableError as error:
                if self.lapsed():
                    raise LocalTrainingRunUnreachableError(
                        UNREACHABLE_MESSAGE
                    ) from error
                if not paused:
                    logger.warning(PAUSED_MESSAGE)
                    paused = True
                self._sleep(HEARTBEAT_INTERVAL_SECONDS)
                continue
            if paused:
                logger.info(RESUMED_MESSAGE)
            return result

    def _call(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> requests.Response:
        """Send one request, check its reply and keep the time of the answer."""
        response = self._send(method, path, body, params)
        raise_for_backend_reply(response)
        self.last_answer_time = self._clock()
        return response

    def _send(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> requests.Response:
        """Send one request, and log in again once when the session expired.

        Raises:
            ServerUnreachableError: The request did not reach Neuracore.
        """
        for attempt in range(2):
            if attempt or not get_auth().is_authenticated:
                self._log_in()
            try:
                response = thread_local_session(retry_transient=True).request(
                    method,
                    f"{self._org_url}{path}",
                    headers=get_auth().get_headers(),
                    json=body,
                    params=params,
                )
            except NETWORK_ERRORS as error:
                raise ServerUnreachableError(
                    f"Could not reach Neuracore: {error}"
                ) from error
            if response.status_code != HTTPStatus.UNAUTHORIZED:
                break
        return response

    @staticmethod
    def _log_in() -> None:
        """Log in, and read a login that Neuracore could not answer as unreachable.

        Raises:
            ServerUnreachableError: Neuracore could not answer the login.
            AuthenticationError: Neuracore refused the login.
        """
        try:
            nc.login()
        except ServerUnreachableError:
            raise
        except AuthenticationError as error:
            if not _is_unanswered_login(error):
                raise
            raise ServerUnreachableError(
                f"Could not log in to Neuracore: {error}"
            ) from error
