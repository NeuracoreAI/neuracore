"""Training logger that reports a local training run to Neuracore.

Training pauses while Neuracore cannot be reached and stops when the lease of
the compute license has passed with no answer, or when no license is free.
"""

import logging
import threading
import traceback
from pathlib import Path

from neuracore_types import TrainingJobStatus

from neuracore.core.exceptions import (
    AuthenticationError,
    ComputeLicenseError,
    LocalTrainingRunUnreachableError,
    ServerUnreachableError,
    TrainingRunError,
)
from neuracore.ml.logging.local_training_run_client import (
    HEARTBEAT_INTERVAL_SECONDS,
    PAUSED_MESSAGE,
    RESUMED_MESSAGE,
    UNREACHABLE_MESSAGE,
    LocalTrainingRunClient,
)
from neuracore.ml.logging.tensorboard_training_logger import TensorboardTrainingLogger

logger = logging.getLogger(__name__)


def training_end_status(
    error: BaseException | None,
) -> tuple[TrainingJobStatus, str | None]:
    """Return the status a run ended on, and the traceback of a failed run.

    Args:
        error: The exception that stopped training, or None when training ended
            normally.
    """
    if error is None:
        return TrainingJobStatus.COMPLETED, None
    if isinstance(error, KeyboardInterrupt):
        return TrainingJobStatus.CANCELLED, None
    return TrainingJobStatus.FAILED, "".join(traceback.format_exception(error))


class LocalTrainingRunLogger(TensorboardTrainingLogger):
    """Logs to TensorBoard and reports a registered local run to Neuracore.

    A background thread sends the scalars logged since the last accepted report
    at a fixed interval, with no scalars as a heartbeat. While Neuracore cannot
    be reached, each training step waits, which pauses training. A step raises
    when the lease passed with no answer, or when no license is free.
    """

    def __init__(
        self,
        log_dir: Path,
        client: LocalTrainingRunClient,
        heartbeat_interval: float = HEARTBEAT_INTERVAL_SECONDS,
    ):
        """Initialize the logger and start the heartbeat.

        Args:
            log_dir: Directory of the TensorBoard logs.
            client: Client of the registered run.
            heartbeat_interval: Seconds between two reports.
        """
        super().__init__(log_dir=log_dir)
        self._client = client
        self._heartbeat_interval = heartbeat_interval
        self._reporting = True
        self._unsent_scalars: dict[str, dict[int, float]] = {}
        self._unsent_scalars_lock = threading.Lock()
        self._backend_answering = threading.Event()
        self._backend_answering.set()
        self._license_error: ComputeLicenseError | None = None
        self._stop_heartbeats = threading.Event()
        self._heartbeat_thread = threading.Thread(
            target=self._send_heartbeats, daemon=True
        )
        self._heartbeat_thread.start()

    def log_scalar(self, name: str, value: float, step: int) -> None:
        """Log a scalar to TensorBoard and keep it for the next report."""
        self.wait_until_training_may_continue()
        if self._reporting:
            with self._unsent_scalars_lock:
                self._unsent_scalars.setdefault(name, {})[step] = value
        super().log_scalar(name, value, step)

    def end_training(self, error: BaseException | None) -> None:
        """Send the last scalars, report the end status, then close the logger."""
        self._stop_heartbeat_thread()
        status, error_text = training_end_status(error)
        try:
            if self._license_error is None:
                self._send_heartbeat()
            if self._reporting:
                self._client.report_end(status, error_text)
        except (
            AuthenticationError,
            ComputeLicenseError,
            LocalTrainingRunUnreachableError,
            TrainingRunError,
        ):
            logger.warning(
                "Could not report the end of the local training run.", exc_info=True
            )
        finally:
            self.close()

    def close(self) -> None:
        """Stop the heartbeat and close TensorBoard."""
        self._stop_heartbeat_thread()
        super().close()

    def _stop_heartbeat_thread(self) -> None:
        """Stop the heartbeat, after a report that is in progress."""
        self._stop_heartbeats.set()
        self._heartbeat_thread.join()

    def wait_until_training_may_continue(self) -> None:
        """Pause training until a report reaches Neuracore or the lease passes.

        Raises:
            LocalTrainingRunUnreachableError: The lease passed with no answer.
            ComputeLicenseError: No compute license is free for the run.
        """
        if not self._backend_answering.is_set():
            logger.warning(PAUSED_MESSAGE)
            while not self._backend_answering.wait(self._heartbeat_interval):
                if self._client.lapsed():
                    raise LocalTrainingRunUnreachableError(UNREACHABLE_MESSAGE)
            logger.info(RESUMED_MESSAGE)
        if self._license_error is not None:
            raise self._license_error
        if self._reporting and self._client.lapsed():
            raise LocalTrainingRunUnreachableError(UNREACHABLE_MESSAGE)

    def _send_heartbeats(self) -> None:
        """Send a report every interval until the run ends or stops reporting."""
        while self._reporting and self._license_error is None:
            if self._stop_heartbeats.wait(self._heartbeat_interval):
                return
            self._send_heartbeat()

    def _send_heartbeat(self) -> None:
        """Send the unsent scalars, and keep them while Neuracore is unreachable."""
        if not self._reporting:
            return
        with self._unsent_scalars_lock:
            scalars, self._unsent_scalars = self._unsent_scalars, {}
        try:
            self._client.report_metrics(scalars)
        except ServerUnreachableError:
            self._keep_unsent(scalars)
            self._backend_answering.clear()
            return
        except ComputeLicenseError as error:
            self._license_error = error
        except (AuthenticationError, TrainingRunError):
            logger.warning(
                "Neuracore refused a report of the local training run. Training "
                "goes on without reports to Neuracore.",
                exc_info=True,
            )
            self._reporting = False
        self._backend_answering.set()

    def _keep_unsent(self, scalars: dict[str, dict[int, float]]) -> None:
        """Put back scalars that did not reach Neuracore, before newer ones."""
        with self._unsent_scalars_lock:
            for name, points in scalars.items():
                self._unsent_scalars[name] = {
                    **points,
                    **self._unsent_scalars.get(name, {}),
                }
