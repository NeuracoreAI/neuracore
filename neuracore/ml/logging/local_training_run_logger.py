"""Reports a local training run to Neuracore, before and during training.

Training pauses while Neuracore cannot be reached and stops when the lease of
the compute license has passed with no answer, or when no license is free.
"""

import _thread
import logging
import signal
import threading
import traceback
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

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


def _interrupt_main_thread() -> None:
    """Send SIGINT to the main thread, which also wakes it from a blocking wait."""
    if hasattr(signal, "pthread_kill"):
        signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
    else:  # Windows has no thread signals.
        _thread.interrupt_main()


class LocalTrainingRunStopped(BaseException):
    """Interrupts the main thread when an error stops the run.

    A ``BaseException``, so that ``except Exception`` blocks do not catch it.
    """


class LocalTrainingRunReporter:
    """Sends the reports of a registered local run from a background thread.

    Each interval, the thread sends the scalars added since the last accepted
    report, or an empty report as a heartbeat. While Neuracore cannot be
    reached, the scalars stay for the next report. After the error that stops
    the run (no free license, or no answer for the lease), the thread sends no
    more reports and calls ``on_stop`` each interval until the reporter stops.
    A different refusal stops the reports, and the run goes on unreported.
    """

    def __init__(
        self,
        client: LocalTrainingRunClient,
        heartbeat_interval: float = HEARTBEAT_INTERVAL_SECONDS,
        on_stop: Callable[[], None] = lambda: None,
    ):
        """Initialize the reporter and start the heartbeat.

        Args:
            client: Client of the registered run.
            heartbeat_interval: Seconds between two reports.
            on_stop: Called from the heartbeat thread when an error stops the run.
        """
        self.client = client
        self.reporting = True
        self.stop_error: (
            ComputeLicenseError | LocalTrainingRunUnreachableError | None
        ) = None
        self._heartbeat_interval = heartbeat_interval
        self._on_stop = on_stop
        self._stop_lock = threading.Lock()
        self._previous_sigint_handler: Any = None
        self._handed_over = False
        self._unsent_scalars: dict[str, dict[int, float]] = {}
        self._unsent_scalars_lock = threading.Lock()
        self._backend_answering = threading.Event()
        self._backend_answering.set()
        self._stop_heartbeats = threading.Event()
        self._heartbeat_thread = threading.Thread(
            target=self._send_heartbeats, daemon=True
        )
        self._heartbeat_thread.start()

    def interrupt_main_thread_on_stop(self) -> None:
        """Interrupt the main thread when an error stops the run.

        Until the heartbeat stops, a SIGINT handler of the reporter raises
        ``LocalTrainingRunStopped``, also when SIGINT was ignored. Other
        SIGINTs go to the handler that was there before. Off the main thread
        this does nothing, and ``hand_over`` raises the error instead.
        """
        if threading.current_thread() is not threading.main_thread():
            return
        self._previous_sigint_handler = signal.signal(signal.SIGINT, self._on_sigint)
        self._on_stop = _interrupt_main_thread

    def add_scalar(self, name: str, value: float, step: int) -> None:
        """Keep a scalar for the next report."""
        if self.reporting:
            with self._unsent_scalars_lock:
                self._unsent_scalars.setdefault(name, {})[step] = value

    def report_phase(self, status: TrainingJobStatus) -> None:
        """Report the phase the run is in, unless the reports stopped."""
        if self.reporting:
            self._report(partial(self.client.report_phase, status))

    def wait_until_training_may_continue(self) -> None:
        """Pause training until a report reaches Neuracore or the lease passes.

        Raises:
            LocalTrainingRunUnreachableError: The lease passed with no answer.
            ComputeLicenseError: No compute license is free for the run.
        """
        if not self._backend_answering.is_set():
            logger.warning(PAUSED_MESSAGE)
            while not self._backend_answering.wait(self._heartbeat_interval):
                if self.client.lapsed():
                    raise LocalTrainingRunUnreachableError(UNREACHABLE_MESSAGE)
            logger.info(RESUMED_MESSAGE)
        if self.stop_error is not None:
            raise self.stop_error
        if self.reporting and self.client.lapsed():
            raise LocalTrainingRunUnreachableError(UNREACHABLE_MESSAGE)

    def hand_over(self) -> LocalTrainingRunClient | None:
        """Stop the heartbeat, so that the training process can take over.

        Returns:
            The client of the run, or None when the reports stopped.

        Raises:
            LocalTrainingRunUnreachableError: The lease passed with no answer.
            ComputeLicenseError: No compute license is free for the run.
        """
        self.stop()
        if self.stop_error is not None:
            raise self.stop_error
        self._handed_over = True
        return self.client if self.reporting else None

    def end_before_training(self, error: BaseException) -> None:
        """End the run when it stops before the hand over to training.

        Raises:
            LocalTrainingRunUnreachableError: The lease passed with no answer.
            ComputeLicenseError: No compute license is free for the run.
        """
        if self._handed_over:
            return
        if isinstance(error, LocalTrainingRunStopped) and self.stop_error is not None:
            self.end(self.stop_error)
            raise self.stop_error from None
        self.end(error)

    def end(self, error: BaseException | None) -> None:
        """Send the last scalars and report the status the run ended on."""
        self.stop()
        status, error_text = training_end_status(error)
        try:
            if self.stop_error is None:
                self.send_scalars()
            if self.reporting:
                self.client.report_end(status, error_text)
        except (
            AuthenticationError,
            ComputeLicenseError,
            LocalTrainingRunUnreachableError,
            TrainingRunError,
        ):
            logger.warning(
                "Could not report the end of the local training run.", exc_info=True
            )

    def stop(self) -> None:
        """Stop the heartbeat, after a report that is in progress."""
        self._stop_heartbeats.set()
        self._heartbeat_thread.join()
        if self._previous_sigint_handler is not None:
            signal.signal(signal.SIGINT, self._previous_sigint_handler)
            self._previous_sigint_handler = None

    def send_scalars(self) -> None:
        """Send the unsent scalars, and keep them while Neuracore is unreachable."""
        if not self.reporting:
            return
        with self._unsent_scalars_lock:
            scalars, self._unsent_scalars = self._unsent_scalars, {}
        if not self._report(partial(self.client.report_metrics, scalars)):
            self._keep_unsent(scalars)

    def _send_heartbeats(self) -> None:
        """Send a report every interval until the run ends or stops reporting.

        After an error stops the run, tell the owner again each interval, in
        case the owner missed it.
        """
        while self.reporting:
            if self._stop_heartbeats.wait(self._heartbeat_interval):
                return
            if self.stop_error is None:
                self.send_scalars()
            else:
                self._on_stop()

    def _report(self, send: Callable[[], None]) -> bool:
        """Send one report and act on the answer.

        Returns:
            False when Neuracore could not be reached.
        """
        try:
            send()
        except ServerUnreachableError:
            self._backend_answering.clear()
            if self.client.lapsed():
                self._stop_run(LocalTrainingRunUnreachableError(UNREACHABLE_MESSAGE))
            return False
        except ComputeLicenseError as error:
            self._stop_run(error)
        except (AuthenticationError, TrainingRunError):
            logger.warning(
                "Neuracore refused a report of the local training run. Training "
                "goes on without reports to Neuracore.",
                exc_info=True,
            )
            self.reporting = False
        self._backend_answering.set()
        return True

    def _stop_run(
        self, error: ComputeLicenseError | LocalTrainingRunUnreachableError
    ) -> None:
        """Keep the first error that stops the run, and tell the owner."""
        with self._stop_lock:
            if self.stop_error is not None:
                return
            self.stop_error = error
        self._backend_answering.set()
        self._on_stop()

    def _on_sigint(self, signum: int, frame: FrameType | None) -> None:
        """Interrupt the main thread for a stop, or pass SIGINT on."""
        if self.stop_error is not None:
            # A stop that comes after the heartbeat stopped must not break the
            # end report.
            if not self._stop_heartbeats.is_set():
                raise LocalTrainingRunStopped
            return
        if self._previous_sigint_handler is signal.SIG_IGN:
            return
        if callable(self._previous_sigint_handler):
            self._previous_sigint_handler(signum, frame)
        else:
            signal.default_int_handler(signum, frame)

    def _keep_unsent(self, scalars: dict[str, dict[int, float]]) -> None:
        """Put back scalars that did not reach Neuracore, before newer ones."""
        with self._unsent_scalars_lock:
            for name, points in scalars.items():
                self._unsent_scalars[name] = {
                    **points,
                    **self._unsent_scalars.get(name, {}),
                }


class LocalTrainingRunLogger(TensorboardTrainingLogger):
    """Logs to TensorBoard and reports a registered local run to Neuracore.

    While Neuracore cannot be reached, each training step waits, which pauses
    training. A step raises when the lease passed with no answer, or when no
    license is free.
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
        self._reporter = LocalTrainingRunReporter(client, heartbeat_interval)
        self._ended = False

    def log_scalar(self, name: str, value: float, step: int) -> None:
        """Log a scalar to TensorBoard and keep it for the next report."""
        self.wait_until_training_may_continue()
        self._reporter.add_scalar(name, value, step)
        super().log_scalar(name, value, step)

    def end_training(self, error: BaseException | None) -> None:
        """Send the last scalars, report the end status, then close the logger.

        Only the first call ends the run.
        """
        if self._ended:
            return
        self._ended = True
        try:
            self._reporter.end(error)
        finally:
            self.close()

    def close(self) -> None:
        """Stop the heartbeat and close TensorBoard."""
        self._reporter.stop()
        super().close()

    def wait_until_training_may_continue(self) -> None:
        """Pause training until a report reaches Neuracore or the lease passes.

        Raises:
            LocalTrainingRunUnreachableError: The lease passed with no answer.
            ComputeLicenseError: No compute license is free for the run.
        """
        self._reporter.wait_until_training_may_continue()
