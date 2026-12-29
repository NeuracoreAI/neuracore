"""Tests for the training logger that reports local training runs to Neuracore."""

import logging
import signal
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests
import requests_mock
from neuracore_types import LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS, TrainingJobStatus

from neuracore.core.exceptions import (
    ComputeLicenseError,
    LocalTrainingRunUnreachableError,
)
from neuracore.ml.logging.local_training_run_client import (
    INSUFFICIENT_COMPUTE_LICENSES,
    LocalTrainingRunClient,
)
from neuracore.ml.logging.local_training_run_logger import (
    LocalTrainingRunLogger,
    LocalTrainingRunReporter,
    training_end_status,
)

MODULE = "neuracore.ml.logging.local_training_run_logger"
ORG_URL = "http://neuracore.test/api/org/org1"
METRICS_URL = f"{ORG_URL}/training/jobs/job1/metrics"
UPDATE_URL = f"{ORG_URL}/training/jobs/job1/update"
LICENSE_REFUSAL = {
    "detail": {
        "error": "All compute licenses are in use.",
        "status": 402,
        "error_type": INSUFFICIENT_COMPUTE_LICENSES,
    }
}
TEST_HEARTBEAT_INTERVAL = 0.01
WAIT_LIMIT_SECONDS = 5.0


@pytest.fixture
def run_logger(backend, clock, tmp_path: Path) -> Iterator[LocalTrainingRunLogger]:
    client = LocalTrainingRunClient("org1", job_id="job1", clock=clock)
    run_logger = LocalTrainingRunLogger(
        tmp_path, client, heartbeat_interval=TEST_HEARTBEAT_INTERVAL
    )
    yield run_logger
    run_logger.close()


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_LIMIT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(TEST_HEARTBEAT_INTERVAL)


def _calls_to(backend: requests_mock.Mocker, url: str) -> list:
    return [call for call in backend.request_history if call.url.startswith(url)]


def _wait_for_reports(backend: requests_mock.Mocker, count: int) -> None:
    """Wait until the heartbeat has sent the given number of reports."""
    _wait_until(lambda: len(_calls_to(backend, METRICS_URL)) >= count)


def _step_until_stopped(run_logger: LocalTrainingRunLogger) -> None:
    """Take training steps until the logger raises the error that stops the run."""
    deadline = time.monotonic() + WAIT_LIMIT_SECONDS
    while time.monotonic() < deadline:
        run_logger.wait_until_training_may_continue()
        time.sleep(TEST_HEARTBEAT_INTERVAL)
    raise AssertionError("training did not stop in time")


def _start_training_step(run_logger: LocalTrainingRunLogger) -> tuple:
    """Take one training step in a thread, and return it with its outcome."""
    outcome: dict[str, BaseException | None] = {}

    def step() -> None:
        try:
            run_logger.wait_until_training_may_continue()
            outcome["error"] = None
        except Exception as error:
            outcome["error"] = error

    training = threading.Thread(target=step)
    training.start()
    return training, outcome


class TestTrainingEndStatus:
    def test_normal_end_is_completed(self):
        assert training_end_status(None) == (TrainingJobStatus.COMPLETED, None)

    def test_keyboard_interrupt_is_cancelled(self):
        assert training_end_status(KeyboardInterrupt()) == (
            TrainingJobStatus.CANCELLED,
            None,
        )

    def test_system_exit_is_failed(self):
        status, _traceback_text = training_end_status(SystemExit(1))

        assert status is TrainingJobStatus.FAILED

    def test_other_error_is_failed_with_its_traceback(self):
        try:
            raise RuntimeError("out of data")
        except RuntimeError as error:
            status, traceback_text = training_end_status(error)

        assert status is TrainingJobStatus.FAILED
        assert "Traceback" in traceback_text
        assert "RuntimeError: out of data" in traceback_text


class TestLocalTrainingRunLogger:
    def test_sends_an_empty_metrics_report_as_a_heartbeat(self, backend, run_logger):
        backend.put(METRICS_URL, json={})

        _wait_until(lambda: len(_calls_to(backend, METRICS_URL)) >= 2)

        heartbeat = _calls_to(backend, METRICS_URL)[0]
        assert heartbeat.json() == {"metrics": {}}
        assert heartbeat.qs == {"run_report": ["true"]}

    def test_sends_logged_scalars_in_the_next_report(self, backend, run_logger):
        backend.put(METRICS_URL, json={})

        run_logger.log_scalar("train/loss", 0.5, 3)

        _wait_until(
            lambda: any(
                call.json()["metrics"] for call in _calls_to(backend, METRICS_URL)
            )
        )

    def test_training_pauses_while_unreachable_and_resumes_on_an_answer(
        self, backend, clock, run_logger
    ):
        backend.put(METRICS_URL, status_code=503)
        _wait_for_reports(backend, 2)

        training, outcome = _start_training_step(run_logger)
        clock.now += LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS - 1
        training.join(TEST_HEARTBEAT_INTERVAL * 5)
        paused = training.is_alive()
        backend.put(METRICS_URL, json={})
        training.join(WAIT_LIMIT_SECONDS)

        assert paused
        assert outcome == {"error": None}

    def test_paused_training_stops_when_unreachable_for_the_lease(
        self, backend, clock, run_logger
    ):
        backend.put(METRICS_URL, exc=requests.ConnectionError)
        _wait_for_reports(backend, 2)

        training, outcome = _start_training_step(run_logger)
        clock.now += LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS
        training.join(WAIT_LIMIT_SECONDS)

        assert isinstance(outcome["error"], LocalTrainingRunUnreachableError)

    @pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
    def test_training_stops_at_the_lease_when_the_heartbeat_has_died(
        self, backend, clock, run_logger
    ):
        backend.put(METRICS_URL, exc=requests.TooManyRedirects)
        _wait_for_reports(backend, 1)
        run_logger.wait_until_training_may_continue()
        clock.now += LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS

        with pytest.raises(LocalTrainingRunUnreachableError):
            run_logger.wait_until_training_may_continue()

    def test_no_free_license_stops_training_and_ends_the_run_as_failed(
        self, backend, run_logger
    ):
        backend.put(METRICS_URL, status_code=402, json=LICENSE_REFUSAL)
        backend.put(UPDATE_URL, json={})
        _wait_for_reports(backend, 1)

        with pytest.raises(ComputeLicenseError) as error:
            _step_until_stopped(run_logger)
        run_logger.end_training(error.value)

        assert _calls_to(backend, UPDATE_URL)[-1].json()["status"] == "FAILED"

    def test_other_refusal_of_a_report_stops_reports_and_training_goes_on(
        self, backend, run_logger, caplog
    ):
        backend.put(
            METRICS_URL,
            status_code=409,
            json={"detail": {"error": "Training job ended.", "status": 409}},
        )

        with caplog.at_level(logging.WARNING, logger=MODULE):
            _wait_for_reports(backend, 1)
            time.sleep(TEST_HEARTBEAT_INTERVAL * 5)
            run_logger.log_scalar("train/loss", 0.5, 1)
            run_logger.end_training(None)

        assert len(_calls_to(backend, METRICS_URL)) == 1
        assert _calls_to(backend, UPDATE_URL) == []
        assert len(caplog.records) == 1

    @pytest.mark.parametrize(
        ("error", "status"),
        [
            (None, "COMPLETED"),
            (KeyboardInterrupt(), "CANCELLED"),
            (RuntimeError("out of data"), "FAILED"),
        ],
    )
    def test_end_reports_the_status_training_ended_on(
        self, backend, run_logger, error, status
    ):
        backend.put(METRICS_URL, json={})
        backend.put(UPDATE_URL, json={})

        run_logger.end_training(error)

        end_report = _calls_to(backend, UPDATE_URL)[-1]
        assert end_report.json()["status"] == status
        assert end_report.qs == {"run_report": ["true"]}

    def test_only_the_first_end_reports(self, backend, run_logger):
        backend.put(METRICS_URL, json={})
        backend.put(UPDATE_URL, json={})

        run_logger.end_training(RuntimeError("out of data"))
        run_logger.end_training(None)

        assert len(_calls_to(backend, UPDATE_URL)) == 1


class TestLocalTrainingRunReporter:
    @pytest.fixture
    def stops(self) -> list[None]:
        return []

    @pytest.fixture
    def reporter(self, backend, clock, stops) -> Iterator[LocalTrainingRunReporter]:
        client = LocalTrainingRunClient("org1", job_id="job1", clock=clock)
        reporter = LocalTrainingRunReporter(
            client,
            heartbeat_interval=TEST_HEARTBEAT_INTERVAL,
            on_stop=lambda: stops.append(None),
        )
        yield reporter
        reporter.stop()

    def test_no_free_license_tells_the_owner_and_stops_the_hand_over(
        self, backend, reporter, stops
    ):
        backend.put(METRICS_URL, status_code=402, json=LICENSE_REFUSAL)

        _wait_until(lambda: len(stops) > 0)
        with pytest.raises(ComputeLicenseError):
            reporter.hand_over()

    def test_tells_the_owner_when_unreachable_for_the_lease(
        self, backend, clock, reporter, stops
    ):
        backend.put(METRICS_URL, status_code=503)
        _wait_for_reports(backend, 1)

        clock.now += LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS

        _wait_until(lambda: len(stops) > 0)
        assert isinstance(reporter.stop_error, LocalTrainingRunUnreachableError)

    def test_repeats_the_stop_until_the_reporter_stops(self, backend, reporter, stops):
        backend.put(METRICS_URL, status_code=402, json=LICENSE_REFUSAL)

        _wait_until(lambda: len(stops) >= 2)
        reporter.stop()
        stops_at_stop = len(stops)
        time.sleep(TEST_HEARTBEAT_INTERVAL * 5)

        assert len(stops) == stops_at_stop

    def test_hand_over_gives_the_client_and_stops_the_heartbeat(
        self, backend, reporter
    ):
        backend.put(METRICS_URL, json={})
        _wait_for_reports(backend, 1)

        client = reporter.hand_over()
        reports = len(_calls_to(backend, METRICS_URL))
        time.sleep(TEST_HEARTBEAT_INTERVAL * 5)

        assert client is reporter.client
        assert len(_calls_to(backend, METRICS_URL)) == reports

    def test_off_the_main_thread_leaves_sigint_alone(self, reporter):
        handler_before = signal.getsignal(signal.SIGINT)

        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(reporter.interrupt_main_thread_on_stop).result()

        assert signal.getsignal(signal.SIGINT) is handler_before
