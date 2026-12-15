"""Tests for reporting local training runs to the Neuracore backend."""

import math
import threading
import time
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
import requests
from neuracore_types import (
    LocalTrainingJobRequest,
    SynchronizationDetails,
    TrainingJobStatus,
)

from neuracore.core.exceptions import (
    AuthenticationError,
    ComputeLicenceError,
    ServerUnreachableError,
    TrainingRunError,
)
from neuracore.ml.logging.local_training_run_logger import (
    LocalTrainingRunClient,
    LocalTrainingRunLogger,
    raise_for_backend_reply,
)

MODULE = "neuracore.ml.logging.local_training_run_logger"
API_URL = "https://api.example/api"
JOB_URL = f"{API_URL}/org/org123/training/jobs/job123"


def _response(status_code: int, payload: object = None) -> requests.Response:
    """Build a response with a JSON body."""
    response = MagicMock(spec=requests.Response)
    response.status_code = status_code
    response.ok = status_code < 400
    response.json.return_value = payload
    return response


def _local_job_request(algorithm_id: str) -> LocalTrainingJobRequest:
    return LocalTrainingJobRequest(
        dataset_id="dataset123",
        name="run-1",
        algorithm_id=algorithm_id,
        algorithm_config={"epochs": 5},
        synchronization_details=SynchronizationDetails(frequency=10),
        input_cross_embodiment_description={},
        output_cross_embodiment_description={},
    )


def _client(algorithm_id: str | None = "algorithm123") -> LocalTrainingRunClient:
    return LocalTrainingRunClient(
        algorithm_id=algorithm_id,
        algorithm_name="ACT",
        create_request=_local_job_request,
    )


class FakeClient:
    """Records the calls a logger makes and fails them on request."""

    def __init__(self) -> None:
        self.register_errors: list[Exception] = []
        self.heartbeat_error: Exception | None = None
        self.registrations = 0
        self.heartbeat_attempts: list[dict[str, dict[int, float]]] = []
        self.failed_heartbeats: list[dict[str, dict[int, float]]] = []
        self.end_statuses: list[TrainingJobStatus] = []
        self.end_errors: list[str | None] = []

    def register(self) -> None:
        self.registrations += 1
        if self.register_errors:
            raise self.register_errors.pop(0)

    def send_heartbeat(self, scalars: dict[str, dict[int, float]]) -> None:
        self.heartbeat_attempts.append(scalars)
        error = self.heartbeat_error
        if error is not None:
            self.failed_heartbeats.append(scalars)
            raise error

    def end(self, status: TrainingJobStatus, error: str | None) -> None:
        self.end_statuses.append(status)
        self.end_errors.append(error)


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def tensorboard_logger() -> MagicMock:
    return MagicMock()


@pytest.fixture
def run_logger(client, tensorboard_logger):
    """A logger whose heartbeat thread never fires on its own."""
    run_logger = LocalTrainingRunLogger(
        tensorboard_logger=tensorboard_logger,
        client=client,
        heartbeat_interval=3600,
    )
    yield run_logger
    run_logger.close()


@pytest.fixture
def beating_logger(client, tensorboard_logger):
    """A logger that sends a heartbeat every 10 milliseconds."""
    beating_logger = LocalTrainingRunLogger(
        tensorboard_logger=tensorboard_logger,
        client=client,
        heartbeat_interval=0.01,
    )
    yield beating_logger
    client.heartbeat_error = None
    beating_logger.close()


def _wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def _wait_until_paused(client: FakeClient) -> None:
    """Wait for a second failed heartbeat, sent after the first one paused training."""
    _wait_until(lambda: len(client.failed_heartbeats) >= 2)


def _refusal_raised_by_logging(run_logger: LocalTrainingRunLogger) -> Exception:
    """Log scalars until the refusal a heartbeat got is raised, and return it."""
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            run_logger.log_scalar("train/loss", 0.5, 10)
        except (ComputeLicenceError, TrainingRunError) as refusal:
            return refusal
        time.sleep(0.01)
    raise AssertionError("no refusal in time")


class TestRaiseForBackendReply:
    @pytest.mark.parametrize(
        ("status_code", "detail", "error_type"),
        [
            (503, "Unavailable", ServerUnreachableError),
            (429, "Rate exceeded", ServerUnreachableError),
            (400, "Bad request", TrainingRunError),
            (402, "Insufficient compute credits", TrainingRunError),
            (404, "Not Found", TrainingRunError),
        ],
    )
    def test_error_reply_raises_its_error(self, status_code, detail, error_type):
        with pytest.raises(error_type):
            raise_for_backend_reply(_response(status_code, {"detail": detail}))

    def test_licence_reply_raises_compute_licence_error(self) -> None:
        detail = {"error": "No licence", "error_type": "INSUFFICIENT_COMPUTE_LICENCES"}

        with pytest.raises(ComputeLicenceError, match="web app"):
            raise_for_backend_reply(_response(400, {"detail": detail}))


class TestLocalTrainingRunClient:
    @pytest.fixture
    def session(self):
        session = MagicMock()
        with (
            patch(f"{MODULE}.thread_local_session", return_value=session),
            patch(f"{MODULE}.get_current_org", return_value="org123"),
            patch(f"{MODULE}.get_auth", return_value=MagicMock(get_headers=dict)),
            patch(f"{MODULE}.API_URL", API_URL),
        ):
            yield session

    @pytest.fixture
    def registered_client(self, session) -> LocalTrainingRunClient:
        session.request.return_value = _response(200, {"id": "job123"})
        client = _client()
        client.register()
        session.reset_mock()
        return client

    def test_register_creates_a_local_training_job(self, session) -> None:
        session.request.return_value = _response(200, {"id": "job123"})

        _client().register()

        method, url = session.request.call_args.args
        assert (method, url) == ("POST", f"{API_URL}/org/org123/training/local-jobs")
        assert session.request.call_args.kwargs["json"] == (
            _local_job_request("algorithm123").model_dump(mode="json")
        )

    def test_register_finds_the_algorithm_id_by_name_shared_first(
        self, session
    ) -> None:
        session.request.side_effect = [
            _response(200, [{"id": "shared-act", "name": "ACT"}]),
            _response(200, [{"id": "org-act", "name": "ACT"}]),
            _response(200, {"id": "job123"}),
        ]

        _client(algorithm_id=None).register()

        urls = [call.args[1] for call in session.request.call_args_list]
        assert urls[:2] == [
            f"{API_URL}/org/org123/algorithms?shared=true",
            f"{API_URL}/org/org123/algorithms?shared=false",
        ]
        assert session.request.call_args.kwargs["json"]["algorithm_id"] == "shared-act"

    def test_algorithm_not_on_neuracore_stops_the_run(self, session) -> None:
        session.request.return_value = _response(200, [])

        with pytest.raises(TrainingRunError, match="No algorithm named ACT"):
            _client(algorithm_id=None).register()

    def test_heartbeat_sends_the_scalars_json_can_carry(
        self, session, registered_client
    ) -> None:
        session.request.return_value = _response(200)

        registered_client.send_heartbeat(
            {"train/loss": {0: math.nan, 10: math.inf, 20: 1.5, 30: 1.0}}
        )

        method, url = session.request.call_args.args
        assert (method, url) == ("PUT", f"{JOB_URL}/metrics")
        assert session.request.call_args.kwargs["json"] == {
            "metrics": {"train/loss": {"data": {20: 1.5, 30: 1.0}}}
        }

    def test_expired_token_logs_in_again_and_retries_once(
        self, session, registered_client
    ) -> None:
        session.request.side_effect = [_response(401), _response(200)]

        with patch("neuracore.login") as login:
            registered_client.send_heartbeat({})

        login.assert_called_once()
        assert session.request.call_count == 2

    @pytest.mark.parametrize(
        ("status", "error", "body"),
        [
            (TrainingJobStatus.COMPLETED, None, {"status": "COMPLETED"}),
            (TrainingJobStatus.FAILED, "boom", {"status": "FAILED", "error": "boom"}),
        ],
    )
    def test_end_reports_the_final_status(
        self, session, registered_client, status, error, body
    ) -> None:
        session.request.return_value = _response(200)

        registered_client.end(status, error)

        method, url = session.request.call_args.args
        assert (method, url) == ("PUT", f"{JOB_URL}/update")
        assert session.request.call_args.kwargs["json"] == body

    @pytest.mark.parametrize(
        "network_error", [requests.ConnectionError("no route"), requests.Timeout()]
    )
    def test_network_error_counts_as_unreachable(
        self, session, registered_client, network_error
    ) -> None:
        session.request.side_effect = network_error

        with pytest.raises(ServerUnreachableError):
            registered_client.send_heartbeat({})

    @pytest.mark.parametrize(
        ("get_headers", "outcome", "requests_sent"),
        [
            (
                MagicMock(side_effect=ServerUnreachableError("offline")),
                pytest.raises(ServerUnreachableError),
                0,
            ),
            (dict, nullcontext(), 1),
        ],
    )
    def test_offline_login_logs_in_again_before_each_call(
        self, session, get_headers, outcome, requests_sent
    ) -> None:
        auth = MagicMock(is_authenticated=False, get_headers=get_headers)
        session.request.return_value = _response(200, {"id": "job123"})
        client = _client()

        with patch(f"{MODULE}.get_auth", return_value=auth), outcome:
            with patch("neuracore.login") as login:
                client.register()

        login.assert_called_once()
        assert session.request.call_count == requests_sent


class TestRegistration:
    def test_first_scalar_registers_the_run_once(
        self, run_logger, client, tensorboard_logger
    ) -> None:
        run_logger.log_scalar("train/loss", 1.0, 0)
        run_logger.log_scalar("train/loss", 0.5, 1)

        assert client.registrations == 1
        assert tensorboard_logger.log_scalar.call_count == 2

    @pytest.mark.parametrize(
        "refusal", [ComputeLicenceError("No licence"), TrainingRunError("404")]
    )
    def test_refusal_stops_training(self, run_logger, client, refusal) -> None:
        client.register_errors = [refusal]

        with pytest.raises(type(refusal)):
            run_logger.log_scalar("train/loss", 1.0, 0)

    def test_unreachable_backend_pauses_until_it_answers(
        self, client, tensorboard_logger, caplog
    ) -> None:
        client.register_errors = [
            ServerUnreachableError("down"),
            ServerUnreachableError("down"),
        ]
        run_logger = LocalTrainingRunLogger(
            tensorboard_logger=tensorboard_logger, client=client, heartbeat_interval=0
        )

        with caplog.at_level("INFO", logger=MODULE):
            run_logger.log_scalar("train/loss", 1.0, 0)
        run_logger.close()

        assert client.registrations == 3
        tensorboard_logger.log_scalar.assert_called_once_with("train/loss", 1.0, 0)
        messages = [record.message for record in caplog.records]
        assert sum("Training paused" in message for message in messages) == 1
        assert sum("Training resumed" in message for message in messages) == 1


class TestHeartbeats:
    def test_heartbeat_carries_the_scalars_since_the_last_one(
        self, beating_logger, client
    ) -> None:
        beating_logger.log_scalar("train/loss", 1.0, 0)
        _wait_until(lambda: {"train/loss": {0: 1.0}} in client.heartbeat_attempts)
        beating_logger.log_scalar("train/loss", 0.5, 10)
        _wait_until(lambda: {"train/loss": {10: 0.5}} in client.heartbeat_attempts)

    def test_heartbeats_are_sent_when_no_scalar_changed(
        self, beating_logger, client
    ) -> None:
        beating_logger.log_scalar("train/loss", 1.0, 0)

        def two_empty_heartbeats_after_the_scalar() -> bool:
            attempts = list(client.heartbeat_attempts)
            if {"train/loss": {0: 1.0}} not in attempts:
                return False
            later = attempts[attempts.index({"train/loss": {0: 1.0}}) + 1 :]
            return len(later) >= 2 and later[:2] == [{}, {}]

        _wait_until(two_empty_heartbeats_after_the_scalar)

    def test_unreachable_heartbeat_pauses_training_and_keeps_its_scalars(
        self, beating_logger, client, tensorboard_logger
    ) -> None:
        client.heartbeat_error = ServerUnreachableError("down")
        beating_logger.log_scalar("train/loss", 1.0, 0)
        _wait_until_paused(client)

        training = threading.Thread(
            target=beating_logger.log_scalar, args=("train/loss", 0.5, 10)
        )
        training.start()
        training.join(timeout=0.2)
        assert training.is_alive()

        client.heartbeat_error = None
        training.join(timeout=5)

        assert not training.is_alive()
        assert tensorboard_logger.log_scalar.call_count == 2
        first_scalar = {"train/loss": {0: 1.0}}
        assert client.heartbeat_attempts.count(first_scalar) > (
            client.failed_heartbeats.count(first_scalar)
        )

    def test_licence_error_ends_a_paused_run(
        self, beating_logger, client, caplog
    ) -> None:
        client.heartbeat_error = ServerUnreachableError("down")
        beating_logger.log_scalar("train/loss", 1.0, 0)
        _wait_until_paused(client)
        raised: list[BaseException] = []

        def log_while_paused() -> None:
            try:
                beating_logger.log_scalar("train/loss", 0.5, 10)
            except ComputeLicenceError as error:
                raised.append(error)

        with caplog.at_level("INFO", logger=MODULE):
            training = threading.Thread(target=log_while_paused)
            training.start()
            client.heartbeat_error = ComputeLicenceError("No licence")
            training.join(timeout=5)

        assert len(raised) == 1
        assert not any("Training resumed" in r.message for r in caplog.records)


class TestClose:
    def test_close_sends_the_last_scalars_and_completes_the_run(
        self, run_logger, client, tensorboard_logger
    ) -> None:
        run_logger.log_scalar("train/loss", 1.0, 0)

        run_logger.close()

        assert client.heartbeat_attempts[-1] == {"train/loss": {0: 1.0}}
        assert client.end_statuses == [TrainingJobStatus.COMPLETED]
        assert client.end_errors == [None]
        tensorboard_logger.close.assert_called_once()

    @pytest.mark.parametrize(
        ("error", "status", "reported_error"),
        [
            (RuntimeError("failed"), TrainingJobStatus.FAILED, "RuntimeError: failed"),
            (KeyboardInterrupt(), TrainingJobStatus.CANCELLED, None),
        ],
    )
    def test_close_reports_how_training_stopped(
        self, run_logger, client, error, status, reported_error
    ) -> None:
        run_logger.log_scalar("train/loss", 1.0, 0)

        with pytest.raises(type(error)):
            try:
                raise error
            finally:
                run_logger.close()

        assert client.end_statuses == [status]
        if reported_error is None:
            assert client.end_errors == [None]
        else:
            assert reported_error in client.end_errors[0]

    def test_refusal_after_the_last_scalar_ends_the_run_as_failed(
        self, beating_logger, client
    ) -> None:
        client.heartbeat_error = TrainingRunError("422")
        beating_logger.log_scalar("train/loss", 1.0, 0)
        _wait_until(lambda: client.failed_heartbeats)

        beating_logger.close()

        assert client.end_statuses[0] == TrainingJobStatus.FAILED
        assert client.end_errors[0] == "422"

    def test_close_without_registering_makes_no_backend_call(
        self, run_logger, client, tensorboard_logger
    ) -> None:
        run_logger.close()

        assert client.registrations == 0
        assert client.heartbeat_attempts == []
        assert client.end_statuses == []
        tensorboard_logger.close.assert_called_once()

    @pytest.mark.parametrize(
        "refusal", [ComputeLicenceError("No licence"), TrainingRunError("422")]
    )
    def test_heartbeat_refusal_stops_training_and_ends_the_run_as_failed(
        self, beating_logger, client, refusal
    ) -> None:
        client.heartbeat_error = refusal
        beating_logger.log_scalar("train/loss", 1.0, 0)

        with pytest.raises(type(refusal)):
            try:
                raise _refusal_raised_by_logging(beating_logger)
            finally:
                beating_logger.close()

        assert len(client.heartbeat_attempts) == 1
        assert client.end_statuses == [TrainingJobStatus.FAILED]

    def test_failed_end_call_does_not_raise(self, run_logger, client) -> None:
        run_logger.log_scalar("train/loss", 1.0, 0)
        client.end = MagicMock(side_effect=AuthenticationError("login failed"))

        run_logger.close()


def test_every_call_reaches_the_tensorboard_logger(
    run_logger, tensorboard_logger
) -> None:
    model = MagicMock()

    run_logger.log_image("image", MagicMock(), 1)
    run_logger.log_images("images", MagicMock(), 1)
    run_logger.log_histogram("weights", MagicMock(), 1)
    run_logger.log_text("note", "hello", 1)
    run_logger.log_hyperparameters({"lr": 0.1})
    run_logger.log_model_graph(model)
    run_logger.flush()

    tensorboard_logger.log_image.assert_called_once()
    tensorboard_logger.log_images.assert_called_once()
    tensorboard_logger.log_histogram.assert_called_once()
    tensorboard_logger.log_text.assert_called_once_with("note", "hello", 1)
    tensorboard_logger.log_hyperparameters.assert_called_once_with({"lr": 0.1})
    tensorboard_logger.log_model_graph.assert_called_once_with(model, None)
    tensorboard_logger.flush.assert_called_once()
    assert run_logger.supports_histograms == tensorboard_logger.supports_histograms
