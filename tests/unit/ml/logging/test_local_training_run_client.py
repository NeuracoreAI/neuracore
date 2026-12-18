"""Tests for the client that reports local training runs to Neuracore."""

import logging
from collections.abc import Callable, Iterator
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
import requests
import requests_mock
from neuracore_types import (
    LOCAL_TRAINING_RUN_LEASE_SECONDS,
    LocalTrainingJobRequest,
    SynchronizationDetails,
    TrainingJobStatus,
)

from neuracore.core.exceptions import (
    AuthenticationError,
    ComputeLicenseError,
    LocalTrainingRunUnreachableError,
    ServerUnreachableError,
    TrainingRunError,
)
from neuracore.ml.logging.local_training_run_client import (
    HEARTBEAT_INTERVAL_SECONDS,
    INSUFFICIENT_COMPUTE_LICENSES,
    LocalTrainingRunClient,
)

pytestmark = pytest.mark.usefixtures("backend")

MODULE = "neuracore.ml.logging.local_training_run_client"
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
REGISTER_URL = f"{ORG_URL}/training/local-jobs"
ALGORITHMS_URL = f"{ORG_URL}/algorithms"
UNREACHABLE_ANSWERS = [
    {"exc": requests.ConnectionError},
    {"exc": requests.Timeout},
    {"status_code": 503},
    {"status_code": 429},
]


@pytest.fixture
def client(clock) -> LocalTrainingRunClient:
    return LocalTrainingRunClient("org1", clock=clock, sleep=clock.sleep)


@pytest.fixture
def registered_client(clock) -> LocalTrainingRunClient:
    return LocalTrainingRunClient("org1", job_id="job1", clock=clock)


def _request() -> LocalTrainingJobRequest:
    return LocalTrainingJobRequest(
        dataset_id="dataset1",
        name="run-1",
        algorithm_id="algorithm1",
        algorithm_config={"epochs": 1},
        synchronization_details=SynchronizationDetails(frequency=10),
        input_cross_embodiment_description={},
        output_cross_embodiment_description={},
    )


def _calls_to(backend: requests_mock.Mocker, url: str) -> list:
    return [call for call in backend.request_history if call.url.startswith(url)]


def _registration_keys(backend: requests_mock.Mocker) -> list[str]:
    return [call.json()["idempotency_key"] for call in _calls_to(backend, REGISTER_URL)]


class OneLicenseBackend:
    """Registration with one free license, which loses the first answer it gives.

    The backend makes the job of the first try and then fails its answer. A
    try with a known key gets that job back. Any other try, also a try with no
    key, is refused.
    """

    def __init__(self, lost_answer: dict):
        self.lost_answer = lost_answer
        self.jobs_made = 0
        self.job_of_key: dict[str, str] = {}

    def __call__(self, request, context):
        key = request.json().get("idempotency_key")
        if key in self.job_of_key:
            return {"id": self.job_of_key[key]}
        if self.jobs_made:
            context.status_code = 402
            return LICENSE_REFUSAL
        self.jobs_made += 1
        if key is not None:
            self.job_of_key[key] = "job1"
        if "exc" in self.lost_answer:
            raise self.lost_answer["exc"]
        context.status_code = self.lost_answer["status_code"]
        return {"detail": "Bad Gateway"}


def _unreachable_then_answer(clock, seconds_unreachable: float) -> Callable:
    """Answer 503 until the clock passed the given seconds, then 200."""
    start = clock.now

    def answer(_request, context):
        context.status_code = 503 if clock.now - start < seconds_unreachable else 200
        return {"id": "job1"}

    return answer


def _login_error(status_code: int | None, message: str = "Login failed.") -> Callable:
    """Build a login failure as the login raises it, with no status for a timeout."""

    def error() -> AuthenticationError:
        failure = AuthenticationError(message)
        if status_code is None:
            failure.__context__ = requests.Timeout()
        else:
            response = requests.Response()
            response.status_code = status_code
            failure.__cause__ = requests.HTTPError(response=response)
        return failure

    return error


UNANSWERED_LOGINS = [
    _login_error(503),
    _login_error(429),
    _login_error(None),
    _login_error(None, "Could not verify API key (HTTP 503). Server error."),
]


class FakeLogin:
    """A login that fails the given number of times, then succeeds."""

    def __init__(self, error: Callable[[], AuthenticationError], failures: int):
        self.error = error
        self.failures = failures
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error()


@pytest.fixture
def logged_out(monkeypatch) -> Iterator[Callable[[FakeLogin], None]]:
    """Log the client out, and let a test give the login to use."""
    with patch(f"{MODULE}.get_auth") as get_auth:
        get_auth.return_value.is_authenticated = False
        get_auth.return_value.get_headers.return_value = {}
        yield lambda login: monkeypatch.setattr("neuracore.login", login)


class TestLogin:
    @pytest.mark.parametrize("login_error", UNANSWERED_LOGINS)
    def test_retries_a_login_that_is_not_answered_and_goes_on(
        self, client, backend, logged_out, login_error
    ):
        login = FakeLogin(login_error, failures=2)
        logged_out(login)
        backend.get(ALGORITHMS_URL, json=[{"id": "shared1", "name": "ACT"}])

        assert client.find_algorithm_id("ACT") == "shared1"
        assert login.calls == 3

    def test_stops_when_the_login_is_not_answered_for_the_lease(
        self, client, clock, logged_out
    ):
        first_try = clock.now
        logged_out(FakeLogin(_login_error(503), failures=1_000))

        with pytest.raises(LocalTrainingRunUnreachableError):
            client.register(_request())

        assert clock.now - first_try >= LOCAL_TRAINING_RUN_LEASE_SECONDS

    def test_a_refused_login_fails_the_run(self, client, logged_out):
        login = FakeLogin(
            lambda: AuthenticationError("Could not verify API key (HTTP 401)."),
            failures=1,
        )
        logged_out(login)

        with pytest.raises(AuthenticationError, match="HTTP 401"):
            client.register(_request())

        assert login.calls == 1


class TestRegistration:
    def test_keeps_the_id_of_the_new_training_job(self, client, backend):
        backend.post(REGISTER_URL, json={"id": "job1"})

        assert client.register(_request())
        assert client.job_id == "job1"
        assert backend.last_request.json()["algorithm_id"] == "algorithm1"

    def test_no_free_license_raises_the_license_error(self, client, backend):
        backend.post(REGISTER_URL, status_code=402, json=LICENSE_REFUSAL)

        with pytest.raises(ComputeLicenseError) as error:
            client.register(_request())

        message = str(error.value)
        assert "All compute licenses of your organization are in use" in message
        assert "within 5 minutes" in message
        assert "To get more licenses" in message

    def test_payment_refusal_of_a_different_type_fails_with_its_own_detail(
        self, client, backend
    ):
        backend.post(
            REGISTER_URL,
            status_code=402,
            json={"detail": {"error": "Plan limit reached.", "status": 402}},
        )

        with pytest.raises(TrainingRunError, match="Plan limit reached."):
            client.register(_request())

    @pytest.mark.parametrize(
        ("status_code", "detail"),
        [
            (404, {"error": "Algorithm not found.", "status": 404}),
            (422, {"error": "The config is not valid.", "status": 422}),
        ],
    )
    def test_other_refusals_fail_with_their_own_detail(
        self, client, backend, status_code, detail
    ):
        backend.post(REGISTER_URL, status_code=status_code, json={"detail": detail})

        with pytest.raises(TrainingRunError, match=detail["error"]):
            client.register(_request())

    def test_backend_without_local_runs_warns_once_and_goes_on(
        self, client, backend, caplog
    ):
        backend.post(REGISTER_URL, status_code=404, json={"detail": "Not Found"})

        with caplog.at_level(logging.WARNING, logger=MODULE):
            assert not client.register(_request())

        assert len(caplog.records) == 1
        assert "does not record local training runs" in caplog.text

    @pytest.mark.parametrize("unreachable", UNREACHABLE_ANSWERS)
    def test_retries_while_unreachable_and_goes_on_when_it_answers(
        self, client, backend, unreachable
    ):
        backend.post(REGISTER_URL, [unreachable, unreachable, {"json": {"id": "job1"}}])

        assert client.register(_request())
        assert len(_calls_to(backend, REGISTER_URL)) == 3

    @pytest.mark.parametrize(
        "lost_answer", [{"exc": requests.Timeout}, {"status_code": 502}]
    )
    def test_retry_after_a_lost_answer_gets_the_job_of_the_first_try(
        self, client, backend, lost_answer
    ):
        one_license = OneLicenseBackend(lost_answer)
        backend.post(REGISTER_URL, json=one_license)

        assert client.register(_request())

        assert client.job_id == "job1"
        assert one_license.jobs_made == 1
        assert len(_calls_to(backend, REGISTER_URL)) == 2

    def test_every_try_of_a_run_sends_the_same_key(self, client, backend, monkeypatch):
        monkeypatch.setattr("neuracore.login", lambda: None)
        answers = [*UNREACHABLE_ANSWERS, {"status_code": 401}, {"json": {"id": "job1"}}]
        backend.post(REGISTER_URL, answers)

        assert client.register(_request())

        keys = _registration_keys(backend)
        assert len(keys) == len(answers)
        assert len(set(keys)) == 1
        assert UUID(keys[0]).version == 4
        assert str(UUID(keys[0])) == keys[0]

    def test_two_runs_send_different_keys(self, clock, backend):
        backend.post(REGISTER_URL, json={"id": "job1"})

        for _ in range(2):
            assert LocalTrainingRunClient("org1", clock=clock).register(_request())

        first_key, second_key = _registration_keys(backend)
        assert first_key != second_key

    def test_keeps_the_key_the_caller_gives(self, client, backend):
        key = str(uuid4())
        backend.post(REGISTER_URL, json={"id": "job1"})

        assert client.register(_request().model_copy(update={"idempotency_key": key}))

        assert _registration_keys(backend) == [key]

    def test_goes_on_when_the_backend_answers_just_before_the_lease_passes(
        self, client, clock, backend
    ):
        backend.post(
            REGISTER_URL,
            json=_unreachable_then_answer(
                clock, LOCAL_TRAINING_RUN_LEASE_SECONDS - HEARTBEAT_INTERVAL_SECONDS
            ),
        )

        assert client.register(_request())

    def test_stops_when_unreachable_for_the_lease_since_the_first_try(
        self, client, clock, backend
    ):
        first_try = clock.now
        backend.post(REGISTER_URL, status_code=503)

        with pytest.raises(LocalTrainingRunUnreachableError, match="5 minutes"):
            client.register(_request())

        assert clock.now - first_try >= LOCAL_TRAINING_RUN_LEASE_SECONDS
        assert (
            clock.now - first_try
            < LOCAL_TRAINING_RUN_LEASE_SECONDS + HEARTBEAT_INTERVAL_SECONDS
        )


class TestAlgorithmLookup:
    def test_prefers_the_shared_algorithm(self, client, backend):
        backend.get(
            f"{ALGORITHMS_URL}?shared=true", json=[{"id": "shared1", "name": "ACT"}]
        )
        backend.get(
            f"{ALGORITHMS_URL}?shared=false", json=[{"id": "own1", "name": "ACT"}]
        )

        assert client.find_algorithm_id("ACT") == "shared1"

    def test_finds_an_algorithm_of_the_organization(self, client, backend):
        backend.get(f"{ALGORITHMS_URL}?shared=true", json=[])
        backend.get(
            f"{ALGORITHMS_URL}?shared=false", json=[{"id": "own1", "name": "ACT"}]
        )

        assert client.find_algorithm_id("ACT") == "own1"

    def test_an_algorithm_that_is_not_uploaded_fails_the_run(self, client, backend):
        backend.get(ALGORITHMS_URL, json=[])

        with pytest.raises(TrainingRunError, match="Upload the algorithm"):
            client.find_algorithm_id("ACT")


class TestReports:
    def test_metrics_report_is_a_run_report_without_values_json_cannot_carry(
        self, registered_client, backend
    ):
        backend.put(METRICS_URL, json={})

        registered_client.report_metrics(
            {"loss": {1: 0.5, 2: float("nan")}, "acc": {1: float("inf")}}
        )

        assert backend.last_request.qs == {"run_report": ["true"]}
        assert backend.last_request.json() == {
            "metrics": {"loss": {"data": {"1": 0.5}}, "acc": {"data": {}}}
        }

    def test_end_report_is_a_run_report_with_the_status_and_error(
        self, registered_client, backend
    ):
        backend.put(UPDATE_URL, json={})

        registered_client.report_end(TrainingJobStatus.FAILED, "Traceback")

        assert backend.last_request.qs == {"run_report": ["true"]}
        assert backend.last_request.json() == {"status": "FAILED", "error": "Traceback"}

    def test_phase_report_is_a_run_report_with_the_status(
        self, registered_client, backend
    ):
        backend.put(UPDATE_URL, json={})

        registered_client.report_phase(TrainingJobStatus.CALCULATING_STATISTICS)

        assert backend.last_request.qs == {"run_report": ["true"]}
        assert backend.last_request.json() == {"status": "CALCULATING_STATISTICS"}

    def test_phase_report_does_not_wait_while_unreachable(
        self, registered_client, backend
    ):
        backend.put(UPDATE_URL, status_code=503)

        with pytest.raises(ServerUnreachableError):
            registered_client.report_phase(TrainingJobStatus.TRAINING)

        assert backend.call_count == 1

    def test_lease_counts_from_the_answer_time_given_on_hand_over(self, clock):
        client = LocalTrainingRunClient(
            "org1",
            job_id="job1",
            last_answer_time=clock.now - LOCAL_TRAINING_RUN_LEASE_SECONDS,
            clock=clock,
        )

        assert client.lapsed()
