"""Fixtures for the tests of local training run reports."""

from collections.abc import Iterator
from unittest.mock import patch

import pytest
import requests_mock

CLIENT_MODULE = "neuracore.ml.logging.local_training_run_client"
API_URL = "http://neuracore.test/api"


class FakeClock:
    """A monotonic clock that moves only when a test or a sleep moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def backend() -> Iterator[requests_mock.Mocker]:
    """Neuracore at API_URL, with a logged in user and no answers yet."""
    with (
        requests_mock.Mocker() as mocker,
        patch(f"{CLIENT_MODULE}.API_URL", API_URL),
        patch(f"{CLIENT_MODULE}.get_auth") as get_auth,
    ):
        get_auth.return_value.is_authenticated = True
        get_auth.return_value.get_headers.return_value = {}
        yield mocker


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()
