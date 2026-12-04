"""Endpoint helpers for ML integration tests."""

import logging
import time

import neuracore as nc

logger = logging.getLogger(__name__)

ENDPOINT_CREATING = "creating"
ENDPOINT_POLL_SECONDS = 20
ENDPOINT_TIMEOUT_MINUTES = 30


def wait_for_endpoint(
    endpoint_id: str, timeout_minutes: int = ENDPOINT_TIMEOUT_MINUTES
) -> str:
    """Poll until the endpoint leaves the creating state; return its status."""
    deadline = time.time() + timeout_minutes * 60
    while True:
        status = nc.get_endpoint_status(endpoint_id=endpoint_id)
        logger.info(f"Endpoint {endpoint_id}: {status}")
        if status != ENDPOINT_CREATING:
            return status
        assert time.time() < deadline, (
            f"Endpoint {endpoint_id} did not become "
            f"active within {timeout_minutes} minutes"
        )
        time.sleep(ENDPOINT_POLL_SECONDS)
