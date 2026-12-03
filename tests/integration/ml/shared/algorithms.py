"""Algorithm upload and validation helpers for ML integration tests."""

import io
import logging
import time
import zipfile
from pathlib import Path

import requests

from neuracore.core.auth import get_auth
from neuracore.core.const import API_URL

logger = logging.getLogger(__name__)


def raise_for_status_with_detail(response: requests.Response) -> None:
    """Raise HTTP errors with the backend response body attached."""
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise requests.HTTPError(
            f"{exc}\nResponse body: {response.text}",
            response=response,
            request=response.request,
        ) from exc


def zip_fixture_directory(fixture_directory: Path) -> bytes:
    """Pack a directory tree into a ZIP archive and return the raw bytes.

    Excludes __pycache__ directories to keep the archive clean.
    """
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(
        zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED
    ) as zip_archive:
        for file_path in sorted(fixture_directory.rglob("*")):
            if file_path.is_file() and "__pycache__" not in file_path.parts:
                archive_path = file_path.relative_to(fixture_directory)
                zip_archive.write(file_path, archive_path)
    return zip_buffer.getvalue()


def upload_algorithm(
    org_id: str,
    algorithm_zip_bytes: bytes,
    algorithm_name: str,
    algorithm_description: str,
) -> dict:
    """Upload a ZIP-packaged algorithm to the Neuracore API.

    Returns the Algorithm dict from the upload response. The backend will
    immediately spin up a GCE validation job and return status "validating".
    """
    auth = get_auth()
    response = requests.post(
        f"{API_URL}/org/{org_id}/algorithms",
        headers=auth.get_headers(),
        files={
            "algorithm_file": (
                f"{algorithm_name}.zip",
                algorithm_zip_bytes,
                "application/zip",
            )
        },
        data={
            "name": algorithm_name,
            "description": algorithm_description,
        },
    )
    raise_for_status_with_detail(response)
    return response.json()


def get_algorithm(org_id: str, algorithm_id: str) -> dict:
    """Fetch the current Algorithm metadata from the Neuracore API."""
    auth = get_auth()
    response = requests.get(
        f"{API_URL}/org/{org_id}/algorithms/{algorithm_id}",
        headers=auth.get_headers(),
    )
    raise_for_status_with_detail(response)
    return response.json()


def delete_algorithm(org_id: str, algorithm_id: str) -> None:
    """Delete an algorithm by ID via the Neuracore API."""
    auth = get_auth()
    response = requests.delete(
        f"{API_URL}/org/{org_id}/algorithms/{algorithm_id}",
        headers=auth.get_headers(),
    )
    raise_for_status_with_detail(response)


def poll_until_validation_complete(
    org_id: str,
    algorithm_id: str,
    timeout_minutes: int,
    polling_interval_seconds: int,
) -> dict:
    """Poll the algorithm endpoint until validation leaves the "validating" state.

    Returns the final Algorithm dict once status is "available" or
    "validation_failed". Raises TimeoutError if the deadline is exceeded.
    """
    deadline = time.time() + timeout_minutes * 60
    algorithm_data: dict = {}
    while time.time() < deadline:
        algorithm_data = get_algorithm(org_id, algorithm_id)
        current_status = algorithm_data["validation_status"]
        logger.info(
            "Algorithm %s — validation status: %s", algorithm_id, current_status
        )
        if current_status != "validating":
            return algorithm_data
        time.sleep(polling_interval_seconds)

    raise TimeoutError(
        f"Algorithm validation did not complete within {timeout_minutes} minutes. "
        f"Last known status: {algorithm_data.get('validation_status', 'unknown')}"
    )
