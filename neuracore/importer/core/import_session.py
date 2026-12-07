"""Client for the import sessions that track a dataset import's saved items."""

import requests
from neuracore_types import (
    ImportSession,
    ImportSessionCreateRequest,
    ImportSessionItemKeysPage,
    ImportSessionItemState,
)

from neuracore.core.auth import get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import API_URL
from neuracore.core.utils.http_errors import extract_error_detail, extract_error_type
from neuracore.core.utils.http_session import thread_local_session

from .exceptions import ImporterError


class ImportSessionError(ImporterError):
    """Raised when an import session request fails."""


def _sessions_url(org_id: str) -> str:
    return f"{API_URL}/org/{org_id}/import-sessions"


def _raise_for_status(response: requests.Response, action: str) -> None:
    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as e:
        detail = extract_error_detail(response)
        error_type = extract_error_type(response)
        message = f"Failed to {action}: HTTP {response.status_code}"
        if error_type:
            message += f" {error_type}"
        if detail:
            message += f": {detail}"
        if response.status_code in (404, 405) and detail in (
            "Not Found",
            "Method Not Allowed",
        ):
            message += (
                ". The Neuracore backend does not support import sessions; "
                "upgrade the backend or use an older neuracore release."
            )
        raise ImportSessionError(message) from e


def create_import_session(
    robot_id: str,
    dataset_id: str,
    fingerprint: str,
    expected_recording_count: int,
    label: str | None = None,
) -> ImportSession:
    """Create the import session for the selected items, or resume it.

    The same robot, dataset, fingerprint and label always name the same
    session, so a rerun of an import gets the session it created before.

    Args:
        robot_id: Robot the imported recordings belong to.
        dataset_id: Dataset the imported recordings are saved to.
        fingerprint: Identifies the import source and the items it selected.
        expected_recording_count: Number of items selected for import; the
            session is complete once that many distinct items are saved.
        label: Starts a separate session for the same source when set.

    Returns:
        The new or resumed import session.

    Raises:
        ImportSessionError: If the session could not be created.
    """
    request = ImportSessionCreateRequest(
        robot_id=robot_id,
        dataset_id=dataset_id,
        fingerprint=fingerprint,
        expected_recording_count=expected_recording_count,
        label=label,
    )
    try:
        response = thread_local_session(retry_transient=True).post(
            _sessions_url(get_current_org()),
            json=request.model_dump(mode="json"),
            headers=get_auth().get_headers(),
        )
    except requests.exceptions.RequestException as e:
        raise ImportSessionError(f"Failed to create import session: {e}") from e
    _raise_for_status(response, "create import session")
    return ImportSession.model_validate(response.json())


def list_import_session_item_keys(
    session_id: str, state: ImportSessionItemState
) -> set[str]:
    """List every saved or in-flight item key of an import session.

    Raises:
        ImportSessionError: If a page could not be fetched.
    """
    url = f"{_sessions_url(get_current_org())}/{session_id}/item-keys"
    item_keys: set[str] = set()
    cursor: str | None = None
    while True:
        params = {"state": state.value}
        if cursor is not None:
            params["cursor"] = cursor
        try:
            response = thread_local_session(retry_transient=True).get(
                url, params=params, headers=get_auth().get_headers()
            )
        except requests.exceptions.RequestException as e:
            raise ImportSessionError(
                f"Failed to list import session item keys: {e}"
            ) from e
        _raise_for_status(response, "list import session item keys")
        page = ImportSessionItemKeysPage.model_validate(response.json())
        item_keys.update(page.item_keys)
        if page.next_cursor is None:
            return item_keys
        cursor = page.next_cursor
