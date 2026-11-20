from __future__ import annotations

from unittest.mock import patch

import pytest
from neuracore_types import ImportSessionItemState

from neuracore.core.const import API_URL
from neuracore.importer.core.import_session import (
    ImportSessionError,
    create_import_session,
    list_import_session_item_keys,
)

ORG_ID = "test-org-id"
SESSIONS_URL = f"{API_URL}/org/{ORG_ID}/import-sessions"
ITEM_KEYS_URL = f"{SESSIONS_URL}/session-1/item-keys"
FINGERPRINT = "f" * 64


def _session_json(recording_count: int = 0) -> dict:
    return {
        "id": "session-1",
        "org_id": ORG_ID,
        "robot_id": "robot-1",
        "dataset_id": "dataset-1",
        "created_by": "user-1",
        "created_at": "2026-01-01T00:00:00Z",
        "expected_recording_count": 2,
        "recording_count": recording_count,
        "is_complete": recording_count == 2,
    }


@pytest.mark.usefixtures("mock_login", "reset_neuracore")
class TestCreateImportSession:
    def test_posts_the_fingerprint_with_the_robot_dataset_and_count(
        self, mock_auth_requests
    ):
        mock_auth_requests.post(SESSIONS_URL, status_code=201, json=_session_json())

        session = create_import_session("robot-1", "dataset-1", FINGERPRINT, 2)

        assert session.expected_recording_count == 2
        assert mock_auth_requests.request_history[-1].json() == {
            "robot_id": "robot-1",
            "dataset_id": "dataset-1",
            "fingerprint": FINGERPRINT,
            "expected_recording_count": 2,
            "label": None,
        }

    def test_a_label_and_a_resumed_session_are_accepted(self, mock_auth_requests):
        mock_auth_requests.post(
            SESSIONS_URL, status_code=200, json=_session_json(recording_count=1)
        )

        session = create_import_session(
            "robot-1", "dataset-1", FINGERPRINT, 2, label="retake"
        )

        assert session.recording_count == 1
        assert mock_auth_requests.request_history[-1].json()["label"] == "retake"

    def test_transient_failures_are_retried(self):
        with patch(
            "neuracore.importer.core.import_session.thread_local_session"
        ) as session_factory:
            session_factory.return_value.post.return_value.json.return_value = (
                _session_json()
            )

            create_import_session("robot-1", "dataset-1", FINGERPRINT, 2)

        session_factory.assert_called_once_with(retry_transient=True)

    @pytest.mark.parametrize(
        ("status_code", "body", "message"),
        [
            (503, {}, "HTTP 503"),
            (
                409,
                {
                    "detail": {
                        "error": "Import session exists with a different "
                        "expected recording count.",
                        "error_type": "IMPORT_SESSION_CONFLICT",
                        "status": 409,
                    }
                },
                "HTTP 409 IMPORT_SESSION_CONFLICT: Import session exists with a "
                "different expected recording count.",
            ),
            (404, {"detail": "Not Found"}, "does not support import"),
        ],
        ids=["server_error", "backend_error", "backend_without_sessions"],
    )
    def test_a_rejected_create_is_reported(
        self, mock_auth_requests, status_code, body, message
    ):
        mock_auth_requests.post(SESSIONS_URL, status_code=status_code, json=body)

        with pytest.raises(ImportSessionError, match=message):
            create_import_session("robot-1", "dataset-1", FINGERPRINT, 2)


@pytest.mark.usefixtures("mock_login", "reset_neuracore")
class TestListImportSessionItemKeys:
    def test_item_keys_follow_every_page(self, mock_auth_requests):
        mock_auth_requests.get(
            ITEM_KEYS_URL,
            [
                {"json": {"item_keys": ["a", "b"], "next_cursor": "b"}},
                {"json": {"item_keys": ["c"], "next_cursor": None}},
            ],
        )

        item_keys = list_import_session_item_keys(
            "session-1", ImportSessionItemState.IN_FLIGHT
        )

        requests = [
            r for r in mock_auth_requests.request_history if r.path.endswith("keys")
        ]
        assert item_keys == {"a", "b", "c"}
        assert [r.qs for r in requests] == [
            {"state": ["in_flight"]},
            {"state": ["in_flight"], "cursor": ["b"]},
        ]
