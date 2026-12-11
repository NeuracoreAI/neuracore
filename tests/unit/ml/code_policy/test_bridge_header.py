"""SDK calls through the tunnel carry the bridge token."""

import requests

from neuracore.core.auth import get_auth
from neuracore.core.utils.http_session import (
    install_session_headers,
    thread_local_session,
)
from neuracore.ml.code_policy.__main__ import _install_bridge_header
from neuracore.ml.code_policy.clients import CLI_BRIDGE_HEADER, NGROK_SKIP_HEADER


def test_version_check_carries_the_bridge_token(monkeypatch):
    monkeypatch.setenv("CODE_POLICY_CLI_TOKEN", "bridge-token")
    auth = get_auth()
    original = auth.get_headers
    existing = thread_local_session(retry_transient=True, retry_read_timeout=True)
    try:
        _install_bridge_header()
        prepared = existing.prepare_request(
            requests.Request("GET", "http://bridge.example/api/auth/verify-version")
        )
        assert prepared.headers[CLI_BRIDGE_HEADER] == "bridge-token"
        assert prepared.headers[NGROK_SKIP_HEADER] == "1"

        with_auth = existing.prepare_request(
            requests.Request(
                "GET",
                "http://bridge.example/api/org-management/my-orgs",
                headers={"Authorization": "Bearer jwt"},
            )
        )
        assert with_auth.headers[CLI_BRIDGE_HEADER] == "bridge-token"
        assert with_auth.headers["Authorization"] == "Bearer jwt"

        created_after = thread_local_session().prepare_request(
            requests.Request("POST", "http://bridge.example/api/auth/verify-api-key")
        )
        assert created_after.headers[CLI_BRIDGE_HEADER] == "bridge-token"
    finally:
        auth.get_headers = original
        install_session_headers({})
