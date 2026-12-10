"""The Claude CLI client returns the CLI's text and does not pass an API key."""

import json
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from neuracore.ml.code_policy.cli_bridge import _tunnel_url, serve
from neuracore.ml.code_policy.clients import CLI_BRIDGE_HEADER, ClaudeCliClient


def test_cli_client_returns_stdout(monkeypatch):
    def fake_run(command, input, text, capture_output, timeout, check):
        assert command[:2] == ["claude", "-p"]
        assert "--tools" in command
        assert input == "write a policy"
        assert "sk-" not in command
        return subprocess.CompletedProcess(
            command, 0, stdout="class Policy:\n    pass\n", stderr=""
        )

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/claude"
    )
    monkeypatch.setattr("neuracore.ml.code_policy.clients.subprocess.run", fake_run)

    assert (
        ClaudeCliClient("sonnet").complete("write a policy")
        == "class Policy:\n    pass"
    )


def test_cli_client_reports_a_missing_binary(monkeypatch):
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: None
    )

    with pytest.raises(RuntimeError, match="not installed"):
        ClaudeCliClient("sonnet").complete("write a policy")


def test_cli_client_calls_the_bridge_instead_of_the_local_binary(monkeypatch):
    def fake_urlopen(request, timeout):
        assert request.full_url == "https://tunnel.example/complete"
        assert request.get_header("Authorization") == "Bearer bridge-token"
        assert request.get_header("Ngrok-skip-browser-warning") == "1"
        assert timeout == 660
        body = json.loads(request.data.decode())
        assert body == {"model": "sonnet", "prompt": "write a policy"}
        assert "sk-" not in request.full_url

        class Response:
            def read(self):
                return b'{"text": "class Policy:\\n    pass\\n"}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Response()

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which",
        lambda name: (_ for _ in ()).throw(AssertionError("local CLI")),
    )

    assert (
        ClaudeCliClient("sonnet", "https://tunnel.example", "bridge-token").complete(
            "write a policy"
        )
        == "class Policy:\n    pass"
    )


class _Upstream(BaseHTTPRequestHandler):
    forwarded_bridge_header = None

    def do_GET(self):
        type(self).forwarded_bridge_header = self.headers.get(CLI_BRIDGE_HEADER)
        body = self.path.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def test_bridge_runs_the_cli_and_forwards_the_api(monkeypatch):
    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.run_claude_cli",
        lambda model, prompt: f"{model}:{prompt}",
    )
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    bridge = serve(
        "127.0.0.1",
        0,
        "bridge-token",
        f"http://127.0.0.1:{upstream.server_address[1]}",
    )
    bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
    bridge_thread.start()
    base = f"http://127.0.0.1:{bridge.server_address[1]}"
    try:
        health = urllib.request.urlopen(f"{base}/health", timeout=5)
        assert json.loads(health.read().decode()) == {"ok": True}

        denied = urllib.request.Request(f"{base}/complete", data=b"{}", method="POST")
        with pytest.raises(urllib.error.HTTPError) as missing_token:
            urllib.request.urlopen(denied, timeout=5)
        assert missing_token.value.code == 401

        accepted = urllib.request.Request(
            f"{base}/complete",
            data=json.dumps({"model": "sonnet", "prompt": "write"}).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer bridge-token",
            },
        )
        reply = json.loads(urllib.request.urlopen(accepted, timeout=5).read().decode())
        assert reply["text"] == "sonnet:write"

        proxied = urllib.request.Request(
            f"{base}/api/org/jobs",
            headers={CLI_BRIDGE_HEADER: "bridge-token"},
        )
        assert urllib.request.urlopen(proxied, timeout=5).read() == b"/api/org/jobs"
        assert _Upstream.forwarded_bridge_header is None

        blocked = urllib.request.Request(f"{base}/api/org/jobs")
        with pytest.raises(urllib.error.HTTPError) as missing_header:
            urllib.request.urlopen(blocked, timeout=5)
        assert missing_header.value.code == 401
    finally:
        bridge.shutdown()
        upstream.shutdown()


def test_tunnel_url_uses_the_bridge_port(monkeypatch):
    class Response:
        def read(self):
            return json.dumps({
                "tunnels": [
                    {
                        "public_url": "https://api.example",
                        "config": {"addr": "http://localhost:8000"},
                    },
                    {
                        "public_url": "https://bridge.example",
                        "config": {"addr": "http://localhost:8765"},
                    },
                ]
            }).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.urlopen",
        lambda *args, **kwargs: Response(),
    )

    assert _tunnel_url("http://127.0.0.1:4040", 8765) == "https://bridge.example"
