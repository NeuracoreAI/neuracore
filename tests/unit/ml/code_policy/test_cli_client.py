"""The Claude CLI client returns the CLI's text and does not pass an API key."""

import base64
import json
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO

import pytest
from neuracore_types import CodePolicyProvider

from neuracore.ml.code_policy.cli_bridge import _tunnel_url, serve
from neuracore.ml.code_policy.clients import (
    CLI_BRIDGE_HEADER,
    QWEN_CHAT_URL,
    QWEN_TIMEOUT_SECONDS,
    ClaudeCliClient,
    CodingAgentClient,
    GrokCliClient,
    PolicyBundle,
)


@pytest.fixture(autouse=True)
def _stub_claude_cli_version(monkeypatch):
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients._claude_cli_version",
        lambda: "2.1.0",
    )


def _response(payload: bytes, chunk: int | None = None):
    """A response whose ``read`` can return the body in pieces."""

    class Response:
        def __init__(self) -> None:
            self._pending = payload

        def read(self, amt: int = -1) -> bytes:
            if not self._pending:
                return b""
            if chunk is not None:
                amt = chunk
            if amt is None or amt < 0 or amt >= len(self._pending):
                data, self._pending = self._pending, b""
                return data
            data, self._pending = self._pending[:amt], self._pending[amt:]
            return data

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    return Response()


class _FakeStdin:
    def __init__(self) -> None:
        self.value = ""

    def write(self, text: str) -> int:
        self.value += text
        return len(text)

    def close(self) -> None:
        return None


def _stream_json_reply(text: str, extra_events: list[dict] | None = None) -> str:
    events = list(extra_events or [])
    events.append({
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": text,
        "num_turns": 1,
        "duration_ms": 1200,
        "duration_api_ms": 900,
        "total_cost_usd": 0.01,
        "usage": {"input_tokens": 10, "output_tokens": 4},
    })
    return "".join(json.dumps(event) + "\n" for event in events)


class _FakeClaudeProcess:
    def __init__(self, command, reply: str) -> None:
        self.args = command
        self.returncode = 0
        self.stdin = _FakeStdin()
        self.stdout = StringIO(reply)
        self.stderr = StringIO("")

    def wait(self, timeout=None) -> int:
        del timeout
        return self.returncode


def _fake_claude_popen(reply: str, on_start=None):
    def fake_popen(command, stdin, stdout, stderr, text, cwd=None):
        del stdin, stdout, stderr, text
        if on_start is not None:
            on_start(command, cwd)
        return _FakeClaudeProcess(command, reply)

    return fake_popen


def test_cli_client_returns_stdout(monkeypatch):
    def on_start(command, cwd):
        del cwd
        assert command[:2] == ["claude", "-p"]
        assert command[command.index("--output-format") + 1] == "stream-json"
        assert "--verbose" in command
        assert "--effort" not in command
        assert command[command.index("--tools") + 1] == ""
        assert "--permission-mode" not in command
        system_prompt = command[command.index("--system-prompt") + 1]
        assert "class Policy" in system_prompt
        assert "memory" in system_prompt
        assert "--bare" not in command
        assert "sk-" not in command

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/claude"
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.subprocess.Popen",
        _fake_claude_popen(_stream_json_reply("class Policy:\n    pass\n"), on_start),
    )

    bundle = ClaudeCliClient("sonnet").complete("write a policy")
    assert bundle.policy_source == "class Policy:\n    pass"


def test_cli_client_passes_the_effort_level(monkeypatch):
    def on_start(command, cwd):
        del cwd
        assert command[command.index("--effort") + 1] == "xhigh"

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/claude"
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.subprocess.Popen",
        _fake_claude_popen(_stream_json_reply("class Policy:\n"), on_start),
    )

    bundle = ClaudeCliClient("sonnet", effort="xhigh").complete("write a policy")
    assert bundle.policy_source == "class Policy:"


def test_cli_client_logs_thinking_tools_and_the_session_end(monkeypatch, caplog):
    thinking = "The grasp pose depends on the yellow blob. " + ("detail " * 200)
    reply = _stream_json_reply(
        "class Policy:\n    pass\n",
        [
            {
                "type": "system",
                "subtype": "init",
                "model": "sonnet",
                "tools": ["Read", "Write"],
                "permissionMode": "acceptEdits",
                "claude_code_version": "2.1.0",
            },
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {
                            "type": "tool_use",
                            "id": "tool_1",
                            "name": "Bash",
                            "input": {"command": "python3 fit.py"},
                        },
                    ]
                },
            },
            {
                "type": "user",
                "message": {
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "tool_1",
                        "content": "Check summary: skill_transitions FAIL",
                    }]
                },
            },
        ],
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/claude"
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.subprocess.Popen",
        _fake_claude_popen(reply),
    )

    with caplog.at_level("INFO", logger="neuracore.ml.code_policy.clients"):
        bundle = ClaudeCliClient("sonnet").complete("write a policy")

    assert bundle.policy_source == "class Policy:\n    pass"
    assert "Claude session started model=sonnet" in caplog.text
    assert "Claude version in use: resolved_model=sonnet cli=2.1.0" in caplog.text
    assert f"Claude thinking ({len(thinking)} chars):" in caplog.text
    assert "The grasp pose depends on the yellow blob." in caplog.text
    assert thinking not in caplog.text
    assert "Claude tool Bash python3 fit.py" in caplog.text
    assert (
        "Claude tool Bash result: Check summary: skill_transitions FAIL" in caplog.text
    )
    assert "Claude session ended success" in caplog.text
    assert "Claude final reply: class Policy: pass" in caplog.text


def test_cli_client_sends_effort_to_the_bridge(monkeypatch):
    def fake_urlopen(request, timeout):
        del timeout
        body = json.loads(request.data.decode())
        assert body["effort"] == "high"
        return _response(b'{"text": "class Policy:\\n    pass\\n"}')

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )

    bundle = ClaudeCliClient(
        "sonnet", "https://tunnel.example", "bridge-token", "high"
    ).complete("write a policy")
    assert "class Policy" in bundle.policy_source


def test_anthropic_client_sends_effort(monkeypatch):
    def fake_urlopen(request, timeout):
        del timeout
        body = json.loads(request.data.decode())
        assert body["output_config"] == {"effort": "max"}
        return _response(
            json.dumps(
                {"content": [{"type": "text", "text": "class Policy:\n"}]}
            ).encode()
        )

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )

    bundle = CodingAgentClient(
        CodePolicyProvider.ANTHROPIC, "claude-sonnet", "sk-test", "max"
    ).complete("write a policy")
    assert bundle.policy_source == "class Policy:\n"


def test_qwen_client_calls_the_cloud_run_chat_endpoint(monkeypatch):
    def fake_urlopen(request, timeout):
        assert request.full_url == QWEN_CHAT_URL
        assert request.get_header("Authorization") == "Bearer sk-qwen"
        assert timeout == QWEN_TIMEOUT_SECONDS
        body = json.loads(request.data.decode())
        assert body == {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "write a policy"}],
        }
        return _response(
            json.dumps(
                {"choices": [{"message": {"content": "class Policy:\n"}}]}
            ).encode()
        )

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )

    bundle = CodingAgentClient(
        CodePolicyProvider.QWEN, "qwen4", "sk-qwen", "high"
    ).complete("write a policy")
    assert bundle.policy_source == "class Policy:\n"


def _choice(message: dict) -> bytes:
    return json.dumps({"choices": [{"message": message}]}).encode()


def _write_call(name: str, content: str, call_id: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "write_file",
            "arguments": json.dumps({"path": name, "content": content}),
        },
    }


def test_qwen_workspace_writes_the_bundle_and_runs_fit(monkeypatch, tmp_path):
    files = {
        "policy.py": "class Policy:\n    pass\n",
        "fit.py": "print('fit')\n",
        "parameters.json": "{}\n",
        "fit_report.json": "{}\n",
        "README.md": "notes\n",
    }
    calls = []
    saved = []

    def fake_urlopen(request, timeout):
        assert request.full_url == QWEN_CHAT_URL
        assert timeout == QWEN_TIMEOUT_SECONDS
        body = json.loads(request.data.decode())
        calls.append(body)
        if len(calls) == 1:
            assert body["messages"][0]["content"].startswith(
                "You are in a demonstration"
            )
            assert any(
                tool["function"]["name"] == "write_file" for tool in body["tools"]
            )
            return _response(
                _choice({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _write_call(name, text, f"call-{index}")
                        for index, (name, text) in enumerate(files.items())
                    ],
                })
            )
        if len(calls) == 2:
            assert calls[1]["messages"][-1]["role"] == "tool"
            return _response(
                _choice({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call-run",
                        "type": "function",
                        "function": {
                            "name": "run_python",
                            "arguments": json.dumps({"path": "fit.py"}),
                        },
                    }],
                })
            )
        return _response(_choice({"role": "assistant", "content": "done"}))

    def fake_run(command, cwd, capture_output, text, timeout, env, check):
        del capture_output, text, timeout, check
        assert command[0]
        assert command[1].endswith("fit.py")
        assert cwd == str(tmp_path)
        assert "CODE_POLICY_API_KEY" not in env
        return subprocess.CompletedProcess(command, 0, stdout="fitted\n", stderr="")

    monkeypatch.setenv("CODE_POLICY_API_KEY", "secret")
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    monkeypatch.setattr("neuracore.ml.code_policy.clients.subprocess.run", fake_run)
    client = CodingAgentClient(CodePolicyProvider.QWEN, "qwen4", "sk-qwen")
    client.bind_workspace(str(tmp_path))
    client.watch(saved.append)

    bundle = client.complete("write a policy")

    assert bundle.policy_source == files["policy.py"]
    assert bundle.fit_source == files["fit.py"]
    assert bundle.parameters == "{}\n"
    assert bundle.readme == "notes\n"
    assert saved[-1].policy_source == files["policy.py"]
    assert (tmp_path / "fit.py").read_text() == files["fit.py"]


def test_qwen_workspace_refuses_a_path_outside_it(monkeypatch, tmp_path):
    calls = []

    def fake_urlopen(request, timeout):
        del timeout
        body = json.loads(request.data.decode())
        calls.append(body)
        if len(calls) == 1:
            return _response(
                _choice({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _write_call("../outside.txt", "nope", "call-out"),
                    ],
                })
            )
        return _response(_choice({"role": "assistant", "content": "done"}))

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    client = CodingAgentClient(CodePolicyProvider.QWEN, "qwen4", "sk-qwen")
    client.bind_workspace(str(tmp_path))

    with pytest.raises(RuntimeError, match="did not write policy.py"):
        client.complete("write a policy")

    result = calls[1]["messages"][-1]["content"]
    assert "workspace" in result
    assert not (tmp_path.parent / "outside.txt").exists()


def test_qwen_workspace_logs_a_text_reply_and_missing_files(
    monkeypatch, tmp_path, caplog
):
    def fake_urlopen(request, timeout):
        del request, timeout
        return _response(
            json.dumps({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "I cannot write files from here.",
                    },
                }],
                "usage": {"total_tokens": 12},
            }).encode()
        )

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    client = CodingAgentClient(CodePolicyProvider.QWEN, "qwen4", "sk-qwen")
    client.bind_workspace(str(tmp_path))

    with (
        caplog.at_level("INFO", logger="neuracore.ml.code_policy.clients"),
        pytest.raises(RuntimeError, match="did not write policy.py") as raised,
    ):
        client.complete("write a policy")

    message = str(raised.value)
    assert "After 1 turns and 0 tool calls" in message
    assert "finish=stop" in message
    assert "policy.py=missing" in message
    assert "I cannot write files from here." in message
    assert "stopped without tool calls" in caplog.text
    assert "Qwen turn 1/24" in caplog.text


def test_qwen_http_error_includes_the_response_body(monkeypatch):
    def fake_urlopen(request, timeout):
        del timeout
        raise urllib.error.HTTPError(
            request.full_url,
            400,
            "Bad Request",
            None,
            BytesIO(b'{"error":"tools are not supported"}'),
        )

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    client = CodingAgentClient(CodePolicyProvider.QWEN, "qwen4", "sk-qwen")

    with pytest.raises(RuntimeError, match="tools are not supported"):
        client.complete("write a policy")


def test_bridge_forwards_effort_and_rejects_an_unknown_level(monkeypatch):
    seen = {}

    def fake_cli(model, prompt, workspace=None, effort=None, on_log=None):
        del model, prompt, workspace, on_log
        seen["effort"] = effort
        return "class Policy:\n    pass\n"

    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.run_claude_cli",
        fake_cli,
    )
    bridge = serve("127.0.0.1", 0, "bridge-token", "http://127.0.0.1:9")
    bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
    bridge_thread.start()
    base = f"http://127.0.0.1:{bridge.server_address[1]}"
    try:
        accepted = urllib.request.Request(
            f"{base}/complete",
            data=json.dumps({
                "model": "sonnet",
                "prompt": "write",
                "effort": "medium",
            }).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer bridge-token",
            },
        )
        urllib.request.urlopen(accepted, timeout=5).read()
        assert seen["effort"] == "medium"

        rejected = urllib.request.Request(
            f"{base}/complete",
            data=json.dumps({
                "model": "sonnet",
                "prompt": "write",
                "effort": "ultra",
            }).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer bridge-token",
            },
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(rejected, timeout=5)
        assert error.value.code == 400
    finally:
        bridge.shutdown()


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

        return _response(b'{"text": "class Policy:\\n    pass\\n"}')

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which",
        lambda name: (_ for _ in ()).throw(AssertionError("local CLI")),
    )

    bundle = ClaudeCliClient(
        "sonnet", "https://tunnel.example", "bridge-token"
    ).complete("write a policy")
    assert bundle.policy_source == "class Policy:\n    pass"


def test_cli_client_keeps_a_figure_and_drops_a_bad_path(monkeypatch):
    png = base64.b64encode(b"\x89PNG\r\n\x1a\nrest").decode()

    def fake_urlopen(request, timeout):
        del request, timeout

        return _response(
            json.dumps({
                "text": "class Policy:\n    pass\n",
                "figures": {
                    "checks/feature_robustness.png": png,
                    "../secret.png": png,
                    "checks/notes.png": base64.b64encode(b"nope").decode(),
                },
            }).encode()
        )

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    bundle = ClaudeCliClient(
        "sonnet", "https://tunnel.example", "bridge-token"
    ).complete("write a policy")
    assert bundle.figures == {"checks/feature_robustness.png": png}


def test_cli_client_saves_a_file_before_the_final_reply(monkeypatch, caplog):
    png = base64.b64encode(b"\x89PNG\r\n\x1a\nrest").decode()
    partial = json.dumps({
        "files": {"policy.py": "class Policy:\n    pass\n"},
        "figures": {
            "checks/feature_robustness.png": png,
            "../secret.png": png,
        },
    }).encode()
    final = json.dumps({
        "text": "class Policy:\n    pass\n",
        "files": {
            "policy.py": "class Policy:\n    pass\n",
            "fit.py": "from policy import Policy\n",
        },
    }).encode()

    def fake_urlopen(request, timeout):
        del request, timeout
        log_line = json.dumps({"log": "Claude thinking (12 chars): fit first"}).encode()
        return _response(b"\n" + log_line + b"\n" + partial + b"\n" + final, chunk=24)

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    saved: list[PolicyBundle] = []
    client = ClaudeCliClient("sonnet", "https://tunnel.example", "bridge-token")
    client.watch(saved.append)

    with caplog.at_level("INFO", logger="neuracore.ml.code_policy.clients"):
        bundle = client.complete("write a policy")

    assert len(saved) == 1
    assert saved[0].policy_source == "class Policy:\n    pass\n"
    assert saved[0].fit_source == ""
    assert saved[0].figures == {"checks/feature_robustness.png": png}
    assert bundle.fit_source == "from policy import Policy\n"
    assert bundle.policy_source == "class Policy:\n    pass"
    assert "Asking Claude sonnet effort=default via bridge." in caplog.text
    assert "Claude thinking (12 chars): fit first" in caplog.text
    assert "Claude CLI still running" in caplog.text
    assert "Claude wrote policy.py and checks/feature_robustness.png." in caplog.text
    assert "Claude finished. policy.py, fit.py" in caplog.text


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
        lambda model, prompt, workspace=None, effort=None, on_log=None: (
            f"{model}:{prompt}"
        ),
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


def test_bridge_returns_check_figures(monkeypatch):
    png = base64.b64encode(b"\x89PNG\r\n\x1a\nrest").decode()
    bundle = PolicyBundle(
        policy_source="class Policy:\n    pass\n",
        fit_source="from policy import Policy\n",
        parameters="{}",
        fit_report="{}",
        readme="Goals.\n",
        figures={"checks/feature_robustness.png": png},
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.run_claude_cli",
        lambda model, prompt, workspace=None, effort=None, on_log=None: bundle,
    )
    bridge = serve("127.0.0.1", 0, "bridge-token", "http://127.0.0.1:9")
    bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
    bridge_thread.start()
    base = f"http://127.0.0.1:{bridge.server_address[1]}"
    try:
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
        assert reply["figures"] == {"checks/feature_robustness.png": png}
    finally:
        bridge.shutdown()


def test_bridge_runs_claude_in_the_uploaded_workspace(monkeypatch):
    import io
    import tarfile
    from pathlib import Path

    def fake_cli(model, prompt, workspace=None, effort=None, on_log=None):
        del prompt, effort, on_log
        assert model == "sonnet"
        assert workspace is not None
        assert (Path(workspace) / "manifest.json").is_file()
        return "class Policy:\n    pass\n"

    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.run_claude_cli",
        fake_cli,
    )
    bridge = serve("127.0.0.1", 0, "bridge-token", "http://127.0.0.1:9")
    bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
    bridge_thread.start()
    base = f"http://127.0.0.1:{bridge.server_address[1]}"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as handle:
        payload = b'{"frequency": 50}\n'
        info = tarfile.TarInfo("manifest.json")
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
    body = archive.getvalue()
    try:
        uploaded = urllib.request.Request(
            f"{base}/workspace",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/gzip",
                "Authorization": "Bearer bridge-token",
            },
        )
        workspace_id = json.loads(
            urllib.request.urlopen(uploaded, timeout=5).read().decode()
        )["id"]
        accepted = urllib.request.Request(
            f"{base}/complete",
            data=json.dumps({
                "model": "sonnet",
                "prompt": "write",
                "workspace_id": workspace_id,
            }).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer bridge-token",
            },
        )
        reply = json.loads(urllib.request.urlopen(accepted, timeout=5).read().decode())
        assert reply["text"] == "class Policy:\n    pass\n"
    finally:
        bridge.shutdown()


def test_complete_sends_bytes_while_the_cli_is_still_running(monkeypatch):
    import socket
    import time

    started = threading.Event()
    release = threading.Event()

    def slow_cli(model, prompt, workspace=None, effort=None, on_log=None):
        del workspace, effort
        if on_log is not None:
            on_log("Claude thinking (4 chars): plan")
        started.set()
        assert release.wait(5)
        return f"{model}:{prompt}"

    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.run_claude_cli",
        slow_cli,
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge._KEEPALIVE_INTERVAL_S",
        0.05,
    )
    bridge = serve("127.0.0.1", 0, "bridge-token", "http://127.0.0.1:9")
    bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
    bridge_thread.start()
    host, port = bridge.server_address
    body = json.dumps({"model": "sonnet", "prompt": "write"}).encode()
    request = (
        f"POST /complete HTTP/1.1\r\nHost: {host}:{port}\r\n"
        "Authorization: Bearer bridge-token\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Content-Type: application/json\r\n"
        "Connection: close\r\n\r\n"
    ).encode() + body
    try:
        sock = socket.create_connection((host, port), timeout=5)
        sock.sendall(request)
        received = b""
        deadline = time.monotonic() + 2
        while b"\r\n\r\n" not in received and time.monotonic() < deadline:
            received += sock.recv(4096)
        assert started.wait(2)
        # A chunk arrives before the CLI is released, so the tunnel is not idle.
        while (
            b"Claude thinking (4 chars): plan" not in received
            and time.monotonic() < deadline
        ):
            received += sock.recv(4096)
        assert b"Claude thinking (4 chars): plan" in received
        assert b"sonnet:write" not in received
        release.set()
        while time.monotonic() < deadline + 3:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
        assert b"sonnet:write" in received
    finally:
        release.set()
        bridge.shutdown()


def test_bridge_sends_a_written_file_before_the_cli_exits(monkeypatch):
    import io
    import os
    import socket
    import tarfile
    import time

    started = threading.Event()
    release = threading.Event()

    def slow_cli(model, prompt, workspace=None, effort=None, on_log=None):
        del model, prompt, effort, on_log
        assert workspace is not None
        with open(
            os.path.join(workspace, "policy.py"), "w", encoding="utf-8"
        ) as handle:
            handle.write("class Policy:\n    pass\n")
        os.makedirs(os.path.join(workspace, "checks"), exist_ok=True)
        with open(
            os.path.join(workspace, "checks", "feature_robustness.png"), "wb"
        ) as handle:
            handle.write(b"\x89PNG\r\n\x1a\nrest")
        started.set()
        assert release.wait(5)
        return "class Policy:\n    pass\n"

    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.run_claude_cli",
        slow_cli,
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge._OUTPUT_POLL_S",
        0.05,
    )
    bridge = serve("127.0.0.1", 0, "bridge-token", "http://127.0.0.1:9")
    bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
    bridge_thread.start()
    host, port = bridge.server_address
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as handle:
        payload = b"{}\n"
        info = tarfile.TarInfo("manifest.json")
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
    try:
        uploaded = urllib.request.Request(
            f"http://{host}:{port}/workspace",
            data=archive.getvalue(),
            method="POST",
            headers={
                "Content-Type": "application/gzip",
                "Authorization": "Bearer bridge-token",
            },
        )
        workspace_id = json.loads(
            urllib.request.urlopen(uploaded, timeout=5).read().decode()
        )["id"]
        body = json.dumps({
            "model": "sonnet",
            "prompt": "write",
            "workspace_id": workspace_id,
        }).encode()
        request = (
            f"POST /complete HTTP/1.1\r\nHost: {host}:{port}\r\n"
            "Authorization: Bearer bridge-token\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Content-Type: application/json\r\n"
            "Connection: close\r\n\r\n"
        ).encode() + body
        sock = socket.create_connection((host, port), timeout=5)
        sock.sendall(request)
        received = b""
        deadline = time.monotonic() + 3
        assert started.wait(2)
        while (
            b"class Policy" not in received or b"feature_robustness.png" not in received
        ) and time.monotonic() < deadline:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
        assert b"class Policy" in received
        assert b"feature_robustness.png" in received
        assert b'"text"' not in received
        release.set()
        while time.monotonic() < deadline + 3:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
        assert b'"text"' in received
    finally:
        release.set()
        bridge.shutdown()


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


def test_tunnel_url_uses_the_public_hostname_when_the_bridge_is_internal(monkeypatch):
    class Response:
        def read(self):
            return json.dumps({
                "tunnels": [
                    {
                        "public_url": "https://neuracore-api.internal",
                        "config": {"addr": "http://localhost:8000"},
                    },
                    {
                        "public_url": "https://neuracore-bridge.internal",
                        "config": {"addr": "http://localhost:8765"},
                    },
                    {
                        "public_url": "https://shared.example",
                        "config": {"addr": "http://localhost:8000"},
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

    assert _tunnel_url("http://127.0.0.1:4040", 8765) == "https://shared.example"


def _grok_stream_reply(text: str, extra_events: list[dict] | None = None) -> str:
    events = list(extra_events or [])
    events.append({"type": "text", "data": text})
    events.append({
        "type": "end",
        "stopReason": "EndTurn",
        "sessionId": "session-1",
    })
    return "".join(json.dumps(event) + "\n" for event in events)


class _FakeGrokProcess:
    def __init__(self, command, reply: str) -> None:
        self.args = command
        self.returncode = 0
        self.stdout = StringIO(reply)
        self.stderr = StringIO("")

    def wait(self, timeout=None) -> int:
        del timeout
        return self.returncode


def _fake_grok_popen(reply: str, on_start=None):
    def fake_popen(command, stdin, stdout, stderr, text, cwd=None, env=None):
        del stdin, stdout, stderr, text
        if on_start is not None:
            on_start(command, cwd, env)
        return _FakeGrokProcess(command, reply)

    return fake_popen


def test_grok_cli_client_returns_stdout(monkeypatch):
    def on_start(command, cwd, env):
        del cwd, env
        assert command[0] == "grok"
        assert command[command.index("-m") + 1] == "grok-4.7"
        assert command[command.index("--output-format") + 1] == "streaming-json"
        assert "--always-approve" in command
        assert "--effort" not in command
        assert "XAI_API_KEY" not in command

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients._grok_cli_version",
        lambda: "1.0.0",
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/grok"
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.subprocess.Popen",
        _fake_grok_popen(_grok_stream_reply("class Policy:\n    pass\n"), on_start),
    )

    bundle = GrokCliClient("grok-4.7").complete("write a policy")
    assert bundle.policy_source == "class Policy:\n    pass"


def test_grok_cli_client_passes_effort_and_the_job_key(monkeypatch):
    seen = {}

    def on_start(command, cwd, env):
        del cwd
        seen["effort"] = command[command.index("--effort") + 1]
        seen["key"] = env.get("XAI_API_KEY") if env else None

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients._grok_cli_version",
        lambda: "1.0.0",
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/grok"
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.subprocess.Popen",
        _fake_grok_popen(_grok_stream_reply("class Policy:\n"), on_start),
    )

    bundle = GrokCliClient("grok-4.7", effort="xhigh", api_key="xai-test").complete(
        "write a policy"
    )
    assert bundle.policy_source == "class Policy:"
    assert seen["effort"] == "xhigh"
    assert seen["key"] == "xai-test"


def test_grok_cli_client_resumes_the_candidate_session(monkeypatch):
    commands = []

    def on_start(command, cwd, env):
        del cwd, env
        commands.append(command)

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients._grok_cli_version",
        lambda: "1.0.0",
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/grok"
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.subprocess.Popen",
        _fake_grok_popen(_grok_stream_reply("class Policy:\n    pass\n"), on_start),
    )

    client = GrokCliClient("grok-4.7")
    client.begin_candidate()
    client.complete("write a policy")
    client.complete("revise the policy")
    session = commands[0][commands[0].index("-s") + 1]
    assert commands[1][commands[1].index("-s") + 1] == session
    client.end_candidate()


def test_grok_cli_client_reports_a_missing_binary(monkeypatch):
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: None
    )

    with pytest.raises(RuntimeError, match="not installed"):
        GrokCliClient("grok-4.7").complete("write a policy")


def test_grok_cli_client_calls_the_bridge_instead_of_the_local_binary(monkeypatch):
    def fake_urlopen(request, timeout):
        assert request.full_url == "https://tunnel.example/complete"
        assert request.get_header("Authorization") == "Bearer bridge-token"
        assert timeout == 660
        body = json.loads(request.data.decode())
        assert body["provider"] == "grok"
        assert body["model"] == "grok-4.7"
        assert body["prompt"] == "write a policy"
        assert body["api_key"] == "xai-test"
        return _response(b'{"text": "class Policy:\\n    pass\\n"}')

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.urllib.request.urlopen", fake_urlopen
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which",
        lambda name: (_ for _ in ()).throw(AssertionError("local CLI")),
    )

    bundle = GrokCliClient(
        "grok-4.7",
        "https://tunnel.example",
        "bridge-token",
        api_key="xai-test",
    ).complete("write a policy")
    assert bundle.policy_source == "class Policy:\n    pass"


def test_grok_cli_logs_thinking_and_the_session_end(monkeypatch, caplog):
    reply = _grok_stream_reply(
        "class Policy:\n    pass\n",
        [{"type": "thought", "data": "fit first"}],
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients._grok_cli_version",
        lambda: "1.0.0",
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/grok"
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.subprocess.Popen",
        _fake_grok_popen(reply),
    )

    with caplog.at_level("INFO"):
        GrokCliClient("grok-4.7").complete("write a policy")
    assert "Grok thinking (9 chars): fit first" in caplog.text
    assert "Grok session ended" in caplog.text


def test_bridge_runs_the_grok_cli(monkeypatch):
    seen = {}

    def fake_cli(
        model,
        prompt,
        workspace=None,
        effort=None,
        on_log=None,
        session_id=None,
        resume=False,
        api_key="",
    ):
        del workspace, effort, on_log, session_id, resume
        seen["model"] = model
        seen["prompt"] = prompt
        seen["api_key"] = api_key
        return "class Policy:\n    pass\n"

    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.run_grok_cli",
        fake_cli,
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.cli_bridge.run_claude_cli",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("claude")),
    )
    bridge = serve("127.0.0.1", 0, "bridge-token", "http://127.0.0.1:9")
    bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
    bridge_thread.start()
    base = f"http://127.0.0.1:{bridge.server_address[1]}"
    try:
        accepted = urllib.request.Request(
            f"{base}/complete",
            data=json.dumps({
                "provider": "grok",
                "model": "grok-4.7",
                "prompt": "write",
                "api_key": "xai-test",
            }).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer bridge-token",
            },
        )
        reply = json.loads(urllib.request.urlopen(accepted, timeout=5).read().decode())
        assert reply["text"] == "class Policy:\n    pass\n"
        assert seen == {
            "model": "grok-4.7",
            "prompt": "write",
            "api_key": "xai-test",
        }
    finally:
        bridge.shutdown()
