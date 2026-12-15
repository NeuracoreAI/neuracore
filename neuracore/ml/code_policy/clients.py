"""Coding-agent clients used to write a policy program."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from neuracore_types import CodePolicyProvider

from neuracore.ml.code_policy.figures import figures_from_payload, read_check_figures

CLI_BRIDGE_HEADER = "X-Code-Policy-Bridge"
NGROK_SKIP_HEADER = "ngrok-skip-browser-warning"
# Replaces Claude Code's agent prompt, which otherwise looks up auto-memory.
_CLI_SYSTEM_PROMPT = (
    "You write one Python program from the user message. "
    "Do not read files, memory, or earlier sessions. Do not call tools. "
    "Return one python code block that defines class Policy with reset(), "
    "predict(observation, horizon), and on_action_issued(action)."
)
_CLI_WORKSPACE_PROMPT = (
    "You are in a demonstration directory. Work only in this directory. "
    "Do not read memory, earlier sessions, or the network. "
    "Write policy.py, fit.py, parameters.json, fit_report.json, and README.md. "
    "policy.py defines class Policy with reset(), predict(observation, horizon), "
    "and on_action_issued(action). "
    "policy.py reads fitted constants from the global PARAMETERS and does not "
    "import os or call open. "
    "fit.py may import os and open the workspace under "
    'if __name__ == "__main__". '
    "You may also save PNG or JPEG files under checks/."
)
_BUNDLE_FILES = ("fit.py", "parameters.json", "fit_report.json", "README.md")


@dataclass
class PolicyBundle:
    """The files one agent session writes.

    Attributes:
        policy_source: The program that runs at prediction time.
        fit_source: The script that fits constants by importing the policy.
        parameters: Fitted constants as JSON text.
        fit_report: The seven checks as JSON text.
        readme: The English account of goals, features, and limits.
        figures: Base64 PNG or JPEG bytes keyed by a checks/ path. Empty when
            the checker saved no image.
    """

    policy_source: str
    fit_source: str = ""
    parameters: str = ""
    fit_report: str = ""
    readme: str = ""
    figures: dict[str, str] = field(default_factory=dict)

    def files(self) -> dict[str, str]:
        """Return the bundle files other than the policy itself."""
        return {
            "fit.py": self.fit_source,
            "parameters.json": self.parameters,
            "fit_report.json": self.fit_report,
            "README.md": self.readme,
        }


_CLI_TOOLS = "Read,Write,Edit,Bash,Glob,Grep"
CLI_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})


class ModelClient(Protocol):
    """Something that turns a prompt into a model reply."""

    def complete(self, prompt: str) -> str | PolicyBundle:
        """Return the model's reply.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The policy text, or the bundle when the agent wrote files.
        """
        ...


OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
QWEN_CHAT_URL = "https://qwen4-api-m4u4hq7x4a-uc.a.run.app/v1/chat/completions"
QWEN_TIMEOUT_SECONDS = 1800


class CodingAgentClient:
    """Calls Anthropic, OpenAI, or Qwen with the job's key and model id."""

    def __init__(
        self,
        provider: CodePolicyProvider,
        model: str,
        api_key: str,
        effort: str | None = None,
    ) -> None:
        """Remember which model and key this client calls.

        Args:
            provider: Anthropic, OpenAI, or Qwen.
            model: The provider's model id. Qwen's Cloud Run model id is
                ``qwen4``.
            api_key: The key for that provider. It stays on this client.
            effort: Claude reasoning effort. Empty keeps the model's default.
                OpenAI and Qwen ignore it.
        """
        self._provider = provider
        self._model = model
        self._api_key = api_key
        self._effort = _usable_effort(effort)

    def complete(self, prompt: str) -> PolicyBundle:
        """Ask the configured model to write a policy.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The reply, kept as the policy text. A key-based model has no
            directory to write the other bundle files.

        Raises:
            RuntimeError: The provider rejected the request.
        """
        if self._provider is CodePolicyProvider.ANTHROPIC:
            text = self._anthropic(prompt)
        elif self._provider is CodePolicyProvider.QWEN:
            text = self._chat(QWEN_CHAT_URL, prompt, timeout=QWEN_TIMEOUT_SECONDS)
        else:
            text = self._chat(OPENAI_CHAT_URL, prompt)
        return PolicyBundle(policy_source=text)

    def _anthropic(self, prompt: str) -> str:
        payload = {
            "model": self._model,
            "max_tokens": 8000,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._effort:
            payload["output_config"] = {"effort": self._effort}
        body = self._post(
            "https://api.anthropic.com/v1/messages",
            payload,
            {
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        parts = body.get("content", [])
        return "".join(part.get("text", "") for part in parts if isinstance(part, dict))

    def _chat(self, url: str, prompt: str, timeout: int = 300) -> str:
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
        }
        body = self._post(
            url,
            payload,
            {"Authorization": f"Bearer {self._api_key}"},
            timeout=timeout,
        )
        return body["choices"][0]["message"]["content"]

    def _post(
        self,
        url: str,
        payload: dict,
        headers: dict[str, str],
        timeout: int = 300,
    ) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={**headers, "content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode())
        except Exception as error:
            raise RuntimeError(f"The coding agent request failed: {error}") from error


def _bundle_from_maps(text: str, files: dict, figures: Any) -> PolicyBundle:
    """Build a bundle from a bridge event.

    Args:
        text: The policy text, when this event is the CLI's final reply.
        files: Bundle files keyed by name. Missing names are empty.
        figures: Base64 images keyed by a checks/ path.

    Returns:
        The files that event carried.
    """

    def _file(name: str) -> str:
        value = files.get(name, "")
        return value if isinstance(value, str) else ""

    policy = text.strip() or _file("policy.py")
    return PolicyBundle(
        policy_source=policy,
        fit_source=_file("fit.py"),
        parameters=_file("parameters.json"),
        fit_report=_file("fit_report.json"),
        readme=_file("README.md"),
        figures=figures_from_payload(figures),
    )


def _json_object(line: bytes) -> dict | None:
    """Parse one JSON object, or None for a blank keepalive."""
    text = line.decode(errors="replace").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _read_bridge_events(
    response: Any, on_output: Callable[[PolicyBundle], None] | None
) -> dict:
    """Read the bridge body, saving each file snapshot as it arrives.

    Args:
        response: The HTTP response. ``read`` may return the body in pieces.
        on_output: Called with each snapshot that is not the final reply.

    Returns:
        The last object, which carries ``text`` or ``error``.

    Raises:
        RuntimeError: The body ended without a reply.
    """
    pending = b""
    final: dict | None = None

    def take(event: dict) -> None:
        nonlocal final
        if "text" in event or "error" in event:
            final = event
            return
        if on_output is None:
            return
        files = event.get("files", {})
        if not isinstance(files, dict):
            files = {}
        on_output(_bundle_from_maps("", files, event.get("figures", {})))

    while True:
        piece = response.read(65536)
        if not piece:
            break
        pending += piece
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            event = _json_object(line)
            if event is not None:
                take(event)
    event = _json_object(pending)
    if event is not None:
        take(event)
    if final is None:
        raise RuntimeError("The Claude bridge returned an empty reply.")
    return final


def _read_bundle(workspace: str) -> PolicyBundle:
    files = {}
    for name in ("policy.py", *_BUNDLE_FILES):
        path = os.path.join(workspace, name)
        try:
            with open(path, encoding="utf-8") as handle:
                files[name] = handle.read()
        except OSError as error:
            raise RuntimeError(f"The claude CLI did not write {name}.") from error
        if not files[name].strip():
            raise RuntimeError(f"The claude CLI did not write {name}.")
    report = files["fit_report.json"]
    return PolicyBundle(
        policy_source=files["policy.py"],
        fit_source=files["fit.py"],
        parameters=files["parameters.json"],
        fit_report=report,
        readme=files["README.md"],
        figures=read_check_figures(workspace, report),
    )


def _usable_effort(effort: str | None) -> str:
    """Return a Claude effort level, or an empty string for the model default.

    Args:
        effort: A level such as ``high``, or empty.

    Returns:
        The level, or ``""`` when the caller left it unset.

    Raises:
        RuntimeError: The level is not one Claude Code accepts.
    """
    if not effort:
        return ""
    if effort not in CLI_EFFORTS:
        raise RuntimeError("The effort level is not usable.")
    return effort


def run_claude_cli(
    model: str,
    prompt: str,
    workspace: str | None = None,
    effort: str | None = None,
) -> str | PolicyBundle:
    """Send one prompt to ``claude -p`` and return the program it wrote.

    Without a workspace, tools are disabled and the reply is the stdout. With a
    workspace, the CLI may read and run code in that directory, and the reply
    is the ``policy.py`` it writes. Print mode would otherwise wait for a write
    approval that nobody can give, so that session accepts edits. The CLI uses
    the login on this machine. It does not take an API key.

    Args:
        model: A Claude model id or alias, such as ``sonnet``.
        prompt: The instruction and the demonstration summary.
        workspace: Directory of demonstrations. Empty answers from the prompt.
        effort: Claude reasoning effort. Empty keeps the model's default.

    Returns:
        The program text, or the bundle when a workspace was given. The call
        waits until the CLI exits.

    Raises:
        RuntimeError: The CLI is missing, it exits with an error, or it does
            not write ``policy.py``.
    """
    if shutil.which("claude") is None:
        raise RuntimeError(
            "The claude CLI is not installed on the machine running this job."
        )
    command = [
        "claude",
        "-p",
        "--output-format",
        "text",
        "--no-session-persistence",
    ]
    if workspace:
        command.extend([
            "--permission-mode",
            "acceptEdits",
            "--allowedTools",
            _CLI_TOOLS,
        ])
    command.extend([
        "--system-prompt",
        _CLI_WORKSPACE_PROMPT if workspace else _CLI_SYSTEM_PROMPT,
        "--tools",
        _CLI_TOOLS if workspace else "",
        "--model",
        model,
    ])
    chosen_effort = _usable_effort(effort)
    if chosen_effort:
        command.extend(["--effort", chosen_effort])
    completed = subprocess.run(
        command,
        input=prompt,
        text=True,
        capture_output=True,
        check=False,
        cwd=workspace,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"The claude CLI failed: {detail}")
    if not workspace:
        return completed.stdout.strip()
    try:
        return _read_bundle(workspace)
    except RuntimeError as error:
        detail = (completed.stdout or completed.stderr).strip()
        if not detail:
            raise
        raise RuntimeError(f"{error} {detail[:400]}") from error


class ClaudeCliClient:
    """Asks the Claude Code CLI, signed in with a Claude.ai plan, to write a policy.

    The CLI uses the login on the machine that runs it. A bridge URL sends the
    prompt to that machine instead, which is how a cluster pod reaches a login
    that stays on this computer. The bridge does not use an API key.
    """

    def __init__(
        self,
        model: str,
        bridge_url: str = "",
        bridge_token: str = "",
        effort: str | None = None,
    ) -> None:
        """Remember which Claude model to use, and where the CLI is.

        Args:
            model: A Claude model id or alias, such as ``sonnet``.
            bridge_url: The bridge that runs the CLI. Empty runs it here.
            bridge_token: The bearer token that bridge expects.
            effort: Claude reasoning effort. Empty keeps the model's default.
        """
        self._model = model
        self._bridge_url = bridge_url.rstrip("/")
        self._bridge_token = bridge_token
        self._effort = _usable_effort(effort)
        self._workspace_id = ""
        self._on_output: Callable[[PolicyBundle], None] | None = None

    def watch(self, on_output: Callable[[PolicyBundle], None]) -> None:
        """Save each file snapshot the bridge sends before the CLI exits.

        Args:
            on_output: Called with the files that changed since the last snapshot.
        """
        self._on_output = on_output

    def bind_workspace(self, workspace_id: str) -> None:
        """Remember the demonstration archive the bridge already stored.

        Args:
            workspace_id: The id returned by the bridge's workspace upload.
        """
        self._workspace_id = workspace_id

    def complete(self, prompt: str) -> PolicyBundle:
        """Send one prompt to the CLI and return the bundle it wrote.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The policy and, when a workspace was uploaded, the other files.

        Raises:
            RuntimeError: The CLI or the bridge rejected the request.
        """
        if self._bridge_url:
            return self._complete_remote(prompt)
        result = run_claude_cli(self._model, prompt, effort=self._effort or None)
        if isinstance(result, PolicyBundle):
            return result
        return PolicyBundle(policy_source=result)

    def _complete_remote(self, prompt: str) -> PolicyBundle:
        if not self._bridge_token:
            raise RuntimeError("The Claude bridge token is missing.")
        payload = {"model": self._model, "prompt": prompt}
        if self._effort:
            payload["effort"] = self._effort
        if self._workspace_id:
            payload["workspace_id"] = self._workspace_id
        request = urllib.request.Request(
            f"{self._bridge_url}/complete",
            data=json.dumps(payload).encode(),
            method="POST",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {self._bridge_token}",
                NGROK_SKIP_HEADER: "1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=660) as response:
                body = _read_bridge_events(response, self._on_output)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise RuntimeError(
                f"The Claude bridge rejected the request: {detail}"
            ) from error
        except RuntimeError:
            raise
        except Exception as error:
            raise RuntimeError(f"The Claude bridge request failed: {error}") from error
        failure = body.get("error")
        if isinstance(failure, str) and failure:
            raise RuntimeError(f"The Claude bridge rejected the request: {failure}")
        text = body.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("The Claude bridge returned an empty reply.")
        files = body.get("files", {})
        if not isinstance(files, dict):
            files = {}
        return _bundle_from_maps(text, files, body.get("figures", {}))
