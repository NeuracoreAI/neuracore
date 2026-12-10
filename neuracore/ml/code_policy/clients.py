"""Coding-agent clients used to write a policy program."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from typing import Protocol

from neuracore_types import CodePolicyProvider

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
    "Write policy.py. It defines class Policy with reset(), "
    "predict(observation, horizon), and on_action_issued(action)."
)
_CLI_TOOLS = "Read,Write,Edit,Bash,Glob,Grep"


class ModelClient(Protocol):
    """Something that turns a prompt into a model reply."""

    def complete(self, prompt: str) -> str:
        """Return the model's reply.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The reply text.
        """
        ...


class CodingAgentClient:
    """Calls Anthropic or OpenAI with the job's key and model id."""

    def __init__(self, provider: CodePolicyProvider, model: str, api_key: str) -> None:
        """Remember which model and key this client calls.

        Args:
            provider: Anthropic or OpenAI.
            model: The provider's model id.
            api_key: The key for that provider. It stays on this client.
        """
        self._provider = provider
        self._model = model
        self._api_key = api_key

    def complete(self, prompt: str) -> str:
        """Ask the configured model to write a policy.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The reply text.

        Raises:
            RuntimeError: The provider rejected the request.
        """
        if self._provider is CodePolicyProvider.ANTHROPIC:
            return self._anthropic(prompt)
        return self._openai(prompt)

    def _anthropic(self, prompt: str) -> str:
        payload = {
            "model": self._model,
            "max_tokens": 8000,
            "messages": [{"role": "user", "content": prompt}],
        }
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

    def _openai(self, prompt: str) -> str:
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
        }
        body = self._post(
            "https://api.openai.com/v1/chat/completions",
            payload,
            {"Authorization": f"Bearer {self._api_key}"},
        )
        return body["choices"][0]["message"]["content"]

    def _post(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={**headers, "content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read().decode())
        except Exception as error:
            raise RuntimeError(f"The coding agent request failed: {error}") from error


def run_claude_cli(model: str, prompt: str, workspace: str | None = None) -> str:
    """Send one prompt to ``claude -p`` and return the program it wrote.

    Without a workspace, tools are disabled and the reply is the stdout. With a
    workspace, the CLI may read and run code in that directory, and the reply
    is the ``policy.py`` it writes. The CLI uses the login on this machine. It
    does not take an API key.

    Args:
        model: A Claude model id or alias, such as ``sonnet``.
        prompt: The instruction and the demonstration summary.
        workspace: Directory of demonstrations. Empty answers from the prompt.

    Returns:
        The program text.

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
        "--system-prompt",
        _CLI_WORKSPACE_PROMPT if workspace else _CLI_SYSTEM_PROMPT,
        "--tools",
        _CLI_TOOLS if workspace else "",
        "--model",
        model,
    ]
    try:
        completed = subprocess.run(
            command,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=600,
            check=False,
            cwd=workspace,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("The claude CLI timed out.") from error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"The claude CLI failed: {detail}")
    if not workspace:
        return completed.stdout.strip()
    policy = os.path.join(workspace, "policy.py")
    try:
        with open(policy, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as error:
        raise RuntimeError("The claude CLI did not write policy.py.") from error
    if not text.strip():
        raise RuntimeError("The claude CLI did not write policy.py.")
    return text


class ClaudeCliClient:
    """Asks the Claude Code CLI, signed in with a Claude.ai plan, to write a policy.

    The CLI uses the login on the machine that runs it. A bridge URL sends the
    prompt to that machine instead, which is how a cluster pod reaches a login
    that stays on this computer. The bridge does not use an API key.
    """

    def __init__(
        self, model: str, bridge_url: str = "", bridge_token: str = ""
    ) -> None:
        """Remember which Claude model to use, and where the CLI is.

        Args:
            model: A Claude model id or alias, such as ``sonnet``.
            bridge_url: The bridge that runs the CLI. Empty runs it here.
            bridge_token: The bearer token that bridge expects.
        """
        self._model = model
        self._bridge_url = bridge_url.rstrip("/")
        self._bridge_token = bridge_token
        self._workspace_id = ""

    def bind_workspace(self, workspace_id: str) -> None:
        """Remember the demonstration archive the bridge already stored.

        Args:
            workspace_id: The id returned by the bridge's workspace upload.
        """
        self._workspace_id = workspace_id

    def complete(self, prompt: str) -> str:
        """Send one prompt to the CLI and return the text reply.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The reply text.

        Raises:
            RuntimeError: The CLI or the bridge rejected the request.
        """
        if self._bridge_url:
            return self._complete_remote(prompt)
        return run_claude_cli(self._model, prompt)

    def _complete_remote(self, prompt: str) -> str:
        if not self._bridge_token:
            raise RuntimeError("The Claude bridge token is missing.")
        payload = {"model": self._model, "prompt": prompt}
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
                body = json.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise RuntimeError(
                f"The Claude bridge rejected the request: {detail}"
            ) from error
        except Exception as error:
            raise RuntimeError(f"The Claude bridge request failed: {error}") from error
        if isinstance(body, dict):
            failure = body.get("error")
            if isinstance(failure, str) and failure:
                raise RuntimeError(f"The Claude bridge rejected the request: {failure}")
        text = body.get("text", "") if isinstance(body, dict) else ""
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("The Claude bridge returned an empty reply.")
        return text.strip()
