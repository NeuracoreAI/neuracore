"""Coding-agent clients used to write a policy program."""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.error
import urllib.request
from typing import Protocol

from neuracore_types import CodePolicyProvider

CLI_BRIDGE_HEADER = "X-Code-Policy-Bridge"
NGROK_SKIP_HEADER = "ngrok-skip-browser-warning"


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


def run_claude_cli(model: str, prompt: str) -> str:
    """Send one prompt to ``claude -p`` and return the text reply.

    Tools are disabled, so the CLI answers in text and does not edit files.
    The CLI uses the login on this machine. It does not take an API key.

    Args:
        model: A Claude model id or alias, such as ``sonnet``.
        prompt: The instruction and the demonstration summary.

    Returns:
        The reply text.

    Raises:
        RuntimeError: The CLI is missing, or it exits with an error.
    """
    if shutil.which("claude") is None:
        raise RuntimeError(
            "The claude CLI is not installed on the machine running this job."
        )
    try:
        completed = subprocess.run(
            [
                "claude",
                "-p",
                "--output-format",
                "text",
                "--no-session-persistence",
                "--tools",
                "",
                "--model",
                model,
            ],
            input=prompt,
            text=True,
            capture_output=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("The claude CLI timed out.") from error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"The claude CLI failed: {detail}")
    return completed.stdout.strip()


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
        request = urllib.request.Request(
            f"{self._bridge_url}/complete",
            data=json.dumps({"model": self._model, "prompt": prompt}).encode(),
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
        text = body.get("text", "") if isinstance(body, dict) else ""
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("The Claude bridge returned an empty reply.")
        return text.strip()
