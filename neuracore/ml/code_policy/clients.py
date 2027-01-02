"""Coding-agent clients used to write a policy program."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from neuracore_types import CodePolicyProvider

from neuracore.ml.code_policy.figures import figures_from_payload, read_check_figures

logger = logging.getLogger(__name__)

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
    "policy.py may call id and the other builtins the worker allows. "
    "fit.py may import os and open the workspace under "
    'if __name__ == "__main__". '
    "fit.py must read every step and every camera frame. "
    "Stay in this session. Fit on the fit recordings, score the held-out "
    "recordings, and revise until validation stops changing the code. "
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
        fit_report: The agent checks as JSON text.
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
_GROK_TOOLS = "read_file,search_replace,list_dir,grep,run_terminal_cmd"
_GROK_DISALLOWED_TOOLS = "web_search,web_fetch,Agent"
_GROK_PROMPT_FILE = "code_policy_prompt.txt"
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
_QWEN_TOOL_TURNS = 24
_QWEN_READ_CHARS = 60_000
_QWEN_TOOL_RESULT_CHARS = 12_000
_QWEN_LIST_LIMIT = 200
_QWEN_RUN_TIMEOUT_SECONDS = 600
_QWEN_LOG_CHARS = 800
_CLAUDE_LOG_CHARS = 800
_CLAUDE_TOOL_RESULT_CHARS = 400
_CLAUDE_COMMAND_CHARS = 200
_QWEN_HIDDEN_ENV = frozenset({
    "NEURACORE_API_KEY",
    "CODE_POLICY_API_KEY",
    "CODE_POLICY_CLI_TOKEN",
})
_QWEN_WORKSPACE_PROMPT = (
    "You are in a demonstration directory. Work only in this directory. "
    "Use list_dir, read_file, write_file, and run_python. Do not use the network. "
    "Write policy.py, fit.py, parameters.json, fit_report.json, and README.md. "
    "policy.py defines class Policy with reset(), predict(observation, horizon), "
    "and on_action_issued(action). "
    "policy.py reads fitted constants from the global PARAMETERS and does not "
    "import os or call open. "
    "policy.py may call id and the other builtins the worker allows. "
    "fit.py may import os and open the workspace under "
    'if __name__ == "__main__". '
    "fit.py must read every step and every camera frame. "
    "Stay in this session. Fit on the fit recordings, score the held-out "
    "recordings, and revise until validation stops changing the code. "
    "Run fit.py with run_python before you finish. "
    "You may also save PNG or JPEG files under checks/. "
    "recordings/ is read-only."
)
_QWEN_TOOLS = (
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List one directory inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory. . is the workspace root.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File relative to the workspace.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a text file. recordings/ is read-only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File relative to the workspace.",
                    },
                    "content": {"type": "string", "description": "The full file text."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run a Python file in the workspace, such as fit.py.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Python file relative to the workspace.",
                    }
                },
                "required": ["path"],
            },
        },
    },
)


def _clip(text: str, limit: int) -> str:
    """Keep the start of a tool result so the next request stays small."""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... truncated"


def _preview(value: Any, limit: int = _QWEN_LOG_CHARS) -> str:
    """One-line clip of a model field for logs and job errors."""
    if value is None:
        text = ""
    elif isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str)
        except TypeError:
            text = str(value)
    text = " ".join(text.split())
    return _clip(text, limit)


def _bundle_status(workspace: str) -> str:
    """Which required bundle files exist, with sizes."""
    parts = []
    for name in ("policy.py", *_BUNDLE_FILES):
        path = os.path.join(workspace, name)
        if os.path.isfile(path):
            parts.append(f"{name}={os.path.getsize(path)}B")
        else:
            parts.append(f"{name}=missing")
    return ", ".join(parts)


def _bundle_summary(bundle: PolicyBundle) -> str:
    """Which bundle files and figures are present, without their contents."""
    names = []
    if bundle.policy_source.strip():
        names.append("policy.py")
    for name, text in bundle.files().items():
        if text.strip():
            names.append(name)
    if bundle.figures:
        names.append(f"{len(bundle.figures)} figures")
    return ", ".join(names) or "no files"


def _emit_claude_log(message: str, on_log: Callable[[str], None] | None) -> None:
    """Write one Claude session line to the worker log and any bridge callback."""
    text = " ".join(message.split())
    if not text:
        return
    logger.info("%s", text)
    if on_log is not None:
        on_log(text)


def _claude_cli_version() -> str:
    """Return the installed Claude CLI version string, or unknown."""
    try:
        completed = subprocess.run(
            ["claude", "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    text = (completed.stdout or completed.stderr or "").strip()
    return text.splitlines()[0] if text else "unknown"


def _claude_tool_summary(name: str, payload: Any) -> str:
    """Tool name plus a path or command, without written file text."""
    if not isinstance(payload, dict):
        return name or "unnamed"
    tool = name or "unnamed"
    if tool in {"Read", "Write", "Edit"}:
        path = payload.get("file_path") or payload.get("path") or ""
        return f"{tool} {path}".strip()
    if tool == "Bash":
        command = payload.get("command")
        preview = _preview(command, _CLAUDE_COMMAND_CHARS) if command else ""
        return f"Bash {preview}".strip()
    if tool in {"Glob", "Grep"}:
        pattern = payload.get("pattern") or payload.get("glob_pattern") or ""
        path = payload.get("path") or ""
        summary = f"{tool} {_preview(pattern, 120)}".strip()
        if path:
            summary = f"{summary} in {path}"
        return summary
    return f"{tool} {_preview(payload, _CLAUDE_COMMAND_CHARS)}".strip()


def _claude_content_text(content: Any) -> str:
    """Flatten a tool result or message content field to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    if content is None:
        return ""
    return _preview(content, _CLAUDE_LOG_CHARS)


def _claude_thinking_text(block: dict) -> str:
    """Readable thinking text from one assistant block, if any."""
    for key in ("thinking", "text"):
        value = block.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _claude_event_logs(event: dict, tool_names: dict[str, str]) -> list[str]:
    """Turn one Claude stream-json event into short job-log lines.

    Thinking traces are kept as a clipped preview plus the original length.
    Tool writes keep the path and drop the file body.
    """
    kind = event.get("type")
    logs: list[str] = []
    if kind == "system":
        subtype = event.get("subtype")
        if subtype == "init":
            tools = event.get("tools")
            if isinstance(tools, list):
                tool_text = ",".join(str(item) for item in tools if item)
            else:
                tool_text = _preview(tools, 120) if tools else "none"
            resolved = event.get("model") or "unknown"
            cli_version = event.get("claude_code_version") or "unknown"
            logs.append(
                "Claude session started "
                f"model={resolved} "
                f"tools={tool_text or 'none'} "
                f"permission={event.get('permissionMode') or 'unknown'} "
                f"version={cli_version}"
            )
            logs.append(
                "Claude version in use: " f"resolved_model={resolved} cli={cli_version}"
            )
        elif subtype == "api_retry":
            logs.append(
                "Claude API retry "
                f"{event.get('attempt') or '?'}/{event.get('max_retries') or '?'} "
                f"after {event.get('retry_delay_ms') or '?'} ms: "
                f"{event.get('error') or event.get('error_status') or 'unknown'}"
            )
        elif subtype == "permission_denied":
            logs.append(
                "Claude permission denied "
                f"{event.get('tool_name') or event.get('tool') or 'tool'}"
            )
        return logs
    if kind == "rate_limit_event":
        status = event.get("status") or event.get("rate_limit_status") or "unknown"
        if status != "allowed":
            logs.append(f"Claude rate limit status={status}")
        return logs
    message = event.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if kind == "assistant":
        blocks = content if isinstance(content, list) else []
        if isinstance(content, str) and content.strip():
            logs.append(f"Claude: {_preview(content, _CLAUDE_LOG_CHARS)}")
        for block in blocks:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "thinking":
                text = _claude_thinking_text(block)
                if text:
                    logs.append(
                        f"Claude thinking ({len(text)} chars): "
                        f"{_preview(text, _CLAUDE_LOG_CHARS)}"
                    )
                else:
                    logs.append("Claude thinking produced no readable text.")
            elif block_type == "redacted_thinking":
                data = block.get("data")
                size = len(data) if isinstance(data, str) else 0
                logs.append(f"Claude thinking was redacted ({size} chars).")
            elif block_type == "text":
                text_block = block.get("text")
                if isinstance(text_block, str) and text_block.strip():
                    logs.append(f"Claude: {_preview(text_block, _CLAUDE_LOG_CHARS)}")
            elif block_type == "tool_use":
                raw_name = block.get("name")
                name = raw_name if isinstance(raw_name, str) else ""
                tool_id = block.get("id")
                if isinstance(tool_id, str) and tool_id:
                    tool_names[tool_id] = name or "unnamed"
                logs.append(
                    f"Claude tool {_claude_tool_summary(name, block.get('input'))}"
                )
        return logs
    if kind == "user":
        blocks = content if isinstance(content, list) else []
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            tool_id = block.get("tool_use_id")
            name = tool_names.get(tool_id, "") if isinstance(tool_id, str) else ""
            result = _claude_content_text(block.get("content"))
            prefix = f"Claude tool {name} result" if name else "Claude tool result"
            logs.append(
                f"{prefix}: {_preview(result, _CLAUDE_TOOL_RESULT_CHARS) or '(empty)'}"
            )
        return logs
    if kind == "result":
        usage_value = event.get("usage")
        usage = usage_value if isinstance(usage_value, dict) else {}
        duration_ms = event.get("duration_ms")
        api_ms = event.get("duration_api_ms")
        duration = (
            f"{duration_ms / 1000:.1f}s"
            if isinstance(duration_ms, (int, float))
            else "?"
        )
        api = f"{api_ms / 1000:.1f}s" if isinstance(api_ms, (int, float)) else "?"
        cost = event.get("total_cost_usd")
        cost_text = f"${cost:.4f}" if isinstance(cost, (int, float)) else "?"
        logs.append(
            "Claude session ended "
            f"{event.get('subtype') or 'unknown'} "
            f"turns={event.get('num_turns') or '?'} "
            f"duration={duration} api={api} cost={cost_text} "
            f"tokens_in={usage.get('input_tokens') or '?'} "
            f"tokens_out={usage.get('output_tokens') or '?'}"
        )
        reply = event.get("result")
        if isinstance(reply, str) and reply.strip():
            logs.append(f"Claude final reply: {_preview(reply, _CLAUDE_LOG_CHARS)}")
        errors = event.get("errors")
        if isinstance(errors, list) and errors:
            logs.append(f"Claude session errors: {_preview(errors, _CLAUDE_LOG_CHARS)}")
        denials = event.get("permission_denials")
        if isinstance(denials, list) and denials:
            logs.append(
                f"Claude permission denials: {_preview(denials, _CLAUDE_LOG_CHARS)}"
            )
    return logs


def _tool_call_summary(call: dict) -> str:
    """Tool name and path, without the written file text."""
    function = call.get("function")
    if not isinstance(function, dict):
        return "unnamed"
    name = function.get("name")
    if not isinstance(name, str) or not name:
        return "unnamed"
    try:
        args = _tool_arguments(call)
    except (json.JSONDecodeError, ValueError, TypeError):
        return name
    path = args.get("path")
    if not isinstance(path, str) or not path:
        return name
    if name == "write_file":
        content = args.get("content")
        size = len(content) if isinstance(content, str) else 0
        return f"{name}({path}, {size} chars)"
    return f"{name}({path})"


def _workspace_path(root: str, relative: str) -> str:
    """Resolve a workspace-relative path, rejecting anything outside it.

    Args:
        root: The demonstration directory.
        relative: A path the model asked for.

    Returns:
        The absolute path inside the workspace.

    Raises:
        ValueError: The path is missing or leaves the workspace.
    """
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("The path is missing.")
    root_real = os.path.realpath(root)
    candidate = os.path.realpath(os.path.join(root_real, relative))
    try:
        inside = os.path.commonpath([root_real, candidate]) == root_real
    except ValueError:
        inside = False
    if not inside:
        raise ValueError("The path leaves the workspace.")
    return candidate


def _reject_recordings(root: str, path: str) -> None:
    """Refuse a write or a run under the demonstration recordings.

    Args:
        root: The demonstration directory.
        path: An absolute path already inside the workspace.

    Raises:
        ValueError: The path is the recordings directory or a file inside it.
    """
    relative = os.path.relpath(path, os.path.realpath(root))
    head = relative.split(os.sep, 1)[0]
    if head == "recordings":
        raise ValueError("recordings are read-only.")


def _tool_arguments(call: dict) -> dict[str, Any]:
    """The arguments of one tool call, or an empty object when they are absent.

    Args:
        call: One entry from the model's ``tool_calls`` list.

    Returns:
        The decoded arguments.

    Raises:
        TypeError: The arguments are not a JSON object.
    """
    function = call.get("function")
    if not isinstance(function, dict):
        return {}
    raw = function.get("arguments", {})
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise TypeError("Tool arguments must be a JSON object.")
    return parsed


def _run_workspace_tool(root: str, name: str, args: dict[str, Any]) -> str:
    """Run one Qwen tool inside the demonstration directory.

    Args:
        root: The demonstration directory.
        name: The tool the model called.
        args: The tool arguments.

    Returns:
        Text the model should see, including a refusal when the call is not
        allowed.
    """
    try:
        if name == "list_dir":
            return _list_dir(root, args.get("path", "."))
        if name == "read_file":
            return _read_text(root, args.get("path", ""))
        if name == "write_file":
            return _write_text(root, args.get("path", ""), args.get("content"))
        if name == "run_python":
            return _run_python(root, args.get("path", ""))
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired) as error:
        return str(error)
    return f"{name} is not a workspace tool."


def _list_dir(root: str, relative: Any) -> str:
    """List one directory, capped so a camera folder does not flood the reply."""
    path = _workspace_path(root, relative if isinstance(relative, str) else "")
    if not os.path.isdir(path):
        raise ValueError("That path is not a directory.")
    names = sorted(os.listdir(path))
    shown = names[:_QWEN_LIST_LIMIT]
    lines = "\n".join(shown)
    if len(names) > _QWEN_LIST_LIMIT:
        lines += f"\n... {len(names) - _QWEN_LIST_LIMIT} more"
    return lines or "(empty)"


def _read_text(root: str, relative: Any) -> str:
    """Read one text file, keeping the start when it is long."""
    path = _workspace_path(root, relative if isinstance(relative, str) else "")
    if not os.path.isfile(path):
        raise ValueError("That path is not a file.")
    with open(path, encoding="utf-8") as handle:
        return _clip(handle.read(), _QWEN_READ_CHARS)


def _write_text(root: str, relative: Any, content: Any) -> str:
    """Write one text file, leaving the recordings untouched."""
    if not isinstance(content, str):
        raise TypeError("content must be text.")
    path = _workspace_path(root, relative if isinstance(relative, str) else "")
    _reject_recordings(root, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)
    return f"Wrote {os.path.relpath(path, os.path.realpath(root))}."


def _run_python(root: str, relative: Any) -> str:
    """Run one Python file in the workspace without the job's API keys."""
    path = _workspace_path(root, relative if isinstance(relative, str) else "")
    _reject_recordings(root, path)
    if not path.endswith(".py") or not os.path.isfile(path):
        raise ValueError("run_python needs a Python file in the workspace.")
    env = {
        key: value for key, value in os.environ.items() if key not in _QWEN_HIDDEN_ENV
    }
    completed = subprocess.run(
        [sys.executable, path],
        cwd=os.path.realpath(root),
        capture_output=True,
        text=True,
        timeout=_QWEN_RUN_TIMEOUT_SECONDS,
        env=env,
        check=False,
    )
    output = (completed.stdout or "") + (completed.stderr or "")
    status = (
        "exited 0" if completed.returncode == 0 else f"exited {completed.returncode}"
    )
    return _clip(f"{status}\n{output}".strip(), _QWEN_TOOL_RESULT_CHARS)


def _partial_bundle(workspace: str) -> PolicyBundle | None:
    """The bundle files written so far, or None when none exist yet.

    Args:
        workspace: The demonstration directory.

    Returns:
        A bundle of the non-empty files, including any check images the report
        names.
    """
    files: dict[str, str] = {}
    for name in ("policy.py", *_BUNDLE_FILES):
        path = os.path.join(workspace, name)
        try:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        except (OSError, UnicodeError):
            continue
        if text.strip():
            files[name] = text
    if not files:
        return None
    report = files.get("fit_report.json", "")
    return PolicyBundle(
        policy_source=files.get("policy.py", ""),
        fit_source=files.get("fit.py", ""),
        parameters=files.get("parameters.json", ""),
        fit_report=report,
        readme=files.get("README.md", ""),
        figures=read_check_figures(workspace, report) if report else {},
    )


class CodingAgentClient:
    """Calls Anthropic, OpenAI, or Qwen with the job's key and model id.

    Qwen, given the demonstration directory, reads and writes that directory
    through tools. Anthropic and OpenAI still answer in one chat reply.
    """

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
        self._workspace = ""
        self._on_output: Callable[[PolicyBundle], None] | None = None
        self._published: tuple | None = None
        self._candidate_open = False

    def bind_workspace(self, directory: str) -> None:
        """Remember the demonstration directory Qwen may read and write.

        Args:
            directory: The workspace the worker already wrote on this machine.
        """
        self._workspace = directory

    def watch(self, on_output: Callable[[PolicyBundle], None]) -> None:
        """Save bundle files as Qwen writes them, before the session ends.

        Args:
            on_output: Called when a bundle file changes.
        """
        self._on_output = on_output

    def begin_candidate(self) -> None:
        """Start one candidate. A later candidate does not reuse these files."""
        self._candidate_open = True
        if not self._workspace:
            return
        for name in (
            "policy.py",
            "fit.py",
            "parameters.json",
            "fit_report.json",
            "README.md",
        ):
            path = os.path.join(self._workspace, name)
            try:
                os.remove(path)
            except OSError:
                pass
        checks = os.path.join(self._workspace, "checks")
        if os.path.isdir(checks):
            shutil.rmtree(checks, ignore_errors=True)

    def end_candidate(self) -> None:
        """Finish the candidate session."""
        self._candidate_open = False

    def complete(self, prompt: str) -> PolicyBundle:
        """Ask the configured model to write a policy.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The files Qwen wrote, or the chat reply kept as the policy text
            when this model has no workspace.

        Raises:
            RuntimeError: The provider rejected the request, or Qwen finished
                without the bundle files.
        """
        if self._provider is CodePolicyProvider.QWEN and self._workspace:
            return self._complete_in_workspace(prompt)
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
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise RuntimeError(
                f"The coding agent request failed: {error}. {detail}"
            ) from error
        except Exception as error:
            raise RuntimeError(f"The coding agent request failed: {error}") from error

    def _complete_in_workspace(self, prompt: str) -> PolicyBundle:
        """Let Qwen read and write the demonstration directory, then load it.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The five bundle files on disk.

        Raises:
            RuntimeError: A request failed, or a bundle file is still missing.
        """
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _QWEN_WORKSPACE_PROMPT},
            {"role": "user", "content": prompt},
        ]
        turns_ran = 0
        tools_ran = 0
        last_finish = ""
        last_content: Any = ""
        last_message_keys: list[str] = []
        logger.info(
            "Qwen workspace session starting model=%s prompt_chars=%s files=%s",
            self._model,
            len(prompt),
            _bundle_status(self._workspace),
        )
        for turn in range(1, _QWEN_TOOL_TURNS + 1):
            body = self._post(
                QWEN_CHAT_URL,
                {
                    "model": self._model,
                    "messages": messages,
                    "tools": list(_QWEN_TOOLS),
                },
                {"Authorization": f"Bearer {self._api_key}"},
                timeout=QWEN_TIMEOUT_SECONDS,
            )
            turns_ran = turn
            choice = (body.get("choices") or [{}])[0]
            if not isinstance(choice, dict):
                logger.warning("Qwen turn %s returned a non-object choice.", turn)
                break
            finish = choice.get("finish_reason")
            last_finish = finish if isinstance(finish, str) else ""
            message = choice.get("message")
            if not isinstance(message, dict):
                logger.warning(
                    "Qwen turn %s finish=%s returned a non-object message.",
                    turn,
                    last_finish or "none",
                )
                break
            last_message_keys = sorted(str(key) for key in message)
            last_content = message.get("content")
            calls = message.get("tool_calls")
            summaries = (
                [_tool_call_summary(call) for call in calls if isinstance(call, dict)]
                if isinstance(calls, list)
                else []
            )
            logger.info(
                "Qwen turn %s/%s finish=%s tools=%s content=%s keys=%s usage=%s",
                turn,
                _QWEN_TOOL_TURNS,
                last_finish or "none",
                summaries or "none",
                _preview(last_content) or "(empty)",
                last_message_keys,
                _preview(body.get("usage"), 200) or "none",
            )
            messages.append(_assistant_turn(message))
            if not isinstance(calls, list) or not calls:
                logger.warning(
                    "Qwen turn %s stopped without tool calls. files=%s",
                    turn,
                    _bundle_status(self._workspace),
                )
                break
            for index, call in enumerate(calls):
                if not isinstance(call, dict):
                    continue
                result = _tool_result(self._workspace, call)
                tools_ran += 1
                logger.info(
                    "Qwen tool %s -> %s",
                    _tool_call_summary(call),
                    _preview(result, 400),
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id") or f"call_{index}",
                    "content": result,
                })
            self._publish()
        else:
            logger.warning(
                "Qwen reached the %s-turn limit. files=%s",
                _QWEN_TOOL_TURNS,
                _bundle_status(self._workspace),
            )
        self._publish()
        try:
            return _read_bundle(self._workspace, "Qwen agent")
        except RuntimeError as error:
            detail = (
                f"After {turns_ran} turns and {tools_ran} tool calls, "
                f"finish={last_finish or 'none'}, "
                f"message_keys={last_message_keys or ['none']}, "
                f"files: {_bundle_status(self._workspace)}. "
                f"Last content: {_preview(last_content) or '(empty)'}"
            )
            logger.error("%s %s", error, detail)
            raise RuntimeError(f"{error} {detail}") from error

    def _publish(self) -> None:
        """Hand the watcher a bundle when a file changed."""
        if self._on_output is None or not self._workspace:
            return
        bundle = _partial_bundle(self._workspace)
        if bundle is None:
            return
        signature = (
            bundle.policy_source,
            bundle.fit_source,
            bundle.parameters,
            bundle.fit_report,
            bundle.readme,
            tuple(sorted(bundle.figures)),
        )
        if signature == self._published:
            return
        self._published = signature
        self._on_output(bundle)


def _assistant_turn(message: dict) -> dict[str, Any]:
    """The assistant message to send back, including any tool calls.

    Args:
        message: The choice message from the chat response.

    Returns:
        A message the next request can replay.
    """
    content = message.get("content")
    turn: dict[str, Any] = {
        "role": "assistant",
        "content": content if isinstance(content, str) else "",
    }
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        turn["tool_calls"] = calls
    return turn


def _tool_result(workspace: str, call: dict) -> str:
    """Run one tool call and return the text result, including a bad call.

    Args:
        workspace: The demonstration directory.
        call: One tool call from the model.

    Returns:
        The tool output, shortened when it is long.
    """
    function = call.get("function")
    name = function.get("name") if isinstance(function, dict) else ""
    if not isinstance(name, str) or not name:
        return "The tool call has no name."
    try:
        args = _tool_arguments(call)
    except (json.JSONDecodeError, ValueError, TypeError) as error:
        return str(error)
    return _clip(
        _run_workspace_tool(workspace, name, args),
        _QWEN_TOOL_RESULT_CHARS,
    )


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
    response: Any,
    on_output: Callable[[PolicyBundle], None] | None,
    agent: str = "Claude",
) -> dict:
    """Read the bridge body, saving each file snapshot as it arrives.

    Args:
        response: The HTTP response. ``read`` may return the body in pieces.
        on_output: Called with each snapshot that is not the final reply.
        agent: Name written into the job log while the CLI is running.

    Returns:
        The last object, which carries ``text`` or ``error``.

    Raises:
        RuntimeError: The body ended without a reply.
    """
    pending = b""
    final: dict | None = None
    started = time.monotonic()
    seen_files: set[str] = set()
    seen_figures: set[str] = set()

    def take(event: dict) -> None:
        nonlocal final
        log_line = event.get("log")
        if isinstance(log_line, str) and log_line.strip():
            logger.info("%s", log_line.strip())
            return
        if "text" in event or "error" in event:
            final = event
            return
        files = event.get("files", {})
        if not isinstance(files, dict):
            files = {}
        figures = figures_from_payload(event.get("figures", {}))
        new_files = sorted(
            name for name, text in files.items() if isinstance(name, str) and text
        )
        new_figures = sorted(figures)
        seen_files.update(new_files)
        seen_figures.update(new_figures)
        if new_files or new_figures:
            logger.info(
                "%s wrote %s%s.",
                agent,
                ", ".join(new_files) if new_files else "no text files",
                f" and {', '.join(new_figures)}" if new_figures else "",
            )
        if on_output is None:
            return
        on_output(_bundle_from_maps("", files, event.get("figures", {})))

    def wait_log() -> None:
        logger.info(
            "%s CLI still running after %.0f s. files=%s figures=%s",
            agent,
            time.monotonic() - started,
            ",".join(sorted(seen_files)) or "none",
            len(seen_figures),
        )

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
            elif not line.strip():
                wait_log()
    event = _json_object(pending)
    if event is not None:
        take(event)
    if final is None:
        raise RuntimeError(f"The {agent} bridge returned an empty reply.")
    return final


def _read_bundle(workspace: str, writer: str = "claude CLI") -> PolicyBundle:
    """Read the five bundle files a workspace agent was required to write.

    Args:
        workspace: The demonstration directory.
        writer: Who is blamed when a file is missing.

    Returns:
        The bundle, including check images named by the report.

    Raises:
        RuntimeError: A required file is missing or empty.
    """
    files = {}
    for name in ("policy.py", *_BUNDLE_FILES):
        path = os.path.join(workspace, name)
        try:
            with open(path, encoding="utf-8") as handle:
                files[name] = handle.read()
        except OSError as error:
            raise RuntimeError(f"The {writer} did not write {name}.") from error
        if not files[name].strip():
            raise RuntimeError(f"The {writer} did not write {name}.")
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
    """Return a CLI effort level, or an empty string for the model default.

    Args:
        effort: A level such as ``high``, or empty.

    Returns:
        The level, or ``""`` when the caller left it unset.

    Raises:
        RuntimeError: The level is not one the CLI accepts.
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
    on_log: Callable[[str], None] | None = None,
    session_id: str | None = None,
    resume: bool = False,
) -> str | PolicyBundle:
    """Send one prompt to ``claude -p`` and return the program it wrote.

    Without a workspace, tools are disabled and the reply is the final result
    text. With a workspace, the CLI may read and run code in that directory,
    and the reply is the ``policy.py`` it writes. Print mode would otherwise
    wait for a write approval that nobody can give, so that session accepts
    edits. The CLI uses the login on this machine. It does not take an API key.
    Session events, including clipped thinking traces, are written to the log
    as they arrive.

    Args:
        model: A Claude model id or alias, such as ``sonnet``.
        prompt: The instruction and the demonstration summary.
        workspace: Directory of demonstrations. Empty answers from the prompt.
        effort: Claude reasoning effort. Empty keeps the model's default.
        on_log: Called with each clipped session line, for a bridge that
            forwards those lines to the job log.
        session_id: Session to keep, so a later call can resume it.
        resume: Continue ``session_id`` instead of starting a new session.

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
    cli_version = _claude_cli_version()
    _emit_claude_log(
        "Running the local Claude CLI "
        f"cli={cli_version} model={model} "
        f"effort={_usable_effort(effort) or 'default'} "
        f"workspace={'yes' if workspace else 'no'}",
        on_log,
    )
    _emit_claude_log(
        "Claude version in use: " f"requested_model={model} cli={cli_version}",
        on_log,
    )
    command = [
        "claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    if session_id:
        if resume:
            command.extend(["--resume", session_id])
        else:
            command.extend(["--session-id", session_id])
    else:
        command.append("--no-session-persistence")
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
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=workspace,
    )
    stderr_holder = {"text": ""}

    def drain_stderr() -> None:
        if process.stderr is None:
            return
        stderr_holder["text"] = process.stderr.read()

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()
    try:
        if process.stdin is not None:
            process.stdin.write(prompt)
            process.stdin.close()
    except BrokenPipeError:
        pass
    result_text = ""
    assistant_text: list[str] = []
    raw_stdout: list[str] = []
    tool_names: dict[str, str] = {}
    session_error = False
    if process.stdout is not None:
        for raw in process.stdout:
            line = raw.strip()
            if not line:
                continue
            raw_stdout.append(line)
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            for message in _claude_event_logs(event, tool_names):
                _emit_claude_log(message, on_log)
            if event.get("type") == "assistant":
                payload = event.get("message")
                content = payload.get("content") if isinstance(payload, dict) else None
                text = _claude_content_text(content)
                if text.strip():
                    assistant_text.append(text)
            if event.get("type") == "result":
                reply = event.get("result")
                if isinstance(reply, str):
                    result_text = reply
                session_error = bool(event.get("is_error"))
    returncode = process.wait()
    stderr_thread.join(timeout=5)
    stderr = stderr_holder["text"].strip()
    stdout = result_text.strip() or "\n".join(assistant_text).strip()
    if not stdout:
        stdout = "\n".join(raw_stdout).strip()
    if returncode != 0 or session_error:
        detail = (stderr or stdout).strip()
        raise RuntimeError(f"The claude CLI failed: {detail}")
    if not workspace:
        return stdout
    try:
        return _read_bundle(workspace)
    except RuntimeError as error:
        detail = (stdout or stderr).strip()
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
        self._session_id = ""
        self._resume = False
        self._local_workspace = ""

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

    def begin_candidate(self) -> None:
        """Start one Claude session for this candidate."""
        self._session_id = str(uuid.uuid4())
        self._resume = False

    def end_candidate(self) -> None:
        """Close the candidate session and drop a kept workspace."""
        if self._bridge_url and self._session_id:
            self._close_remote_session()
        if self._local_workspace:
            shutil.rmtree(self._local_workspace, ignore_errors=True)
            self._local_workspace = ""
        self._session_id = ""
        self._resume = False

    def complete(self, prompt: str) -> PolicyBundle:
        """Send one prompt to the CLI and return the bundle it wrote.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The policy and, when a workspace was uploaded, the other files.

        Raises:
            RuntimeError: The CLI or the bridge rejected the request.
        """
        logger.info(
            "Asking Claude %s effort=%s via %s.",
            self._model,
            self._effort or "default",
            "bridge" if self._bridge_url else "local CLI",
        )
        if self._bridge_url:
            bundle = self._complete_remote(prompt)
        else:
            result = run_claude_cli(
                self._model,
                prompt,
                self._local_workspace or None,
                effort=self._effort or None,
                session_id=self._session_id or None,
                resume=self._resume,
            )
            bundle = (
                result
                if isinstance(result, PolicyBundle)
                else PolicyBundle(policy_source=result)
            )
        if self._session_id:
            self._resume = True
        logger.info("Claude finished. %s", _bundle_summary(bundle))
        return bundle

    def _complete_remote(self, prompt: str) -> PolicyBundle:
        if not self._bridge_token:
            raise RuntimeError("The Claude bridge token is missing.")
        payload: dict[str, str | bool] = {"model": self._model, "prompt": prompt}
        if self._effort:
            payload["effort"] = self._effort
        if self._workspace_id:
            payload["workspace_id"] = self._workspace_id
        if self._session_id:
            payload["session_id"] = self._session_id
            payload["resume"] = self._resume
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

    def _close_remote_session(self) -> None:
        if not self._bridge_token or not self._session_id:
            return
        request = urllib.request.Request(
            f"{self._bridge_url}/session/close",
            data=json.dumps({"session_id": self._session_id}).encode(),
            method="POST",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {self._bridge_token}",
                NGROK_SKIP_HEADER: "1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                response.read()
        except Exception:
            logger.warning("Could not close the Claude session.", exc_info=True)


def _grok_cli_version() -> str:
    """Return the installed Grok CLI version string, or unknown."""
    try:
        completed = subprocess.run(
            ["grok", "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    text = (completed.stdout or completed.stderr or "").strip()
    return text.splitlines()[0] if text else "unknown"


def _grok_event_logs(event: dict) -> list[str]:
    """Turn one Grok streaming-json event into short job-log lines."""
    kind = event.get("type")
    logs: list[str] = []
    if kind == "thought":
        text = event.get("data")
        if isinstance(text, str) and text.strip():
            logs.append(
                f"Grok thinking ({len(text)} chars): "
                f"{_preview(text, _CLAUDE_LOG_CHARS)}"
            )
        return logs
    if kind == "text":
        text = event.get("data")
        if isinstance(text, str) and text.strip():
            logs.append(f"Grok: {_preview(text, _CLAUDE_LOG_CHARS)}")
        return logs
    if kind == "end":
        logs.append(
            "Grok session ended "
            f"stop={event.get('stopReason') or 'unknown'} "
            f"session={event.get('sessionId') or 'none'}"
        )
        return logs
    if kind in {"tool", "tool_call", "tool_use"}:
        name = event.get("name") or event.get("tool") or "tool"
        logs.append(f"Grok tool {_preview(name, 80)}")
        return logs
    return logs


def run_grok_cli(
    model: str,
    prompt: str,
    workspace: str | None = None,
    effort: str | None = None,
    on_log: Callable[[str], None] | None = None,
    session_id: str | None = None,
    resume: bool = False,
    api_key: str = "",
) -> str | PolicyBundle:
    """Send one prompt to ``grok -p`` and return the program it wrote.

    The long demonstration prompt is written to a file so it stays off argv.
    With a workspace, the CLI may read and run code in that directory, and
    the reply is the ``policy.py`` it writes. The CLI uses the login on this
    machine, or ``XAI_API_KEY`` when a job key is given.

    Args:
        model: A model id from ``grok models``, such as ``grok-4.7``.
        prompt: The instruction and the demonstration summary.
        workspace: Directory of demonstrations. Empty answers from the prompt.
        effort: Grok reasoning effort. Empty keeps the model's default.
        on_log: Called with each clipped session line.
        session_id: Session to keep, so a later call can resume it.
        resume: Continue ``session_id`` instead of starting a new session.
        api_key: Optional xAI key. Empty uses the CLI login.

    Returns:
        The program text, or the bundle when a workspace was given.

    Raises:
        RuntimeError: The CLI is missing, it exits with an error, or it does
            not write ``policy.py``.
    """
    del resume
    if shutil.which("grok") is None:
        raise RuntimeError(
            "The grok CLI is not installed on the machine running this job."
        )
    cli_version = _grok_cli_version()
    _emit_claude_log(
        "Running the local Grok CLI "
        f"cli={cli_version} model={model} "
        f"effort={_usable_effort(effort) or 'default'} "
        f"workspace={'yes' if workspace else 'no'}",
        on_log,
    )
    owned_workspace = False
    directory = workspace
    if not directory:
        directory = tempfile.mkdtemp(prefix="code-policy-grok-")
        owned_workspace = True
    prompt_path = os.path.join(directory, _GROK_PROMPT_FILE)
    with open(prompt_path, "w", encoding="utf-8") as handle:
        handle.write(prompt)
    if workspace:
        instruction = (
            f"Read {_GROK_PROMPT_FILE} and follow it. "
            "Write policy.py, fit.py, parameters.json, fit_report.json, "
            "and README.md."
        )
        rules = _CLI_WORKSPACE_PROMPT
    else:
        instruction = (
            f"Read {_GROK_PROMPT_FILE} and return one python code block that "
            "defines class Policy with reset(), predict(observation, horizon), "
            "and on_action_issued(action)."
        )
        rules = _CLI_SYSTEM_PROMPT
    command = [
        "grok",
        "-p",
        instruction,
        "-m",
        model,
        "--cwd",
        directory,
        "--output-format",
        "streaming-json",
        "--always-approve",
        "--rules",
        rules,
    ]
    if workspace:
        command.extend([
            "--tools",
            _GROK_TOOLS,
            "--disallowed-tools",
            _GROK_DISALLOWED_TOOLS,
        ])
    else:
        command.extend([
            "--disallowed-tools",
            "web_search,web_fetch,Agent,search_replace,run_terminal_cmd",
        ])
    if session_id:
        command.extend(["-s", session_id])
    chosen_effort = _usable_effort(effort)
    if chosen_effort:
        command.extend(["--effort", chosen_effort])
    environment = os.environ.copy()
    if api_key:
        environment["XAI_API_KEY"] = api_key
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=directory,
        env=environment,
    )
    stderr_holder = {"text": ""}

    def drain_stderr() -> None:
        if process.stderr is None:
            return
        stderr_holder["text"] = process.stderr.read()

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()
    assistant_text: list[str] = []
    raw_stdout: list[str] = []
    session_error = False
    try:
        if process.stdout is not None:
            for raw in process.stdout:
                line = raw.strip()
                if not line:
                    continue
                raw_stdout.append(line)
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                for message in _grok_event_logs(event):
                    _emit_claude_log(message, on_log)
                if event.get("type") == "text":
                    text = event.get("data")
                    if isinstance(text, str) and text:
                        assistant_text.append(text)
                if event.get("type") == "end":
                    stop = event.get("stopReason")
                    session_error = isinstance(stop, str) and stop.lower() in {
                        "error",
                        "failed",
                    }
        returncode = process.wait()
        stderr_thread.join(timeout=5)
        stderr = stderr_holder["text"].strip()
        stdout = "".join(assistant_text).strip()
        if not stdout:
            stdout = "\n".join(raw_stdout).strip()
        if returncode != 0 or session_error:
            detail = (stderr or stdout).strip()
            raise RuntimeError(f"The grok CLI failed: {detail}")
        if not workspace:
            return stdout
        try:
            return _read_bundle(workspace, "grok CLI")
        except RuntimeError as error:
            detail = (stdout or stderr).strip()
            if not detail:
                raise
            raise RuntimeError(f"{error} {detail[:400]}") from error
    finally:
        if owned_workspace:
            shutil.rmtree(directory, ignore_errors=True)


class GrokCliClient:
    """Asks the Grok CLI to write a policy.

    The CLI uses the login on the machine that runs it, or a job API key
    passed as ``XAI_API_KEY``. A bridge URL sends the prompt to that machine
    instead, which is how a cluster pod reaches a login that stays on this
    computer.
    """

    def __init__(
        self,
        model: str,
        bridge_url: str = "",
        bridge_token: str = "",
        effort: str | None = None,
        api_key: str = "",
    ) -> None:
        """Remember which Grok model to use, and where the CLI is.

        Args:
            model: A model id from ``grok models``, such as ``grok-4.7``.
            bridge_url: The bridge that runs the CLI. Empty runs it here.
            bridge_token: The bearer token that bridge expects.
            effort: Grok reasoning effort. Empty keeps the model's default.
            api_key: Optional xAI key. Empty uses the CLI login.
        """
        self._model = model
        self._bridge_url = bridge_url.rstrip("/")
        self._bridge_token = bridge_token
        self._effort = _usable_effort(effort)
        self._api_key = api_key
        self._workspace_id = ""
        self._on_output: Callable[[PolicyBundle], None] | None = None
        self._session_id = ""
        self._resume = False
        self._local_workspace = ""

    def watch(self, on_output: Callable[[PolicyBundle], None]) -> None:
        """Save each file snapshot the bridge sends before the CLI exits.

        Args:
            on_output: Called with the files that changed since the last snapshot.
        """
        self._on_output = on_output

    def bind_workspace(self, workspace: str) -> None:
        """Remember the demonstration directory or the bridge archive id.

        Args:
            workspace: A local directory, or the id returned by the bridge.
        """
        if self._bridge_url:
            self._workspace_id = workspace
        else:
            self._local_workspace = workspace

    def begin_candidate(self) -> None:
        """Start one Grok session for this candidate."""
        self._session_id = str(uuid.uuid4())
        self._resume = False

    def end_candidate(self) -> None:
        """Close the candidate session. The demonstration directory stays."""
        if self._bridge_url and self._session_id:
            self._close_remote_session()
        self._session_id = ""
        self._resume = False

    def complete(self, prompt: str) -> PolicyBundle:
        """Send one prompt to the CLI and return the bundle it wrote.

        Args:
            prompt: The instruction and the demonstration summary.

        Returns:
            The policy and, when a workspace was bound, the other files.

        Raises:
            RuntimeError: The CLI or the bridge rejected the request.
        """
        logger.info(
            "Asking Grok %s effort=%s via %s.",
            self._model,
            self._effort or "default",
            "bridge" if self._bridge_url else "local CLI",
        )
        if self._bridge_url:
            bundle = self._complete_remote(prompt)
        else:
            result = run_grok_cli(
                self._model,
                prompt,
                self._local_workspace or None,
                effort=self._effort or None,
                session_id=self._session_id or None,
                resume=self._resume,
                api_key=self._api_key,
            )
            bundle = (
                result
                if isinstance(result, PolicyBundle)
                else PolicyBundle(policy_source=result)
            )
        if self._session_id:
            self._resume = True
        logger.info("Grok finished. %s", _bundle_summary(bundle))
        return bundle

    def _complete_remote(self, prompt: str) -> PolicyBundle:
        if not self._bridge_token:
            raise RuntimeError("The Grok bridge token is missing.")
        payload: dict[str, str | bool] = {
            "provider": "grok",
            "model": self._model,
            "prompt": prompt,
        }
        if self._effort:
            payload["effort"] = self._effort
        if self._api_key:
            payload["api_key"] = self._api_key
        if self._workspace_id:
            payload["workspace_id"] = self._workspace_id
        if self._session_id:
            payload["session_id"] = self._session_id
            payload["resume"] = self._resume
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
                body = _read_bridge_events(response, self._on_output, "Grok")
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise RuntimeError(
                f"The Grok bridge rejected the request: {detail}"
            ) from error
        except RuntimeError:
            raise
        except Exception as error:
            raise RuntimeError(f"The Grok bridge request failed: {error}") from error
        failure = body.get("error")
        if isinstance(failure, str) and failure:
            raise RuntimeError(f"The Grok bridge rejected the request: {failure}")
        text = body.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("The Grok bridge returned an empty reply.")
        files = body.get("files", {})
        if not isinstance(files, dict):
            files = {}
        return _bundle_from_maps(text, files, body.get("figures", {}))

    def _close_remote_session(self) -> None:
        if not self._bridge_token or not self._session_id:
            return
        request = urllib.request.Request(
            f"{self._bridge_url}/session/close",
            data=json.dumps({"session_id": self._session_id}).encode(),
            method="POST",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {self._bridge_token}",
                NGROK_SKIP_HEADER: "1",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                response.read()
        except Exception:
            logger.warning("Could not close the Grok session.", exc_info=True)
