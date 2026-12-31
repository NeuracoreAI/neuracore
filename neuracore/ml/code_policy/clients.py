"""Coding-agent clients used to write a policy program."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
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
    "fit.py may import os and open the workspace under "
    'if __name__ == "__main__". '
    "fit.py must read every step and every camera frame. "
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
_QWEN_TOOL_TURNS = 24
_QWEN_READ_CHARS = 60_000
_QWEN_TOOL_RESULT_CHARS = 12_000
_QWEN_LIST_LIMIT = 200
_QWEN_RUN_TIMEOUT_SECONDS = 600
_QWEN_LOG_CHARS = 800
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
    "fit.py may import os and open the workspace under "
    'if __name__ == "__main__". '
    "fit.py must read every step and every camera frame. "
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
