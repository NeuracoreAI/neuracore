"""HTTP bridge that lets a cluster pod use a coding CLI on this machine.

The pod cannot see this machine's Claude or Grok login. It calls this process
instead. ``/complete`` runs ``claude -p`` or ``grok -p``. Every other path is
forwarded to the local Neuracore API, so the same tunnel carries the dataset
calls.

Both kinds of request must present the bridge token. ``/complete`` uses
``Authorization: Bearer``. Forwarded requests use ``X-Code-Policy-Bridge``.
"""

from __future__ import annotations

import argparse
import base64
import hmac
import http.client
import json
import os
import secrets
import shutil
import sys
import tarfile
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

from neuracore_types.code_policy.check_figures import (
    MAX_CHECK_FIGURE_BYTES,
    MAX_CHECK_FIGURES,
    check_figure_bytes,
    valid_check_figure_path,
)

from neuracore.ml.code_policy.clients import (
    CLI_BRIDGE_HEADER,
    CLI_EFFORTS,
    PolicyBundle,
    run_claude_cli,
    run_grok_cli,
)

_COMPLETE_LIMIT = 16 * 1024 * 1024
_PROXY_LIMIT = 32 * 1024 * 1024
_WORKSPACE_LIMIT = 4 * 1024 * 1024 * 1024
_workspaces: dict[str, str] = {}
_workspace_lock = threading.Lock()
_sessions: dict[str, str] = {}
_session_lock = threading.Lock()
# ngrok closes an HTTP connection after 5 minutes with no bytes from the
# upstream. /complete sends a newline at least this often until Claude replies.
_KEEPALIVE_INTERVAL_S = 60.0
# How often to look for files the CLI has written into the workspace.
_OUTPUT_POLL_S = 1.0
_OUTPUT_FILES = (
    "policy.py",
    "fit.py",
    "parameters.json",
    "fit_report.json",
    "README.md",
)
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}
_cli_lock = threading.Lock()


def _workspace_root() -> str:
    root = os.path.join(tempfile.gettempdir(), "code-policy-workspaces")
    os.makedirs(root, exist_ok=True)
    return root


def _snapshot_workspace(workspace: str) -> tuple[dict[str, str], dict[str, str]]:
    """Read the bundle files and check images currently in a workspace.

    A missing file, an empty file, or bytes that are not a small PNG or JPEG
    under checks/ are omitted.

    Args:
        workspace: Directory the CLI is writing.

    Returns:
        Text files keyed by name, and base64 images keyed by a checks/ path.
    """
    files: dict[str, str] = {}
    for name in _OUTPUT_FILES:
        path = os.path.join(workspace, name)
        try:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        except (OSError, UnicodeError):
            continue
        if text.strip():
            files[name] = text
    figures: dict[str, str] = {}
    checks = os.path.join(workspace, "checks")
    root = os.path.realpath(workspace)
    try:
        names = sorted(os.listdir(checks))
    except OSError:
        return files, figures
    for name in names:
        if len(figures) >= MAX_CHECK_FIGURES:
            break
        relative = f"checks/{name}"
        if not valid_check_figure_path(relative):
            continue
        candidate = os.path.realpath(os.path.join(checks, name))
        try:
            if os.path.commonpath([root, candidate]) != root:
                continue
        except ValueError:
            continue
        if not os.path.isfile(candidate):
            continue
        try:
            with open(candidate, "rb") as handle:
                raw = handle.read(MAX_CHECK_FIGURE_BYTES + 1)
        except OSError:
            continue
        if not check_figure_bytes(relative, raw):
            continue
        figures[relative] = base64.b64encode(raw).decode("ascii")
    return files, figures


class _WorkspaceWatch:
    """Queues the bundle files that changed since the last look."""

    def __init__(self) -> None:
        self._files: dict[str, str] = {}
        self._figures: dict[str, str] = {}
        self._pending: list[bytes] = []
        self._lock = threading.Lock()

    def publish(self, workspace: str) -> None:
        """Queue one JSON object when a file or image changed.

        Args:
            workspace: Directory the CLI is writing. A missing directory is
                ignored.
        """
        if not workspace:
            return
        with self._lock:
            if not os.path.isdir(workspace):
                return
            files, figures = _snapshot_workspace(workspace)
            changed_files = {
                name: text
                for name, text in files.items()
                if self._files.get(name) != text
            }
            changed_figures = {
                path: encoded
                for path, encoded in figures.items()
                if self._figures.get(path) != encoded
            }
            if not changed_files and not changed_figures:
                return
            self._files = files
            self._figures = figures
            payload: dict[str, Any] = {}
            if changed_files:
                payload["files"] = changed_files
            if changed_figures:
                payload["figures"] = changed_figures
            self._pending.append(_json_bytes(payload) + b"\n")

    def drain(self) -> list[bytes]:
        """Return the snapshots queued since the last drain."""
        with self._lock:
            batch = self._pending
            self._pending = []
        return batch


def _extract_workspace(identifier: str) -> str:
    """Copy one stored archive into a fresh directory."""
    with _workspace_lock:
        archive = _workspaces.get(identifier, "")
    if not archive or not os.path.isfile(archive):
        raise FileNotFoundError("The workspace is not on this bridge.")
    destination = tempfile.mkdtemp(prefix="code-policy-")
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(destination, filter="data")
    return destination


def _session_workspace(session_id: str, workspace_id: str, resume: bool) -> str:
    """Return the directory this candidate session keeps across revisions."""
    with _session_lock:
        existing = _sessions.get(session_id, "")
    if resume:
        if not existing or not os.path.isdir(existing):
            raise FileNotFoundError("The candidate session is not on this bridge.")
        return existing
    if existing and os.path.isdir(existing):
        return existing
    destination = (
        _extract_workspace(workspace_id)
        if workspace_id
        else tempfile.mkdtemp(prefix="code-policy-")
    )
    with _session_lock:
        _sessions[session_id] = destination
    return destination


def _close_session(session_id: str) -> None:
    """Drop the directory kept for one candidate session."""
    with _session_lock:
        path = _sessions.pop(session_id, "")
    if path:
        shutil.rmtree(path, ignore_errors=True)


class _BridgeServer(ThreadingHTTPServer):
    """Serves the bridge until it is shut down."""

    daemon_threads = True
    allow_reuse_address = True


def _authorized(presented: str, token: str) -> bool:
    if not presented or len(presented) != len(token):
        return False
    return hmac.compare_digest(presented, token)


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload).encode()


def build_handler(token: str, upstream: str) -> type[BaseHTTPRequestHandler]:
    """Build a request handler bound to one token and one local API.

    Args:
        token: The secret callers must present.
        upstream: The local Neuracore origin, such as ``http://127.0.0.1:8000``.

    Returns:
        A handler class for ``ThreadingHTTPServer``.
    """
    origin = urlsplit(upstream)

    class Handler(BaseHTTPRequestHandler):
        """Accept one bridge request."""

        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            """Skip the default log, which can include request details."""
            return

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch()

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch()

        def do_PUT(self) -> None:  # noqa: N802
            self._dispatch()

        def do_PATCH(self) -> None:  # noqa: N802
            self._dispatch()

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch()

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._dispatch()

        def do_HEAD(self) -> None:  # noqa: N802
            self._dispatch()

        def _dispatch(self) -> None:
            path = urlsplit(self.path).path
            if path == "/health" and self.command in {"GET", "HEAD"}:
                self._send(200, {"ok": True})
                return
            if path == "/complete":
                self._complete()
                return
            if path == "/session/close":
                self._close_session()
                return
            if path == "/workspace":
                self._accept_workspace()
                return
            self._proxy()

        def _complete(self) -> None:
            if self.command != "POST":
                self._send(405, {"error": "POST only."})
                return
            presented = ""
            authorization = self.headers.get("Authorization", "")
            if authorization.startswith("Bearer "):
                presented = authorization[len("Bearer ") :]
            if not _authorized(presented, token):
                self._send(401, {"error": "Unauthorized."})
                return
            try:
                raw = self._read_body(_COMPLETE_LIMIT)
                payload = json.loads(raw.decode())
            except ValueError as error:
                self._send(400, {"error": str(error)})
                return
            except json.JSONDecodeError:
                self._send(400, {"error": "The request body is not JSON."})
                return
            model = payload.get("model") if isinstance(payload, dict) else None
            prompt = payload.get("prompt") if isinstance(payload, dict) else None
            provider = payload.get("provider") if isinstance(payload, dict) else None
            if provider is None or provider == "":
                provider = "anthropic"
            elif provider not in {"anthropic", "grok"}:
                self._send(400, {"error": "The provider is not usable."})
                return
            api_key = payload.get("api_key") if isinstance(payload, dict) else None
            if api_key is None:
                api_key = ""
            elif not isinstance(api_key, str):
                self._send(400, {"error": "api_key must be a string."})
                return
            effort = payload.get("effort") if isinstance(payload, dict) else None
            if effort is None or effort == "":
                effort = None
            elif not isinstance(effort, str) or effort not in CLI_EFFORTS:
                self._send(400, {"error": "The effort level is not usable."})
                return
            workspace_id = (
                payload.get("workspace_id") if isinstance(payload, dict) else None
            )
            session_id = (
                payload.get("session_id") if isinstance(payload, dict) else None
            )
            resume = bool(payload.get("resume")) if isinstance(payload, dict) else False
            if workspace_id is not None and not isinstance(workspace_id, str):
                self._send(400, {"error": "workspace_id must be a string."})
                return
            if session_id is not None and not isinstance(session_id, str):
                self._send(400, {"error": "session_id must be a string."})
                return
            if (
                isinstance(session_id, str)
                and session_id
                and not all(
                    character.isalnum() or character in "-" for character in session_id
                )
            ):
                self._send(400, {"error": "The session id is not usable."})
                return
            if isinstance(workspace_id, str) and workspace_id:
                with _workspace_lock:
                    known = workspace_id in _workspaces
                if not known:
                    self._send(400, {"error": "The workspace is not on this bridge."})
                    return
            if not isinstance(model, str) or not isinstance(prompt, str) or not prompt:
                self._send(400, {"error": "model and prompt are required."})
                return
            if not all(
                character.isalnum() or character in "._:-" for character in model
            ):
                self._send(400, {"error": "The model id is not usable."})
                return
            outcome: dict[str, str] = {}
            extracted: dict[str, str] = {}
            watch = _WorkspaceWatch()
            pending_logs: list[str] = []
            log_lock = threading.Lock()

            def on_log(message: str) -> None:
                if not message:
                    return
                with log_lock:
                    pending_logs.append(message)

            def run_cli() -> None:
                extract = ""
                acquired = False
                try:
                    if isinstance(session_id, str) and session_id:
                        extract = _session_workspace(
                            session_id,
                            workspace_id if isinstance(workspace_id, str) else "",
                            resume,
                        )
                        extracted["path"] = extract
                    elif isinstance(workspace_id, str) and workspace_id:
                        extract = _extract_workspace(workspace_id)
                        extracted["path"] = extract
                    acquired = _cli_lock.acquire(blocking=False)
                    cli_name = "Grok" if provider == "grok" else "Claude"
                    if not acquired:
                        on_log(
                            f"Waiting for the {cli_name} CLI. "
                            "Another session is using it."
                        )
                        _cli_lock.acquire()
                        acquired = True
                    effort_value = effort if isinstance(effort, str) else None
                    keep_session = isinstance(session_id, str) and bool(session_id)
                    if provider == "grok":
                        result = run_grok_cli(
                            model,
                            prompt,
                            extract or None,
                            effort=effort_value,
                            on_log=on_log,
                            session_id=(
                                session_id if isinstance(session_id, str) else None
                            ),
                            resume=bool(resume) if keep_session else False,
                            api_key=api_key,
                        )
                    elif keep_session:
                        result = run_claude_cli(
                            model,
                            prompt,
                            extract or None,
                            effort=effort_value,
                            on_log=on_log,
                            session_id=session_id,
                            resume=bool(resume),
                        )
                    else:
                        result = run_claude_cli(
                            model,
                            prompt,
                            extract or None,
                            effort=effort_value,
                            on_log=on_log,
                        )
                    if isinstance(result, PolicyBundle):
                        outcome["text"] = result.policy_source
                        outcome["files"] = json.dumps(result.files())
                        if result.figures:
                            outcome["figures"] = json.dumps(result.figures)
                    else:
                        outcome["text"] = result
                    if extract:
                        watch.publish(extract)
                except Exception as error:
                    outcome["error"] = str(error)[:500]
                finally:
                    if acquired:
                        _cli_lock.release()
                    keep = isinstance(session_id, str) and bool(session_id)
                    if extract and not keep:
                        shutil.rmtree(extract, ignore_errors=True)
                        extracted.pop("path", None)

            def flush_logs() -> bool:
                with log_lock:
                    batch = pending_logs[:]
                    pending_logs.clear()
                wrote = False
                for message in batch:
                    self._write_chunk(_json_bytes({"log": message}) + b"\n")
                    wrote = True
                return wrote

            def flush_watch() -> bool:
                wrote = flush_logs()
                path = extracted.get("path", "")
                if path:
                    watch.publish(path)
                for snapshot in watch.drain():
                    self._write_chunk(snapshot)
                    wrote = True
                return wrote

            worker = threading.Thread(target=run_cli, daemon=True)
            worker.start()
            try:
                self._begin_chunked()
                poll = min(_OUTPUT_POLL_S, _KEEPALIVE_INTERVAL_S)
                next_keepalive = time.monotonic() + _KEEPALIVE_INTERVAL_S
                while worker.is_alive():
                    worker.join(poll)
                    wrote = flush_watch()
                    now = time.monotonic()
                    if worker.is_alive() and not wrote and now >= next_keepalive:
                        self._write_chunk(b"\n")
                        next_keepalive = now + _KEEPALIVE_INTERVAL_S
                    elif wrote:
                        next_keepalive = now + _KEEPALIVE_INTERVAL_S
                flush_watch()
                if "error" in outcome:
                    payload = {"error": outcome["error"]}
                else:
                    payload = {"text": outcome.get("text", "")}
                    if outcome.get("files"):
                        payload["files"] = json.loads(outcome["files"])
                    if outcome.get("figures"):
                        payload["figures"] = json.loads(outcome["figures"])
                self._write_chunk(_json_bytes(payload))
                self._end_chunks()
            except (BrokenPipeError, ConnectionResetError):
                return

        def _close_session(self) -> None:
            if self.command != "POST":
                self._send(405, {"error": "POST only."})
                return
            presented = ""
            authorization = self.headers.get("Authorization", "")
            if authorization.startswith("Bearer "):
                presented = authorization[len("Bearer ") :]
            if not _authorized(presented, token):
                self._send(401, {"error": "Unauthorized."})
                return
            try:
                raw = self._read_body(_COMPLETE_LIMIT)
                payload = json.loads(raw.decode())
            except (ValueError, json.JSONDecodeError) as error:
                self._send(400, {"error": str(error)})
                return
            session_id = (
                payload.get("session_id") if isinstance(payload, dict) else None
            )
            if not isinstance(session_id, str) or not session_id:
                self._send(400, {"error": "session_id is required."})
                return
            _close_session(session_id)
            self._send(200, {"ok": True})

        def _accept_workspace(self) -> None:
            if self.command != "POST":
                self._send(405, {"error": "POST only."})
                return
            presented = ""
            authorization = self.headers.get("Authorization", "")
            if authorization.startswith("Bearer "):
                presented = authorization[len("Bearer ") :]
            if not _authorized(presented, token):
                self._send(401, {"error": "Unauthorized."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send(400, {"error": "The workspace archive is missing."})
                return
            if length <= 0 or length > _WORKSPACE_LIMIT:
                self._send(
                    400, {"error": "The workspace archive is missing or too large."}
                )
                return
            identifier = secrets.token_urlsafe(16)
            path = os.path.join(_workspace_root(), f"{identifier}.tar.gz")
            remaining = length
            try:
                with open(path, "wb") as handle:
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        handle.write(chunk)
                        remaining -= len(chunk)
            except OSError as error:
                self._send(400, {"error": str(error)})
                return
            if remaining:
                os.remove(path)
                self._send(400, {"error": "The workspace archive ended early."})
                return
            with _workspace_lock:
                _workspaces[identifier] = path
            self._send(200, {"id": identifier})

        def _proxy(self) -> None:
            if not _authorized(self.headers.get(CLI_BRIDGE_HEADER, ""), token):
                self._send(401, {"error": "Unauthorized."})
                return
            try:
                body = self._read_body(_PROXY_LIMIT)
            except ValueError as error:
                self._send(400, {"error": str(error)})
                return
            headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in _HOP_HEADERS
                and key.lower() != CLI_BRIDGE_HEADER.lower()
            }
            headers["Host"] = origin.netloc
            if body:
                headers["Content-Length"] = str(len(body))
            connection = http.client.HTTPConnection(
                origin.hostname or "127.0.0.1",
                origin.port or 80,
                timeout=300,
            )
            try:
                connection.request(
                    self.command, self.path, body=body or None, headers=headers
                )
                upstream_response = connection.getresponse()
                payload = upstream_response.read()
                status = upstream_response.status
                response_headers = [
                    (key, value)
                    for key, value in upstream_response.getheaders()
                    if key.lower() not in _HOP_HEADERS
                ]
            except Exception as error:
                self._send(502, {"error": f"The local API is unreachable: {error}"})
                return
            finally:
                connection.close()
            self._send_raw(status, payload, response_headers)

        def _read_body(self, limit: int) -> bytes:
            raw_length = self.headers.get("Content-Length", "")
            if not raw_length:
                return b""
            try:
                length = int(raw_length)
            except ValueError as error:
                raise ValueError("Content-Length is not a number.") from error
            if length < 0 or length > limit:
                raise ValueError("The request body is too large.")
            return self.rfile.read(length)

        def _begin_chunked(self) -> None:
            """Start a 200 response that can be written before Claude finishes."""
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._write_chunk(b"\n")

        def _write_chunk(self, data: bytes) -> None:
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def _end_chunks(self) -> None:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = b"" if self.command == "HEAD" else _json_bytes(payload)
            self._send_raw(
                status,
                body,
                [("Content-Type", "application/json")],
            )

        def _send_raw(
            self, status: int, body: bytes, headers: list[tuple[str, str]]
        ) -> None:
            self.send_response(status)
            for key, value in headers:
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

    return Handler


def serve(host: str, port: int, token: str, upstream: str) -> _BridgeServer:
    """Listen for bridge requests.

    Args:
        host: The bind address. This should stay on localhost.
        port: The bind port. ``0`` asks the operating system to choose one.
        token: The secret callers must present.
        upstream: The local Neuracore origin.

    Returns:
        The running server's owner. Call ``serve_forever`` on it.
    """
    return _BridgeServer((host, port), build_handler(token, upstream))


def _https_url(tunnel: dict) -> str:
    """Return the tunnel's https URL, or an empty string."""
    public = str(tunnel.get("public_url", "")).rstrip("/")
    if public.startswith("https://"):
        return public
    return ""


def _is_internal_url(url: str) -> bool:
    """Return whether this ngrok URL is reachable only inside the account."""
    host = urlsplit(url).hostname or ""
    return host == "internal" or host.endswith(".internal")


def _tunnel_url(api: str, port: int) -> str:
    """Return the https address callers should use to reach this bridge.

    A dedicated public tunnel for this port is used as-is. When the port is
    published only as an internal endpoint, the shared public hostname on the
    same agent is returned instead, because cluster jobs cannot reach
    ``.internal``.

    Args:
        api: The ngrok agent API, such as ``http://127.0.0.1:4040``.
        port: The local port this bridge is listening on.

    Returns:
        The public https URL, or an empty string when that port is not published.
    """
    with urlopen(f"{api.rstrip('/')}/api/tunnels", timeout=2) as response:
        payload = json.loads(response.read().decode())
    suffix = f":{port}"
    bridge_url = ""
    public_url = ""
    for tunnel in payload.get("tunnels", []):
        if not isinstance(tunnel, dict):
            continue
        url = _https_url(tunnel)
        if not url:
            continue
        config = tunnel.get("config")
        addr = str(config.get("addr", "")) if isinstance(config, dict) else ""
        if addr.rstrip("/").endswith(suffix):
            bridge_url = url
        elif not _is_internal_url(url) and not public_url:
            public_url = url
    if bridge_url and not _is_internal_url(bridge_url):
        return bridge_url
    if bridge_url and public_url:
        return public_url
    return ""


def _write_bridge_file(path: str, url: str, token: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump({"url": url, "token": token}, handle)
    os.replace(temporary, path)


def _remember_token(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return secrets.token_urlsafe(32)
    token = payload.get("token") if isinstance(payload, dict) else None
    if isinstance(token, str) and len(token.strip()) >= 16:
        return token.strip()
    return secrets.token_urlsafe(32)


def _publish(path: str, token: str, api: str, port: int, stop: threading.Event) -> None:
    misses = 0
    while not stop.is_set():
        try:
            url = _tunnel_url(api, port)
        except Exception:
            url = ""
        if url:
            misses = 0
            try:
                _write_bridge_file(path, url, token)
            except OSError as error:
                print(f"Could not publish the bridge address: {error}", file=sys.stderr)
        else:
            misses += 1
            if misses >= 3 and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        stop.wait(2)


def main() -> None:
    """Serve the bridge and publish its ngrok address for the backend."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--upstream", default="http://127.0.0.1:8000")
    parser.add_argument("--publish-file", default="")
    parser.add_argument("--ngrok-api", default="http://127.0.0.1:4040")
    args = parser.parse_args()
    token = (
        _remember_token(args.publish_file)
        if args.publish_file
        else secrets.token_urlsafe(32)
    )
    stop = threading.Event()
    if args.publish_file:
        threading.Thread(
            target=_publish,
            args=(args.publish_file, token, args.ngrok_api, args.port, stop),
            daemon=True,
        ).start()
    server = serve(args.host, args.port, token, args.upstream)
    print(f"CLI bridge listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        server.shutdown()


if __name__ == "__main__":
    main()
