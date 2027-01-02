"""Worker entry: download the dataset, write a policy, upload the rollouts."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from neuracore_types import CodePolicyJob, CodePolicyJobStatus, CodePolicyProvider

from neuracore.core.data.dataset import SynchronizedDataset
from neuracore.ml.code_policy.clients import (
    CLI_BRIDGE_HEADER,
    NGROK_SKIP_HEADER,
    ClaudeCliClient,
    CodingAgentClient,
    GrokCliClient,
    ModelClient,
    PolicyBundle,
)
from neuracore.ml.code_policy.generate import CandidateProgram, generate
from neuracore.ml.code_policy.workspace import (
    WorkspaceFrames,
    recording_from_synced,
    upload_workspace,
    write_workspace,
)
from neuracore.ml.logging.code_policy_log_streamer import CodePolicyLogStreamer
from neuracore.ml.logging.json_line_formatter import JsonLineLogFormatter
from neuracore.ml.logging.stream_handlers import build_stream_handlers
from neuracore.ml.utils.code_policy_storage_handler import CodePolicyStorageHandler

logger = logging.getLogger(__name__)


def setup_logging(output_dir: Path) -> None:
    """Write generation logs as JSON lines, the same way training does."""
    output_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_dir / "generate.log")
    file_handler.setFormatter(JsonLineLogFormatter())
    handlers: list[logging.Handler] = [file_handler, *build_stream_handlers()]
    logging.basicConfig(
        level=logging.INFO,
        handlers=handlers,
        force=True,
    )
    logging.getLogger("neuracore").setLevel(logging.DEBUG)


def _request(method: str, url: str, bearer: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {
        "Content-Type": "application/json",
        NGROK_SKIP_HEADER: "1",
    }
    # The key exchange is public. Job routes reject the raw API key and need
    # the JWT that exchange returns.
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers=headers,
    )
    bridge_token = os.environ.get("CODE_POLICY_CLI_TOKEN", "")
    if bridge_token:
        request.add_header(CLI_BRIDGE_HEADER, bridge_token)
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode())


def _access_token(api_url: str, api_key: str) -> str:
    """Exchange the workload API key for a JWT the job routes accept."""
    body = _request(
        "POST",
        f"{api_url}/auth/verify-api-key",
        "",
        {"api_key": api_key},
    )
    token = body.get("access_token")
    if not token:
        raise RuntimeError("Login succeeded but no access token returned.")
    return token


def _install_bridge_header() -> None:
    """Add the bridge token to SDK requests that travel through the tunnel.

    The version check and the key exchange do not use the auth headers, so the
    token also has to sit on the shared session.
    """
    token = os.environ.get("CODE_POLICY_CLI_TOKEN", "")
    if not token:
        return
    from neuracore.core.auth import get_auth
    from neuracore.core.utils.http_session import install_session_headers

    extra = {CLI_BRIDGE_HEADER: token, NGROK_SKIP_HEADER: "1"}
    install_session_headers(extra)
    auth = get_auth()
    original = auth.get_headers

    def headers() -> dict:
        return {**original(), **extra}

    auth.get_headers = headers  # type: ignore[method-assign]


def _login(org_id: str) -> None:
    """Authenticate the SDK so log uploads can use the current organization."""
    import neuracore as nc

    _install_bridge_header()
    nc.login()
    nc.set_organization(org_id)


def _synchronized(job: CodePolicyJob) -> SynchronizedDataset:
    """Load the dataset the way a training run does, at the job's frequency."""
    import neuracore as nc
    from neuracore.core.utils.embodiment_description_utils import (
        merge_cross_embodiment_description,
    )

    dataset = nc.get_dataset(id=job.dataset_id)
    union = merge_cross_embodiment_description(
        job.input_cross_embodiment_description,
        job.output_cross_embodiment_description,
    )
    return dataset.synchronize(
        frequency=job.frequency,
        prefetch_videos=True,
        cross_embodiment_union=union,
    )


def _output_payload(bundle: PolicyBundle) -> dict:
    """The model files in one bundle that are worth storing."""
    payload: dict = {}
    if bundle.policy_source.strip():
        payload["policy_source"] = bundle.policy_source
    if bundle.fit_source.strip():
        payload["fit_source"] = bundle.fit_source
    if bundle.parameters.strip():
        payload["parameters"] = bundle.parameters
    if bundle.fit_report.strip():
        payload["fit_report"] = bundle.fit_report
    if bundle.readme.strip():
        payload["readme"] = bundle.readme
    if bundle.figures:
        payload["check_figures"] = bundle.figures
    return payload


def _post_output(
    url: str,
    bearer: str,
    bundle: PolicyBundle,
    candidate: int | None = None,
    held_out_error: float | None = None,
    error: str | None = None,
) -> None:
    """Store one bundle without finishing the job.

    A failed post is logged. The final complete call still writes the kept
    program.
    """
    payload = _output_payload(bundle)
    if candidate is not None:
        payload["candidate"] = candidate
    if held_out_error is not None:
        payload["held_out_error"] = held_out_error
    if error:
        payload["error"] = error
    if not payload:
        return
    try:
        _request("POST", url, bearer, payload)
    except Exception:
        logger.warning("Could not store the code policy output yet.", exc_info=True)


def _post_complete(url: str, bearer: str, payload: dict) -> None:
    try:
        _request("POST", url, bearer, payload)
    except urllib.error.HTTPError as error:
        detail = error.read().decode()
        raise RuntimeError(
            f"Could not store the code policy result: {detail}"
        ) from error


def main() -> None:
    """Run one code policy job from the environment the machine was given."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--org-id", required=True)
    args = parser.parse_args()
    log_dir = Path(tempfile.mkdtemp(prefix="code-policy-logs-"))
    setup_logging(log_dir)
    api_url = os.environ["NEURACORE_API_URL"].rstrip("/")
    api_key = os.environ["NEURACORE_API_KEY"]
    token = _access_token(api_url, api_key)
    model_key = os.environ.get("CODE_POLICY_API_KEY", "")
    bridge_url = os.environ.get("CODE_POLICY_CLI_URL", "")
    bridge_token = os.environ.get("CODE_POLICY_CLI_TOKEN", "")
    job_url = f"{api_url}/org/{args.org_id}/code-policies/jobs/{args.job_id}"
    job = CodePolicyJob.model_validate(_request("GET", job_url, token))
    logger.info(
        "Starting code policy job %s provider=%s model=%s effort=%s "
        "candidates=%s horizon=%s frequency=%s "
        "dataset=%s inputs=%s outputs=%s",
        job.id,
        job.provider.value,
        job.model,
        job.effort.value if job.effort is not None else "default",
        job.candidate_count,
        job.horizon,
        job.frequency,
        job.dataset_id,
        ",".join(data_type.value for data_type in job.input_data_types),
        ",".join(data_type.value for data_type in job.output_data_types),
    )
    logger.info(
        "Claude version requested for job %s: model=%s",
        job.id,
        job.model,
    )
    log_streamer: CodePolicyLogStreamer | None = None
    try:
        _login(args.org_id)
        storage_handler = CodePolicyStorageHandler(job_id=job.id)
        log_streamer = CodePolicyLogStreamer(
            storage_handler=storage_handler,
            output_dir=log_dir,
        )
        log_streamer.start()
        logger.info("Streaming generation logs for job %s", job.id)
        client: ModelClient
        effort = job.effort.value if job.effort is not None else None
        if job.provider.value == CodePolicyProvider.GROK.value:
            client = GrokCliClient(
                job.model, bridge_url, bridge_token, effort, model_key
            )
        elif model_key:
            client = CodingAgentClient(
                job.provider,
                job.model,
                model_key,
                effort if job.provider.value == "anthropic" else None,
            )
        elif job.provider.value == "anthropic":
            client = ClaudeCliClient(job.model, bridge_url, bridge_token, effort)
        else:
            raise RuntimeError(
                "OpenAI and Qwen need an API key. The Claude CLI is Anthropic only."
            )
        input_types = [data_type.value for data_type in job.input_data_types]
        output_types = [data_type.value for data_type in job.output_data_types]
        logger.info("Synchronizing dataset %s at %s Hz.", job.dataset_id, job.frequency)
        synced = _synchronized(job)
        directory = Path(tempfile.mkdtemp(prefix="code-policy-workspace-"))
        logger.info("Loading %s synchronized recordings.", len(synced))
        recordings = []
        for index in range(len(synced)):
            recordings.append(
                recording_from_synced(
                    synced[index],
                    input_types,
                    output_types,
                    image_directory=directory,
                )
            )
            loaded = index + 1
            if loaded == 1 or loaded == len(synced) or loaded % 5 == 0:
                logger.info("Loaded recording %s/%s.", loaded, len(synced))
        logger.info("Loaded %s recordings for job %s", len(recordings), job.id)
        logger.info("Writing the demonstration workspace.")
        episodes = write_workspace(
            directory,
            recordings,
            input_types,
            output_types,
            job.horizon,
            job.frequency,
        )
        frame_count = sum(len(recording.frames) for recording in episodes.recordings)
        logger.info(
            "Wrote workspace with %s recordings and %s scored frames.",
            len(episodes.recordings),
            frame_count,
        )
        if isinstance(client, ClaudeCliClient) and bridge_url and bridge_token:
            logger.info("Uploading the workspace to the Claude bridge.")
            workspace_id = upload_workspace(directory, bridge_url, bridge_token)
            client.bind_workspace(workspace_id)
            logger.info("Claude bridge stored workspace %s.", workspace_id)
        if isinstance(client, GrokCliClient):
            if bridge_url and bridge_token:
                logger.info("Uploading the workspace to the Grok bridge.")
                workspace_id = upload_workspace(directory, bridge_url, bridge_token)
                client.bind_workspace(workspace_id)
                logger.info("Grok bridge stored workspace %s.", workspace_id)
            else:
                client.bind_workspace(str(directory))
                logger.info("Grok workspace is %s", directory)
        if (
            isinstance(client, CodingAgentClient)
            and job.provider.value == CodePolicyProvider.QWEN.value
        ):
            client.bind_workspace(str(directory))
            logger.info("Qwen workspace is %s", directory)

        saved_signature: tuple[tuple[str, ...], int] | None = None

        def save(bundle: PolicyBundle) -> None:
            nonlocal saved_signature
            payload = _output_payload(bundle)
            signature = (
                tuple(sorted(payload)),
                len(payload.get("check_figures") or {}),
            )
            if payload and signature != saved_signature:
                names = [
                    name
                    for name in (
                        "policy_source",
                        "fit_source",
                        "parameters",
                        "fit_report",
                        "readme",
                    )
                    if name in payload
                ]
                figures = payload.get("check_figures") or {}
                if figures:
                    names.append(f"{len(figures)} figures")
                logger.info("Saving model files: %s.", ", ".join(names))
                saved_signature = signature
            _post_output(f"{job_url}/output", token, bundle)

        if isinstance(client, (ClaudeCliClient, GrokCliClient, CodingAgentClient)):
            client.watch(save)

        def save_candidate(program: CandidateProgram) -> None:
            _post_output(
                f"{job_url}/output",
                token,
                program.bundle,
                candidate=program.index,
                held_out_error=program.held_out_error,
            )

        result = generate(
            episodes,
            client,
            job.candidate_count,
            job.horizon,
            input_types,
            output_types,
            WorkspaceFrames(directory),
            on_output=save,
            on_candidate=save_candidate,
        )
        status = (
            CodePolicyJobStatus.COMPLETED
            if result.policy_source
            else CodePolicyJobStatus.FAILED
        )
        _post_complete(
            f"{job_url}/complete",
            token,
            {
                "status": status.value,
                "error": result.error,
                "policy_source": result.policy_source,
                "fit_source": result.fit_source,
                "parameters": result.parameters,
                "fit_report": result.fit_report,
                "readme": result.readme,
                "check_figures": result.check_figures,
                "selected_candidate": result.selected_candidate,
                "candidates": [
                    candidate.model_dump() for candidate in result.candidates
                ],
                "rollouts": [
                    rollout.model_dump(mode="json") for rollout in result.rollouts
                ],
                "rollout_images": [
                    image.model_dump() for image in result.rollout_images
                ],
                "programs": [
                    {
                        **_output_payload(program.bundle),
                        "candidate": program.index,
                        "held_out_error": program.held_out_error,
                    }
                    for program in result.programs
                ],
            },
        )
        if status is CodePolicyJobStatus.FAILED:
            logger.error(
                "Code policy job %s failed: %s",
                job.id,
                result.error or "No candidate produced a policy.",
            )
            raise SystemExit(result.error or "No candidate produced a policy.")
        logger.info("Code policy job %s completed.", job.id)
    except SystemExit:
        raise
    except Exception as error:
        logger.exception("Code policy job %s failed before scoring.", job.id)
        _post_complete(
            f"{job_url}/complete",
            token,
            {
                "status": CodePolicyJobStatus.FAILED.value,
                "error": str(error),
                "candidates": [],
                "rollouts": [],
            },
        )
        raise
    finally:
        if log_streamer is not None:
            log_streamer.close()


if __name__ == "__main__":
    main()
