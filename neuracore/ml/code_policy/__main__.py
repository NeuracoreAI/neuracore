"""Worker entry: download the dataset, write a policy, upload the rollouts."""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request

from neuracore_types import CodePolicyEpisodes, CodePolicyJob, CodePolicyJobStatus

from neuracore.ml.code_policy.clients import (
    CLI_BRIDGE_HEADER,
    NGROK_SKIP_HEADER,
    ClaudeCliClient,
    CodingAgentClient,
    ModelClient,
)
from neuracore.ml.code_policy.generate import generate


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
    api_url = os.environ["NEURACORE_API_URL"].rstrip("/")
    api_key = os.environ["NEURACORE_API_KEY"]
    token = _access_token(api_url, api_key)
    model_key = os.environ.get("CODE_POLICY_API_KEY", "")
    bridge_url = os.environ.get("CODE_POLICY_CLI_URL", "")
    bridge_token = os.environ.get("CODE_POLICY_CLI_TOKEN", "")
    job_url = f"{api_url}/org/{args.org_id}/code-policies/jobs/{args.job_id}"
    job = CodePolicyJob.model_validate(_request("GET", job_url, token))
    episodes = CodePolicyEpisodes.model_validate(
        _request("GET", f"{job_url}/episodes", token)
    )
    client: ModelClient
    if model_key:
        client = CodingAgentClient(job.provider, job.model, model_key)
    elif job.provider.value == "anthropic":
        client = ClaudeCliClient(job.model, bridge_url, bridge_token)
    else:
        raise RuntimeError("OpenAI needs an API key. The Claude CLI is Anthropic only.")
    try:
        result = generate(
            episodes,
            client,
            job.candidate_count,
            job.horizon,
            [data_type.value for data_type in job.input_data_types],
            [data_type.value for data_type in job.output_data_types],
        )
    except Exception as error:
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
            "selected_candidate": result.selected_candidate,
            "candidates": [candidate.model_dump() for candidate in result.candidates],
            "rollouts": [
                rollout.model_dump(mode="json") for rollout in result.rollouts
            ],
        },
    )
    if status is CodePolicyJobStatus.FAILED:
        raise SystemExit(result.error or "No candidate produced a policy.")


if __name__ == "__main__":
    main()
