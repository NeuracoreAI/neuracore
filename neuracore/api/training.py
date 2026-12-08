"""Training job management utilities.

This module provides functions for starting and monitoring training jobs,
including algorithm discovery, dataset resolution, and job status tracking.
"""

import concurrent.futures
import sys
from pathlib import Path
from typing import Any, cast

import requests
from neuracore_types import (
    CrossEmbodimentDescription,
    GPUType,
    SynchronizationDetails,
    TrainingCheckpoint,
    TrainingJobRequest,
)

from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.utils.download import download_with_progress
from neuracore.core.utils.embodiment_description_utils import (
    merge_cross_embodiment_description,
)
from neuracore.core.utils.http_errors import extract_error_detail
from neuracore.core.utils.http_session import thread_local_session
from neuracore.core.utils.training_input_args_validation import (
    _get_data_types_for_algorithms,
    get_algorithm_id,
    validate_training_params,
)

from ..core.auth import get_auth
from ..core.const import API_URL
from ..core.data.dataset import Dataset

# Default VM disk when the caller does not override (matches frontend default).
DEFAULT_DISK_SIZE_GB = 2000


def _resolve_next_name(base_name: str, existing_names: set[str]) -> str:
    """Return the next available name, optionally with _1, _2, ... suffix.

    If base_name is not in use, return it. Otherwise return base_name_N
    for the smallest N >= 1 such that base_name_N is not in existing_names.
    "In use" means exact match or names of the form base_name_<integer>.

    Args:
        base_name: Desired base name.
        existing_names: Set of names already in use.

    Returns:
        base_name or base_name_N for the next free N.
    """
    taken = {
        name
        for name in existing_names
        if name == base_name
        or (name.startswith(base_name + "_") and name[len(base_name) + 1 :].isdigit())
    }
    if base_name not in taken:
        return base_name
    suffix = 1
    while f"{base_name}_{suffix}" in taken:
        suffix += 1
    return f"{base_name}_{suffix}"


def _get_algorithms() -> list[dict]:
    """Retrieve all available algorithms from the API."""
    auth = get_auth()
    org_id = get_current_org()

    def fetch_algorithms(shared: bool) -> list[dict]:
        session = thread_local_session()
        response = session.get(
            f"{API_URL}/org/{org_id}/algorithms",
            headers=auth.get_headers(),
            params={"shared": shared},
        )
        response.raise_for_status()
        return response.json()

    with concurrent.futures.ThreadPoolExecutor() as executor:
        org_algorithms, shared_algorithms = executor.map(
            fetch_algorithms, (False, True)
        )
    return org_algorithms + shared_algorithms


def get_algorithm(algorithm_id: str) -> dict:
    """Retrieve a single algorithm by ID from the API."""
    auth = get_auth()
    org_id = get_current_org()
    session = thread_local_session()
    response = session.get(
        f"{API_URL}/org/{org_id}/algorithms/{algorithm_id}",
        headers=auth.get_headers(),
    )
    response.raise_for_status()
    return response.json()


# Test-scale variants of the large vision language models fit on any GPU. They
# exist to keep integration tests cheap, so the hardware a full-size model needs
# does not apply to them.
_SMALL_MODEL_CONFIG_MARKERS: frozenset[tuple[str, Any]] = frozenset({
    ("paligemma_variant", "gemma_tiny"),
    ("action_expert_variant", "gemma_tiny"),
    ("use_tiny_vlm", True),
})


def _is_small_model(algorithm_config: dict[str, Any]) -> bool:
    """Check whether a config selects a test-scale variant of a large model."""
    return any(
        algorithm_config.get(key) == value for key, value in _SMALL_MODEL_CONFIG_MARKERS
    )


def _validate_gpu_to_algorithm(
    gpu: GPUType,
    algorithm_name: str,
    algorithm_jsons: list[dict],
    algorithm_config: dict[str, Any],
) -> None:
    """Validate that an algorithm supports the selected GPU."""
    if _is_small_model(algorithm_config):
        return

    supported_gpus: set[GPUType] = set()
    for algorithm in algorithm_jsons:
        if algorithm.get("name") == algorithm_name:
            supported_gpus = {
                GPUType(value) for value in algorithm.get("supported_gpus", [])
            }
            break

    if not supported_gpus:
        raise ValueError(
            f"Algorithm {algorithm_name} does not declare any supported GPUs."
        )
    if gpu not in supported_gpus:
        valid_gpus = ", ".join(sorted(supported.value for supported in supported_gpus))
        raise ValueError(
            f"GPU {gpu.value} is not supported by algorithm {algorithm_name}. "
            f"Supported GPUs: {valid_gpus}."
        )


def start_training_run(
    name: str,
    dataset_name: str,
    algorithm_name: str,
    algorithm_config: dict[str, Any],
    gpu_type: str,
    num_gpus: int,
    frequency: int,
    input_cross_embodiment_description: CrossEmbodimentDescription | None = None,
    output_cross_embodiment_description: CrossEmbodimentDescription | None = None,
    max_delay_s: float = sys.float_info.max,
    allow_duplicates: bool = True,
    trim_no_movement_at_start_threshold: float | None = None,
    name_auto_increment: bool = False,
    disk_size_gb: int = DEFAULT_DISK_SIZE_GB,
    resume_from_job_id: str | None = None,
    wait_for_gpu: bool = True,
) -> dict:
    """Start a new training run on the cloud.

    Args:
        name: Name of the training run
        dataset_name: Name of the dataset to use for training
        algorithm_name: Name of the algorithm to use for training
        algorithm_config: Configuration parameters for the algorithm
        gpu_type: Type of GPU to use for training (e.g., "A100", "V100")
        num_gpus: Number of GPUs to use for training
        frequency: Frequency to sync training data to (in Hz)
        input_cross_embodiment_description: Input cross-embodiment description.
        output_cross_embodiment_description: Output cross-embodiment description.
        max_delay_s: Maximum allowable delay for data synchronization (in seconds)
        allow_duplicates: Whether to allow duplicate data during synchronization
        trim_no_movement_at_start_threshold: If set, drop frames at the start of
            each episode while every joint position stays within this threshold
            of its value in the first frame. None keeps every frame.
        name_auto_increment: If True and a job with this name already exists, use
            name_1, name_2, ... instead of failing or duplicating the name.
        disk_size_gb: Disk size in GB for the training VM (default: 2000).
            Must be at least the backend estimate for the selected modalities.
        resume_from_job_id: ID of a training job whose latest checkpoint this run
            continues from. The algorithm, data types, number of data slots per
            data type and output prediction horizon must match that job, and
            ``algorithm_config["epochs"]`` must exceed the epoch it reached.
        wait_for_gpu: If True, queue the job even when no GPUs are free and keep
            retrying provisioning until capacity is available.

    Returns:
        dict: Training job data including job ID and status

    Raises:
        ValueError: If dataset or algorithm is not found
        requests.exceptions.HTTPError: If the API request fails
        requests.exceptions.RequestException: If there is a network problem
                ConfigError: If there is an error trying to get the current org
    """
    if name_auto_increment:
        jobs = get_training_jobs()
        existing_names = {j["name"] for j in jobs if isinstance(j.get("name"), str)}
        name = _resolve_next_name(name, existing_names)

    dataset = cast(Dataset, Dataset.get_by_name(dataset_name))
    dataset_id = dataset.id

    # Get algorithm id
    algorithm_jsons = _get_algorithms()
    algorithm_id = get_algorithm_id(algorithm_name, algorithm_jsons)
    supported_input_data_types, supported_output_data_types = (
        _get_data_types_for_algorithms(
            algorithm_name=algorithm_name,
            algorithm_jsons=algorithm_jsons,
        )
    )

    _validate_gpu_to_algorithm(
        GPUType(gpu_type),
        algorithm_name,
        algorithm_jsons,
        algorithm_config,
    )

    # Validate that the machine disk is large enough for training workloads.
    auth = get_auth()
    org_id = get_current_org()
    session = thread_local_session()
    estimate_response = session.post(
        f"{API_URL}/org/{org_id}/training/estimate-disk",
        headers=auth.get_headers(),
        json={
            "dataset_id": dataset_id,
            "algorithm_id": algorithm_id,
            "input_cross_embodiment_description": (input_cross_embodiment_description),
            "output_cross_embodiment_description": (
                output_cross_embodiment_description
            ),
            "epochs": (
                algorithm_config["epochs"]
                if isinstance(algorithm_config.get("epochs"), int)
                and algorithm_config["epochs"] > 0
                else None
            ),
            "resume_from_job_id": resume_from_job_id,
        },
    )
    estimate_response.raise_for_status()
    min_disk_size_gb = int(estimate_response.json()["disk_size_gb"])
    if disk_size_gb < min_disk_size_gb:
        raise ValueError(
            f"Estimated minimum disk for this training job is "
            f"{min_disk_size_gb} GB, but selected VM disk is "
            f"{disk_size_gb} GB. Please increase disk_size_gb."
        )

    validate_training_params(
        dataset,
        dataset_name,
        algorithm_name,
        input_cross_embodiment_description or {},
        output_cross_embodiment_description or {},
        supported_input_data_types,
        supported_output_data_types,
    )

    data = TrainingJobRequest(
        dataset_id=dataset_id,
        name=name,
        algorithm_id=algorithm_id,
        algorithm_config=algorithm_config,
        gpu_type=GPUType(gpu_type),
        num_gpus=num_gpus,
        disk_size_gb=disk_size_gb,
        synchronization_details=SynchronizationDetails(
            frequency=frequency,
            max_delay_s=max_delay_s,
            allow_duplicates=allow_duplicates,
            trim_no_movement_at_start_threshold=trim_no_movement_at_start_threshold,
            cross_embodiment_union=merge_cross_embodiment_description(
                input_cross_embodiment_description, output_cross_embodiment_description
            ),
        ),
        input_cross_embodiment_description=input_cross_embodiment_description,
        output_cross_embodiment_description=output_cross_embodiment_description,
        resume_from_job_id=resume_from_job_id,
        wait_for_gpu=wait_for_gpu,
    )

    # Ideally the backend would queue the job and return immediately instead of
    # blocking on VM provisioning. Until it does, allow a longer read timeout.
    response = session.post(
        f"{API_URL}/org/{org_id}/training/jobs",
        headers=auth.get_headers(),
        json=data.model_dump(mode="json"),
        timeout=(5.0, 60.0),
    )

    response.raise_for_status()

    job_data = response.json()
    return job_data


def resume_training_run(job_id: str, additional_epochs: int) -> dict:
    """Start a new training run that continues a job from its latest checkpoint.

    The job itself is left as it is.

    Args:
        job_id: The ID of the training job
        additional_epochs: The number of epochs to train after the checkpoint

    Returns:
        dict: The new run's training job data, including its own job ID

    Raises:
        ValueError: If the request cannot reach the backend or the backend
            responds with an error status. The message carries the error
            detail reported by the backend when one is available.
    """
    auth = get_auth()
    org_id = get_current_org()
    try:
        session = thread_local_session()
        # Blocks on VM provisioning, as start_training_run does.
        response = session.post(
            f"{API_URL}/org/{org_id}/training/jobs/{job_id}/resume/{additional_epochs}",
            headers=auth.get_headers(),
            timeout=(5.0, 60.0),
        )
    except Exception as e:
        raise ValueError(f"Error resuming job {job_id}: {e}") from e
    if not response.ok:
        detail = extract_error_detail(response)
        error_message = detail or f"{response.status_code} {response.reason}"
        raise ValueError(f"Error resuming job {job_id}: {error_message}")
    return response.json()


def get_training_jobs() -> list[dict]:
    """List all training jobs for the current organization.

    Returns:
        List of training job dicts (id, name, status, etc.).

    Raises:
        requests.exceptions.HTTPError: If the API request fails.
        ConfigError: If there is an error trying to get the current org.
    """
    auth = get_auth()
    org_id = get_current_org()
    session = thread_local_session()
    response = session.get(
        f"{API_URL}/org/{org_id}/training/jobs",
        headers=auth.get_headers(),
    )
    response.raise_for_status()
    return response.json()


def get_training_job_data(job_id: str) -> dict:
    """Retrieve complete data for a training job.

    Args:
        job_id: The ID of the training job

    Returns:
        dict: Complete job data including status, configuration, and metadata

    Raises:
        ValueError: If the job is not found
        requests.exceptions.HTTPError: If the API request returns an error status
        requests.exceptions.RequestException: If there is a network problem
        ConfigError: If there is an error trying to get the current org
    """
    auth = get_auth()
    org_id = get_current_org()
    session = thread_local_session()
    try:
        response = session.get(
            f"{API_URL}/org/{org_id}/training/jobs/{job_id}",
            headers=auth.get_headers(),
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            raise ValueError("Job not found") from e
        raise


def get_training_job_status(job_id: str) -> str:
    """Get the current status of a training job.

    Args:
        job_id: The ID of the training job

    Returns:
        str: Current status of the training job (e.g., "running", "completed", "failed")

    Raises:
        ValueError: If the job is not found
        requests.exceptions.HTTPError: If the API request returns an error status
        requests.exceptions.RequestException: If there is a network problem
    """
    try:
        job_data = get_training_job_data(job_id)
        return job_data["status"]
    except (ValueError, requests.exceptions.RequestException):
        raise
    except Exception as e:
        raise ValueError(f"Error accessing job: {e}")


def get_training_job_logs(
    job_id: str, max_entries: int = 100, severity_filter: str | None = None
) -> dict:
    """Retrieve logs for a training job from neuracore backend.

    Args:
        job_id: The ID of the training job.
        max_entries: Maximum number of log entries to return.
        severity_filter: Optional log severity filter (for example: "ERROR").

    Returns:
        dict: Cloud compute logs payload.

    Raises:
        ValueError: If logs cannot be retrieved.
        requests.exceptions.HTTPError: If the API request returns an error code.
        requests.exceptions.RequestException: If there is a problem with the request.
        ConfigError: If there is an error trying to get the current org.
    """
    auth = get_auth()
    org_id = get_current_org()
    params: dict[str, str | int] = {"max_entries": max_entries}
    if severity_filter is not None:
        params["severity_filter"] = severity_filter

    try:
        session = thread_local_session()
        response = session.get(
            f"{API_URL}/org/{org_id}/training/jobs/{job_id}/logs",
            headers=auth.get_headers(),
            params=params,
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        raise ValueError(f"Error getting training job logs: {e}")


def cancel_training_job(job_id: str) -> None:
    """Cancel a training job without deleting it.

    Args:
        job_id: The ID of the training job to cancel

    Raises:
        ValueError: If there is an error cancelling the job
        requests.exceptions.HTTPError: If the API request returns an error code
        requests.exceptions.RequestException: If there is a problem with the request
        ConfigError: If there is an error trying to get the current org
    """
    auth = get_auth()
    org_id = get_current_org()
    try:
        session = thread_local_session()
        # Blocks on VM teardown, so allow a longer read timeout.
        response = session.post(
            f"{API_URL}/org/{org_id}/training/jobs/{job_id}",
            headers=auth.get_headers(),
            timeout=(5.0, 60.0),
        )
        response.raise_for_status()
    except Exception as e:
        raise ValueError(f"Error cancelling training job: {e}")


def delete_training_job(job_id: str, org_id: str | None = None) -> None:
    """Delete a training job and free its resources.

    Args:
        job_id: The ID of the training job to delete
        org_id: Optional organization ID. Defaults to the current organization.

    Raises:
        ValueError: If there is an error deleting the job
        requests.exceptions.HTTPError: If the API request returns an error code
        requests.exceptions.RequestException: If there is a problem with the request
        ConfigError: If there is an error trying to get the current org
    """
    auth = get_auth()
    resolved_org_id = org_id or get_current_org()
    try:
        session = thread_local_session()
        # Blocks on VM teardown, so allow a longer read timeout.
        response = session.delete(
            f"{API_URL}/org/{resolved_org_id}/training/jobs/{job_id}",
            headers=auth.get_headers(),
            timeout=(5.0, 60.0),
        )
        response.raise_for_status()
    except Exception as e:
        raise ValueError(f"Error deleting training job: {e}")


def list_training_checkpoints(job_id: str) -> list[TrainingCheckpoint]:
    """List the checkpoints available for download from a training job.

    Args:
        job_id: The ID of the training job

    Returns:
        list[TrainingCheckpoint]: The job's checkpoints sorted by ascending
            epoch. Empty if the job has not saved any checkpoints yet.

    Raises:
        ValueError: If the job is not found
        requests.exceptions.HTTPError: If the API request returns an error status
        requests.exceptions.RequestException: If there is a network problem
        ConfigError: If there is an error trying to get the current org
    """
    auth = get_auth()
    org_id = get_current_org()
    session = thread_local_session()
    try:
        response = session.get(
            f"{API_URL}/org/{org_id}/training/jobs/{job_id}/list_checkpoints",
            headers=auth.get_headers(),
        )
        response.raise_for_status()
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            raise ValueError("Job not found") from e
        raise
    return [TrainingCheckpoint.model_validate(item) for item in response.json()]


def download_training_checkpoint(
    job_id: str,
    epoch: int | None = None,
    output_dir: str | Path = ".",
    overwrite: bool = False,
) -> Path:
    """Download a checkpoint saved by a training job.

    Args:
        job_id: The ID of the training job
        epoch: The epoch of the checkpoint to download. Defaults to the
            latest checkpoint.
        output_dir: Directory to save the checkpoint into. Created if missing.
        overwrite: Whether to replace an existing file at the destination.

    Returns:
        Path: Path to the downloaded checkpoint file.

    Raises:
        ValueError: If the job is not found, has no checkpoint for the
            requested epoch, or the download cannot be authorised
        FileExistsError: If the destination file exists and ``overwrite`` is
            False
        requests.exceptions.HTTPError: If the API request returns an error status
        requests.exceptions.RequestException: If there is a network problem
        ConfigError: If there is an error trying to get the current org
    """
    checkpoints = list_training_checkpoints(job_id)
    if not checkpoints:
        raise ValueError(
            "Training job has no checkpoints yet. "
            "The job may still be starting, or training has not reached a save step. "
            "Wait until a checkpoint is saved, then retry the download."
        )
    if epoch is None:
        checkpoint = checkpoints[-1]
    else:
        matching = [c for c in checkpoints if c.epoch == epoch]
        if not matching:
            available = ", ".join(str(c.epoch) for c in checkpoints)
            raise ValueError(
                f"No checkpoint for epoch {epoch}. Available epochs: {available}. "
            )
        checkpoint = matching[0]

    destination = Path(output_dir) / checkpoint.name
    if destination.exists() and not overwrite:
        raise FileExistsError(f"{destination} already exists")

    auth = get_auth()
    org_id = get_current_org()
    session = thread_local_session()
    response = session.get(
        f"{API_URL}/org/{org_id}/training/jobs/{job_id}/checkpoint_url/"
        f"{checkpoint.name}",
        headers=auth.get_headers(),
    )
    if response.status_code == 402:
        raise ValueError(
            "Cannot download checkpoint: "
            f"{extract_error_detail(response) or 'egress limit exceeded'}. "
            "The organization may have reached its data-transfer allowance. "
            "See Data Transfer under Usage This Month on the organization page, "
            "then retry the download."
        )
    if response.status_code == 404:
        raise ValueError(
            f"Checkpoint {checkpoint.name} is no longer available. "
            "List the job's checkpoints for available checkpoints."
        )
    response.raise_for_status()

    destination.parent.mkdir(parents=True, exist_ok=True)
    return download_with_progress(
        response.json()["url"], f"Downloading {checkpoint.name}", destination
    )
