"""Model endpoint management and connection API for Neuracore.

This module provides functionality for connecting to deployed model endpoints,
managing local model endpoints, and handling the lifecycle of model deployments
including deployment, status monitoring, and deletion operations.
"""

import logging
from typing import Any

import requests
from neuracore_types import (
    DeploymentConfig,
    DeploymentRequest,
    EmbodimentDescription,
    GPUType,
    SynchronizedPoint,
)

from neuracore.api.core import _get_robot
from neuracore.core.auth import get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import API_URL
from neuracore.core.endpoint import (
    DirectPolicy,
    LocalServerPolicy,
    RealTimePolicy,
    RemoteServerPolicy,
)
from neuracore.core.endpoint import policy as _policy
from neuracore.core.endpoint import policy_local_server as _policy_local_server
from neuracore.core.endpoint import policy_realtime as _policy_realtime
from neuracore.core.endpoint import policy_remote_server as _policy_remote_server
from neuracore.core.get_latest_sync_point import (
    check_remote_nodes_connected as _check_remote_nodes_connected,
)
from neuracore.core.get_latest_sync_point import (
    get_latest_sync_point as _get_latest_sync_point,
)
from neuracore.core.utils.embodiment_description_utils import (
    resolve_embodiment_descriptions_with_override,
)
from neuracore.core.utils.http_errors import extract_error_detail
from neuracore.core.utils.http_session import thread_local_session

logger = logging.getLogger(__name__)


def _resolve_robot_id(
    robot_id: str | None, robot_name: str | None, instance: int
) -> str | None:
    """Resolve robot_id from explicit id or robot name.

    If both robot ID and robot name are provided, robot_id takes precedence.
    If both are omitted, the active robot is used as a fallback.
    """
    if robot_id is not None:
        if robot_name is not None:
            logger.warning(
                "Both robot_id and robot_name were provided; "
                "using robot_id and ignoring robot_name."
            )
        return robot_id
    return _get_robot(robot_name, instance).id


def policy(
    input_embodiment_description: EmbodimentDescription | None = None,
    output_embodiment_description: EmbodimentDescription | None = None,
    train_run_name: str | None = None,
    model_file: str | None = None,
    device: str | None = None,
    robot_id: str | None = None,
    robot_name: str | None = None,
    instance: int = 0,
    include_remote: bool = True,
    cache_observation_history: bool = False,
) -> DirectPolicy:
    """Launch a direct policy that runs the model in-process without any server.

    This is the fastest option with lowest latency since there's no network overhead.
    The model runs directly in your Python process.

    Args:
        input_embodiment_description: Specification of the model input data order.
        output_embodiment_description: Specification of the model output data order.
        train_run_name: Name of the training run to load the model from.
        model_file: Path to the model file to load.
        device: Torch device to run the model on (CPU or GPU, or MPS).
        robot_id: Robot ID used to select embodiments from the model archive when
            input/output embodiments are not provided. If both robot_id and
            robot_name are omitted, the active robot is used as a fallback.
        robot_name: Robot name to resolve to robot_id before model loading.
        instance: Robot instance number used with robot_name resolution.
        include_remote: Whether to merge data logged from other processes.
        cache_observation_history: If True, store recent observations on this
            policy instance and assemble a window of length ``H_obs`` on each
            single-point ``predict``.

    Returns:
        DirectPolicy object that provides direct in-process model inference.

    Raises:
        EndpointError: If the model download or initialization fails.
        ConfigError: If there is an error trying to get the current org.
    """
    if not (input_embodiment_description and output_embodiment_description):
        try:
            robot_id = _resolve_robot_id(robot_id, robot_name, instance)
        except Exception:
            raise ValueError(
                "Missing input_embodiment_description or "
                "output_embodiment_description for policy inference. "
                "Tried to load from training metadata or the model archive "
                "using robot_id/robot_name/active robot, but failed. "
                "Please provide a robot_id/robot_name or connect to "
                "a robot first."
            )

    return _policy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        train_run_name=train_run_name,
        model_file=model_file,
        device=device,
        robot_id=robot_id,
        include_remote=include_remote,
        cache_observation_history=cache_observation_history,
    )


def policy_realtime(
    input_embodiment_description: EmbodimentDescription | None = None,
    output_embodiment_description: EmbodimentDescription | None = None,
    train_run_name: str | None = None,
    model_file: str | None = None,
    device: str | None = None,
    robot_id: str | None = None,
    robot_name: str | None = None,
    instance: int = 0,
    *,
    mode: str,
    config: Any,
    control_hz: float,
    adapt_inference_delay: bool = True,
) -> RealTimePolicy:
    """Launch an in-process policy with async overlapping-chunk execution.

    Modes (mutually exclusive; required — no default):

    * ``"rtc"`` — real-time chunking (arXiv:2506.07339); diffusion/flow only.
      Pass an :class:`~neuracore.ml.utils.real_time_chunking.RTCConfig`.
    * ``"temporal_ensemble"`` — unguided predict + exponential merge. Pass a
      :class:`~neuracore.ml.utils.temporal_ensemble.TemporalEnsembleConfig`.

    Drive with ``policy.start()`` then ``policy.get_action(obs=None)`` each
    control tick (``obs=None`` uses :func:`get_latest_sync_point`).

    Args:
        input_embodiment_description: Specification of the model input data order.
        output_embodiment_description: Specification of the model output data order.
        train_run_name: Name of the training run to load the model from.
        model_file: Path to the model file to load.
        device: Torch device to run the model on (CPU or GPU, or MPS).
        robot_id: Robot ID used to select embodiments from the model archive when
            input/output embodiments are not provided. If both robot_id and
            robot_name are omitted, the active robot is used as a fallback.
        robot_name: Robot name to resolve to robot_id before model loading.
        instance: Robot instance number used with robot_name resolution.
        mode: ``"rtc"`` or ``"temporal_ensemble"``.
        config: Mode-specific configuration.
        control_hz: Rate at which ``get_action`` will be called.
        adapt_inference_delay: For RTC, track measured latency with ``d``.

    Returns:
        RealTimePolicy ready for ``start()`` / ``get_action()``.

    Raises:
        EndpointError: If the model download or initialization fails, or the
            model does not support the requested mode.
        ConfigError: If there is an error trying to get the current org.
        ValueError: If the embodiment descriptions cannot be resolved.
    """
    if not (input_embodiment_description and output_embodiment_description):
        try:
            robot_id = _resolve_robot_id(robot_id, robot_name, instance)
        except Exception:
            raise ValueError(
                "Missing input_embodiment_description or "
                "output_embodiment_description for policy inference. "
                "Tried to load from training metadata or the model archive "
                "using robot_id/robot_name/active robot, but failed. "
                "Please provide a robot_id/robot_name or connect to "
                "a robot first."
            )

    return _policy_realtime(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        train_run_name=train_run_name,
        model_file=model_file,
        device=device,
        robot_id=robot_id,
        mode=mode,
        config=config,
        control_hz=control_hz,
        adapt_inference_delay=adapt_inference_delay,
    )


def policy_local_server(
    input_embodiment_description: EmbodimentDescription | None = None,
    output_embodiment_description: EmbodimentDescription | None = None,
    train_run_name: str | None = None,
    model_file: str | None = None,
    device: str | None = None,
    port: int = 8080,
    host: str = "127.0.0.1",
    robot_id: str | None = None,
    robot_name: str | None = None,
    instance: int = 0,
    include_remote: bool = True,
    cache_observation_history: bool = False,
) -> LocalServerPolicy:
    """Launch and connect to a local server policy.

    This option provides server-like architecture while maintaining local control.

    Args:
        input_embodiment_description: Specification of the model input data order.
        output_embodiment_description: Specification of the model output data order.
        train_run_name: Name of the training run to load the model from.
        model_file: Path to the model file to load.
        device: Torch device to run the model on (CPU or GPU, or MPS).
        port: TCP port number where the local server will run.
        host: Host address to bind the server to. Defaults to localhost.
        robot_id: Robot ID used to select embodiments from the model archive when
            input/output embodiments are not provided. If both robot_id and
            robot_name are omitted, the active robot is used as a fallback.
        robot_name: Robot name to resolve to robot_id before model loading.
        instance: Robot instance number used with robot_name resolution.
        include_remote: Whether to merge data logged from other processes.
        cache_observation_history: If True, store the observation history on
            this client and POST a window of length ``H_obs``. The server does
            not store it.

    Returns:
        LocalServerPolicy object that manages a local FastAPI server.

    Raises:
        EndpointError: If the server startup or model initialization fails.
        ConfigError: If there is an error trying to get the current org.
    """
    if not (input_embodiment_description and output_embodiment_description):
        try:
            robot_id = _resolve_robot_id(robot_id, robot_name, instance)
        except Exception:
            raise ValueError(
                "Missing input_embodiment_description or "
                "output_embodiment_description for policy inference. "
                "Tried to load from training metadata or the model archive "
                "using robot_id/robot_name/active robot, but failed. "
                "Please provide a robot_id/robot_name or connect to "
                "a robot first."
            )

    return _policy_local_server(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        train_run_name=train_run_name,
        model_file=model_file,
        device=device,
        port=port,
        host=host,
        robot_id=robot_id,
        include_remote=include_remote,
        cache_observation_history=cache_observation_history,
    )


def policy_remote_server(
    endpoint_name: str | None = None,
    include_remote: bool = True,
    cache_observation_history: bool = False,
    *,
    base_url: str | None = None,
    headers: dict[str, str] | None = None,
    input_embodiment_description: EmbodimentDescription | None = None,
) -> RemoteServerPolicy:
    """Connect to a policy server that is already running.

    Pass ``endpoint_name`` to look up a deployed cloud endpoint. Pass
    ``base_url`` to connect to a server by address, for example a FastAPI
    process on another machine. Pass one of them.

    Args:
        endpoint_name: Name of the deployed endpoint to connect to.
        include_remote: whether to connect to remote nodes to gather their
            data. This is ignored if NEURACORE_CONSUME_LIVE_DATA is disabled.
        cache_observation_history: If True, store this client's observation
            history and POST a window of length ``H_obs``. ``H_obs`` comes
            from ``/model_info``. The server does not store the history.
        base_url: Server origin, for example ``http://192.168.1.10:8080``.
            A trailing slash is removed. The local FastAPI server does not
            check credentials.
        headers: Optional HTTP headers used with ``base_url``. Cloud lookup
            uses the current auth headers.
        input_embodiment_description: Optional input spec used to project
            local sync points before sending them. Cloud lookup fills this
            from the endpoint record when it is present.

    Returns:
        RemoteServerPolicy connected to the server.

    Raises:
        ValueError: If both ``endpoint_name`` and ``base_url`` are passed,
            or if neither is passed.
        EndpointError: If the endpoint connection fails due to invalid endpoint
            name, authentication issues, or network problems.
        ConfigError: If there is an error trying to get the current org.
    """
    return _policy_remote_server(
        endpoint_name,
        include_remote=include_remote,
        cache_observation_history=cache_observation_history,
        base_url=base_url,
        headers=headers,
        input_embodiment_description=input_embodiment_description,
    )


# Deployment management functions
def deploy_model(
    job_id: str,
    name: str,
    input_embodiment_description: EmbodimentDescription | None = None,
    output_embodiment_description: EmbodimentDescription | None = None,
    ttl: int | None = None,
    gpu_type: GPUType = GPUType.NVIDIA_TESLA_V100,
    robot_id: str | None = None,
    robot_name: str | None = None,
    instance: int = 0,
) -> dict:
    """Deploy a trained model to a managed endpoint.

    Takes a completed training job and deploys the resulting model to a managed
    endpoint on the Neuracore platform. The endpoint will be accessible for
    inference once deployment is complete.

    Args:
        job_id: Unique identifier of the completed training job containing
            the model to deploy.
        name: Human-readable name for the endpoint that will be created.
        input_embodiment_description: Indexed specification of the model input
            embodiment description as `dict[DataType, dict[int, str]]`.
        output_embodiment_description: Indexed specification of the model output
            embodiment description as `dict[DataType, dict[int, str]]`.
        ttl: Optional time-to-live in seconds for the endpoint. If provided,
            the endpoint will be automatically deleted after this duration.
        gpu_type: Type of GPU to use for deployment.
        robot_id: Robot ID used to select embodiments from the model archive when
            input/output embodiments are not provided. If both robot_id and
            robot_name are omitted, the active robot is used as a fallback.
        robot_name: Robot name to resolve to robot_id before model loading.
        instance: Robot instance number used with robot_name resolution.

    Returns:
        Deployment response containing endpoint details and deployment status.

    Raises:
        requests.exceptions.HTTPError: If the API request returns an error code
            due to invalid job_id, name conflicts, or server issues.
        requests.exceptions.RequestException: If there are network connectivity
            or request formatting problems.
        ValueError: If the deployment fails due to invalid parameters or
            server-side errors.
        ConfigError: If there is an error trying to get the current org
    """
    auth = get_auth()
    org_id = get_current_org()

    if not (input_embodiment_description and output_embodiment_description):
        try:
            robot_id = _resolve_robot_id(robot_id, robot_name, instance)
        except Exception:
            raise ValueError(
                "Missing input_embodiment_description or "
                "output_embodiment_description for policy inference. "
                "Tried to load from training metadata or the model archive "
                "using robot_id/robot_name/active robot, but failed. "
                "Please provide a robot_id/robot_name or connect to "
                "a robot first."
            )

    (
        resolved_input_embodiment_description,
        resolved_output_embodiment_description,
    ) = resolve_embodiment_descriptions_with_override(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        robot_id=robot_id,
        job_id=job_id,
    )

    payload = DeploymentRequest(
        training_id=job_id,
        name=name,
        ttl=ttl,
        input_embodiment_description=resolved_input_embodiment_description,
        output_embodiment_description=resolved_output_embodiment_description,
        config=DeploymentConfig(gpu_type=gpu_type),
    ).model_dump(mode="json")
    try:
        session = thread_local_session()
        # Ideally the backend would queue the deployment and return immediately
        # instead of blocking on VM provisioning. Until it does, allow a longer
        # read timeout.
        response = session.post(
            f"{API_URL}/org/{org_id}/models/deploy",
            headers=auth.get_headers(),
            json=payload,
            timeout=(5.0, 60.0),
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        detail = None
        if e.response is not None:
            detail = extract_error_detail(e.response)
            if e.response.status_code == 409:
                detail = detail or f"Endpoint with name {name} already exists"
                raise ValueError(f"Error deploying model: {detail}") from e
        raise ValueError(f"Error deploying model: {detail or e}") from e
    except Exception as e:
        raise ValueError(f"Error deploying model: {e}") from e


def get_endpoint_status(endpoint_id: str) -> str:
    """Get the current status of a deployed endpoint.

    Retrieves the operational status of an endpoint, including deployment state,
    health information, and availability for inference requests.

    Args:
        endpoint_id: Unique identifier of the endpoint to check.

    Returns:
        Status information dictionary containing the current state and
        health details of the endpoint.

    Raises:
        requests.exceptions.HTTPError: If the API request returns an error code
            due to invalid endpoint_id or access permissions.
        requests.exceptions.RequestException: If there are network connectivity
            or request formatting problems.
        ValueError: If the status check fails due to server-side errors.
        ConfigError: If there is an error trying to get the current org
    """
    auth = get_auth()
    org_id = get_current_org()
    try:
        session = thread_local_session()
        response = session.get(
            f"{API_URL}/org/{org_id}/models/endpoints/{endpoint_id}",
            headers=auth.get_headers(),
        )
        response.raise_for_status()
        return response.json()["status"]
    except Exception as e:
        raise ValueError(f"Error getting endpoint status: {e}")


def delete_endpoint(endpoint_id: str) -> None:
    """Delete a deployed endpoint and free its resources.

    Permanently removes an endpoint from the Neuracore platform, stopping
    all inference capabilities and releasing associated computing resources.
    This operation cannot be undone.

    Args:
        endpoint_id: Unique identifier of the endpoint to delete.

    Raises:
        requests.exceptions.HTTPError: If the API request returns an error code
            due to invalid endpoint_id, insufficient permissions, or if the
            endpoint is currently in use.
        requests.exceptions.RequestException: If there are network connectivity
            or request formatting problems.
        ValueError: If the deletion fails due to server-side errors or
            endpoint dependencies.
        ConfigError: If there is an error trying to get the current org
    """
    auth = get_auth()
    org_id = get_current_org()
    try:
        session = thread_local_session()
        # Ideally the backend would queue the teardown and return immediately
        # instead of blocking on VM deletion. Until it does, allow a longer
        # read timeout.
        response = session.delete(
            f"{API_URL}/org/{org_id}/models/endpoints/{endpoint_id}",
            headers=auth.get_headers(),
            timeout=(5.0, 60.0),
        )
        response.raise_for_status()
    except Exception as e:
        raise ValueError(f"Error deleting endpoint: {e}")


def get_latest_sync_point(
    robot_name: str | None = None, instance: int = 0, include_remote: bool = True
) -> SynchronizedPoint:
    """Creates a sync point from gathering data logged by a robot.

    Note after instantiation it can take time before data is available from
    all remote nodes as it sets up all the necessary connections. to get this
    started sooner and to check the progress call `check_remote_nodes_connected`

    Args:
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        include_remote: whether to connect to remote nodes to gather their
            data. This is ignored if NEURACORE_CONSUME_LIVE_DATA is disabled.

    Returns:
        The SynchronizedPoint consisting of the latest data recorded for each of the
            sensors

    Raises:
        RobotError: If the robot is not initialized.
    """
    return _get_latest_sync_point(
        robot=_get_robot(robot_name, instance), include_remote=include_remote
    )


def check_remote_nodes_connected(
    num_remote_nodes: int = 0, robot_name: str | None = None, instance: int = 0
) -> bool:
    """Checks if the required remote nodes are connected to the robot.

    Args:
        num_remote_nodes: The number of remote nodes that are expected to connect
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot

    Returns:
        True if all remote nodes are connected, False otherwise

    Raises:
        RobotError: If the robot is not initialized.
    """
    return _check_remote_nodes_connected(
        robot=_get_robot(robot_name, instance), num_remote_nodes=num_remote_nodes
    )
