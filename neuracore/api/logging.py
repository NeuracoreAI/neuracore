"""Robot data logging utilities.

This module provides functions for logging various types of robot sensor data
including joint positions, camera images, point clouds, and custom data streams.
All logging functions support optional robot identification and timestamping.
"""

import json
import logging
from dataclasses import dataclass
from itertools import islice
from warnings import filterwarnings, warn

import numpy as np
from neuracore_types import (
    CameraData,
    Custom1DData,
    DataType,
    DepthCameraData,
    DoneData,
    EndEffectorPoseData,
    JointData,
    LanguageData,
    ParallelGripperOpenAmountData,
    PointCloudData,
    PoseData,
    RGBCameraData,
)
from neuracore_types.utils import validate_safe_name

from neuracore.api.core import _get_robot
from neuracore.core.robot import Robot
from neuracore.core.streaming.data_stream import (
    DepthDataStream,
    JointDataStream,
    JsonDataStream,
    PointCloudDataStream,
    RGBDataStream,
    VideoDataStream,
)
from neuracore.core.streaming.p2p.provider.global_live_data_enabled import (
    get_provide_live_data_enabled_manager,
)
from neuracore.core.streaming.p2p.stream_manager_orchestrator import (
    StreamManagerOrchestrator,
)
from neuracore.core.utils.timestamp_utils import resolve_timestamp_us
from neuracore.core.video_encoding import Codec
from neuracore.data_daemon.bridge import notify_daemon_config_changed
from neuracore.data_daemon.video_codec import set_active_profile_video_codec

logger = logging.getLogger(__name__)

CAMERA_CALIBRATION_ATOL = 1e-4


class ExperimentalPointCloudWarning(UserWarning):
    """Warning for experimental point cloud features."""

    pass


filterwarnings("once", category=ExperimentalPointCloudWarning)


@dataclass(frozen=True)
class JointStreamBinding:
    """Resolved per-joint stream metadata and stream instance."""

    stream_id: str
    storage_name: str
    stream: JointDataStream


_JOINT_SAMPLE_SIZE = 8
# Sensor name the episode done flag is stored under.
_DONE_STREAM_NAME = "done"


def _smoke_validate_joint_values(joint_data: dict[str, float]) -> None:
    """Smoke-test that a sample of joint values are floats.

    Only test a fixed number of joints to avoid the cost scaling with the number
    of joints.

    Args:
        joint_data: The joint frame being logged (non-empty).

    Raises:
        ValueError: If a sampled value is not a float.
    """
    head = list(islice(joint_data.items(), _JOINT_SAMPLE_SIZE))
    tail = list(islice(reversed(joint_data.items()), _JOINT_SAMPLE_SIZE))
    for joint_name, joint_value in head:
        if not isinstance(joint_value, float):
            raise ValueError(f"Joint data must be floats. {joint_name} is not a float.")
    for joint_name, joint_value in tail:
        if not isinstance(joint_value, float):
            raise ValueError(f"Joint data must be floats. {joint_name} is not a float.")


@dataclass(frozen=True)
class ResolvedJointGroup:
    r"""Per-(robot, data_type) resolution of a joint frame, reused across frames.

    Attributes:
        joint_names: The frame's joint names in order (``tuple(joint_data)``).
        bindings: The frame's bindings in order (``list(JointStreamBinding)``).
        joined_names: ``\0``-joined storage names for the batched
            ``log_joints`` call.
    """

    joint_names: tuple[str, ...]
    bindings: list[JointStreamBinding]
    joined_names: str


def _resolve_joint_group(
    robot: Robot,
    data_type: DataType,
    joint_names: tuple[str, ...],
    bindings_for_type: dict[str, JointStreamBinding],
) -> ResolvedJointGroup:
    """Return the cached resolution for ``joint_names``, rebuilding if it changed.

    Keyed on the joint names alone, so the resolution survives a recording
    boundary.

    Args:
        robot: Robot instance.
        data_type: Joint data type being logged.
        joint_names: The frame's joint names in order (``tuple(joint_data)``).
        bindings_for_type: The robot's per-joint binding cache for this type.

    Returns:
        The resolved, cached group for this frame.
    """
    cached = robot._joint_group_cache.get(data_type)
    if cached is not None and cached.joint_names == joint_names:
        return cached

    bindings: list[JointStreamBinding] = []
    for joint_name in joint_names:
        binding = bindings_for_type.get(joint_name)
        if binding is None:
            binding = _get_or_create_joint_stream(data_type, joint_name, robot)
            bindings_for_type[joint_name] = binding
        bindings.append(binding)

    group = ResolvedJointGroup(
        joint_names=joint_names,
        bindings=bindings,
        joined_names="\0".join(binding.storage_name for binding in bindings),
    )
    robot._joint_group_cache[data_type] = group
    return group


def _publish_json_to_p2p(
    robot: Robot,
    str_id: str,
    data_type: DataType,
    data: (
        JointData
        | Custom1DData
        | PoseData
        | EndEffectorPoseData
        | ParallelGripperOpenAmountData
        | LanguageData
        | PointCloudData
        | DoneData
    ),
) -> None:
    """Publish JSON data to P2P streaming.

    Args:
        robot: Robot instance
        str_id: Stream identifier
        data_type: Type of data being published
        data: Data to publish
    """
    # Live data needs the server's id; until the robot is registered, none.
    if not robot.is_registered:
        return
    if get_provide_live_data_enabled_manager().is_disabled() or robot.instance is None:
        return
    StreamManagerOrchestrator().get_provider_manager(
        robot.id, robot.instance
    ).get_json_source(str_id, data_type, sensor_key=str_id).publish(
        data.model_dump(mode="json")
    )


def _record_json_to_daemon(
    robot: Robot,
    data_type: DataType,
    storage_name: str,
    data: (
        JointData
        | Custom1DData
        | PoseData
        | EndEffectorPoseData
        | ParallelGripperOpenAmountData
        | LanguageData
        | PointCloudData
        | DoneData
    ),
    timestamp_us: int,
) -> None:
    """Forward one JSON sample to the daemon's recording pipeline.

    The generic counterpart to :func:`_publish_json_to_p2p`: where that feeds
    live consumers, this persists the sample into the active recording. Every
    non-joint, non-video data type shares this single path — the daemon's
    ``log_json`` entry point is datatype-agnostic, so adding a new JSON type
    needs no daemon-side change.

    Args:
        robot: Robot instance owning the daemon recording context.
        data_type: Wire label for the sample's trace.
        storage_name: Sensor name the trace is stored under.
        data: Data object to serialize and persist.
        timestamp_us: Capture time in microseconds.
    """
    payload = json.dumps(data.model_dump(mode="json")).encode("utf-8")
    robot._get_daemon_recording_context().log_json(
        data_type.value, storage_name, payload, timestamp_us
    )


def _publish_video_to_p2p(
    robot: Robot,
    name: str,
    camera_type: DataType,
    camera_data_without_frame: CameraData,
    image: np.ndarray,
) -> None:
    """Publish video frame to P2P streaming.

    Args:
        robot: Robot instance
        name: Camera name
        camera_type: Type of camera (RGB or DEPTH)
        camera_data_without_frame: Camera metadata
        image: Frame data
    """
    # Live data needs the server's id; until the robot is registered, none.
    if not robot.is_registered:
        return
    if get_provide_live_data_enabled_manager().is_disabled() or robot.instance is None:
        return
    StreamManagerOrchestrator().get_provider_manager(
        robot.id, robot.instance
    ).get_video_source(name, camera_type, f"{name}_{camera_type}").add_frame(
        camera_data_without_frame, frame=image
    )


def _get_or_create_joint_stream(
    data_type: DataType,
    name: str,
    robot: Robot,
) -> JointStreamBinding:
    """Return the stream id, storage name, and JointDataStream for one joint."""
    storage_name = validate_safe_name(name)
    str_id = f"{data_type.value}:{name}"
    joint_stream = robot.get_data_stream(str_id)
    if joint_stream is None:
        joint_stream = JointDataStream(data_type=data_type, data_type_name=storage_name)
        robot.add_data_stream(str_id, joint_stream)
    assert isinstance(
        joint_stream, JointDataStream
    ), "Expected stream to be instance of JointDataStream"
    return JointStreamBinding(
        stream_id=str_id,
        storage_name=storage_name,
        stream=joint_stream,
    )


def _log_group_of_joint_data(
    data_type: DataType,
    joint_data: dict[str, float],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint data for a robot.

    Args:
        data_type: Type of joint data (e.g. DataType.JOINT_POSITIONS)
        joint_data: Dictionary mapping joint names to joint data values
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If joint_data is not a dictionary of floats
    """
    timestamp_us = resolve_timestamp_us(timestamp)
    if not isinstance(joint_data, dict):
        raise ValueError("Joint data must be a dictionary of floats")
    if dry_run:
        for key, value in joint_data.items():
            if not isinstance(value, float):
                raise ValueError(f"Joint data must be floats. {key} is not a float.")
        return
    if not joint_data:
        return

    _smoke_validate_joint_values(joint_data)

    robot = _get_robot(robot_name, instance)

    binding_cache = robot._joint_stream_bindings
    bindings_for_type = binding_cache.get(data_type)
    if bindings_for_type is None:
        bindings_for_type = {}
        binding_cache[data_type] = bindings_for_type
    live_data_disabled = get_provide_live_data_enabled_manager().is_disabled()
    robot_id = robot.id if robot.is_registered else None
    robot_instance = robot.instance
    live_data_orchestrator = (
        None
        if live_data_disabled or robot_id is None or robot_instance is None
        else StreamManagerOrchestrator()
    )

    group = _resolve_joint_group(
        robot,
        data_type,
        tuple(joint_data),
        bindings_for_type,
    )
    recording_epoch = robot._recording_epoch()

    if live_data_orchestrator is None:
        native_values = list(joint_data.values())
        for binding, joint_value in zip(group.bindings, native_values):
            binding.stream.record_scalar(timestamp_us, joint_value, recording_epoch)
        robot._get_daemon_recording_context().log_joints(
            data_type.value, timestamp_us, group.joined_names, native_values
        )
        return

    native_values = []

    for joint_value, binding in zip(joint_data.values(), group.bindings):
        if robot_id is not None and robot_instance is not None:
            # A live consumer needs the materialised sample now, so build it and
            # publish it; the stream keeps it as its latest data.
            data = JointData(timestamp_us=timestamp_us, value=joint_value)
            binding.stream.log(data=data, recording_epoch=recording_epoch)
            live_data_orchestrator.get_provider_manager(
                robot_id, robot_instance
            ).get_json_source(
                binding.stream_id, data_type, sensor_key=binding.stream_id
            ).publish(
                data.model_dump(mode="json")
            )
        else:
            # No live consumer: stash the raw scalar and defer building the
            # JointData to get_latest_data(), keeping the per-joint hot path
            # allocation-free (see JointDataStream).
            binding.stream.record_scalar(timestamp_us, joint_value, recording_epoch)

        native_values.append(joint_value)

    if native_values:
        robot._get_daemon_recording_context().log_joints(
            data_type.value, timestamp_us, group.joined_names, native_values
        )


def _validate_extrinsics_intrinsics(
    extrinsics: np.ndarray | None, intrinsics: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate and convert camera extrinsics and intrinsics matrices.

    Args:
        extrinsics: Optional extrinsics matrix as numpy array
        intrinsics: Optional intrinsics matrix as numpy array

    Returns:
        Tuple of validated (extrinsics, intrinsics) matrices as float32

    Raises:
        ValueError: If a matrix has the wrong shape, holds a non-finite value,
            or is not a valid pose or pinhole matrix
    """
    if extrinsics is not None:
        if not isinstance(extrinsics, np.ndarray) or extrinsics.shape != (4, 4):
            raise ValueError("Extrinsics must be a numpy array of shape (4, 4)")
        extrinsics = _require_finite_matrix(extrinsics, "Extrinsics")
        if not np.allclose(
            extrinsics[3], [0.0, 0.0, 0.0, 1.0], atol=CAMERA_CALIBRATION_ATOL
        ):
            raise ValueError("Extrinsics bottom row must be [0, 0, 0, 1]")
        rotation = extrinsics[:3, :3]
        if (
            not np.allclose(
                rotation.T @ rotation, np.eye(3), atol=CAMERA_CALIBRATION_ATOL
            )
            or np.linalg.det(rotation) <= 0
        ):
            raise ValueError(
                "Extrinsics rotation must be orthonormal with determinant +1"
            )
    if intrinsics is not None:
        if not isinstance(intrinsics, np.ndarray) or intrinsics.shape != (3, 3):
            raise ValueError("Intrinsics must be a numpy array of shape (3, 3)")
        intrinsics = _require_finite_matrix(intrinsics, "Intrinsics")
        if not np.allclose(
            intrinsics[2], [0.0, 0.0, 1.0], atol=CAMERA_CALIBRATION_ATOL
        ):
            raise ValueError("Intrinsics bottom row must be [0, 0, 1]")
        if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
            raise ValueError("Intrinsics focal lengths fx and fy must be positive")
    return extrinsics, intrinsics


def _require_finite_matrix(matrix: np.ndarray, label: str) -> np.ndarray:
    """Return the matrix as float32, raising if any value is NaN or infinite."""
    matrix_float32 = matrix.astype(np.float32)
    if not np.all(np.isfinite(matrix_float32)):
        raise ValueError(f"{label} must hold only finite values")
    return matrix_float32


def _flatten_matrix(matrix: np.ndarray | None) -> list[float] | None:
    """Return a calibration matrix as a flat row-major list of floats."""
    if matrix is None:
        return None
    return matrix.reshape(-1).tolist()


def _log_camera_data(
    camera_type: DataType,
    camera_data_without_frame: CameraData,
    image: np.ndarray,
    name: str,
    robot_name: str | None = None,
    instance: int = 0,
    dry_run: bool = False,
    depth_scale_m: float | None = None,
) -> None:
    """Log camera data for a robot.

    Args:
        camera_type: Type of camera (e.g. DataType.RGB or DataType.DEPTH)
        camera_data_without_frame: Camera data to log without frame
            (e.g. RGBCameraData or DepthCameraData)
        image: Image data as numpy array
        name: Unique identifier for the camera
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        dry_run: If True, skip actual logging (validation only)
        depth_scale_m: Meters per sensor unit of a uint16 depth image.

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If image format is invalid or camera type is unsupported
    """
    assert camera_type in (
        DataType.RGB_IMAGES,
        DataType.DEPTH_IMAGES,
    ), "Unsupported camera type"

    storage_name = validate_safe_name(name)
    if dry_run:
        return

    robot = _get_robot(robot_name, instance)
    str_id = f"{camera_type.value}:{name}"

    # data streaming for bucket storage (lossless and lossy)
    stream = robot.get_data_stream(str_id)
    # create the stream if it doesn't exist
    if stream is None:
        if camera_type == DataType.RGB_IMAGES:
            stream = RGBDataStream(storage_name, image.shape[1], image.shape[0])
        elif camera_type == DataType.DEPTH_IMAGES:
            stream = DepthDataStream(storage_name, image.shape[1], image.shape[0])
        else:
            raise ValueError(f"Invalid camera type: {camera_type}")
        robot.add_data_stream(str_id, stream)
    assert isinstance(
        stream, VideoDataStream
    ), "Expected stream as instance of VideoDataStream"

    if stream.width != image.shape[1] or stream.height != image.shape[0]:
        raise ValueError(
            f"Camera image dimensions {image.shape[1]}x{image.shape[0]} do not match "
            f"stream dimensions {stream.width}x{stream.height}"
        )

    # NOTE: we explicitly do not include the frame in the
    # camera_data_without_frame object to avoid serializing the frame to JSON
    # or having to make two copies for streaming and bucket storage.
    stream.log(
        camera_data_without_frame,
        frame=image,
        recording_epoch=robot._recording_epoch(),
    )

    contiguous = image if image.flags.c_contiguous else np.ascontiguousarray(image)
    robot._get_daemon_recording_context().log_frame(
        camera_type.value,
        storage_name,
        int(image.shape[1]),
        int(image.shape[0]),
        image.dtype.name,
        memoryview(contiguous).cast("B"),
        camera_data_without_frame.timestamp_us,
        depth_scale_m,
        intrinsics=_flatten_matrix(camera_data_without_frame.intrinsics),
        extrinsics=_flatten_matrix(camera_data_without_frame.extrinsics),
    )

    _publish_video_to_p2p(robot, name, camera_type, camera_data_without_frame, image)


def log_custom_1d(
    name: str,
    data: np.ndarray,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log arbitrary data for a robot.

    Args:
        name: Name of the data stream
        data: Data to log (must be a numpy ndarray)
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If data is not JSON serializable
    """
    if not isinstance(data, np.ndarray):
        raise ValueError("Data must be a numpy ndarray")
    if data.ndim != 1:
        raise ValueError("Data must be a 1D numpy ndarray")
    timestamp_us = resolve_timestamp_us(timestamp)

    storage_name = validate_safe_name(name)
    if dry_run:
        return

    robot = _get_robot(robot_name, instance)
    str_id = f"{DataType.CUSTOM_1D.value}:{name}"
    stream = robot.get_data_stream(str_id)
    if stream is None:
        stream = JsonDataStream(
            data_type=DataType.CUSTOM_1D, data_type_name=storage_name
        )
        robot.add_data_stream(str_id, stream)

    assert isinstance(
        stream, JsonDataStream
    ), "Expected stream to be instance of JSONDataStream"

    custom_data = Custom1DData(timestamp_us=timestamp_us, data=data)
    stream.log(custom_data, recording_epoch=robot._recording_epoch())
    _record_json_to_daemon(
        robot, DataType.CUSTOM_1D, storage_name, custom_data, timestamp_us
    )
    _publish_json_to_p2p(robot, str_id, DataType.CUSTOM_1D, custom_data)


def log_done(
    done: bool | int,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log the episode done flag for a robot.

    Log ``done=0`` alongside each frame while the task is running and
    ``done=1`` once it is complete, so policies can learn when to stop.

    Args:
        done: Done flag (False/0 = running, True/1 = complete)
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If done is not a boolean or 0/1
    """
    if not isinstance(done, (bool, np.bool_)) and not (
        isinstance(done, (int, np.integer)) and done in (0, 1)
    ):
        raise ValueError(f"Done must be a boolean or 0/1. {done!r} is not.")
    timestamp_us = resolve_timestamp_us(timestamp)
    if dry_run:
        return

    robot = _get_robot(robot_name, instance)
    str_id = f"{DataType.DONE.value}:{_DONE_STREAM_NAME}"
    stream = robot.get_data_stream(str_id)
    if stream is None:
        stream = JsonDataStream(
            data_type=DataType.DONE, data_type_name=_DONE_STREAM_NAME
        )
        robot.add_data_stream(str_id, stream)

    assert isinstance(
        stream, JsonDataStream
    ), "Expected stream to be instance of JSONDataStream"

    done_data = DoneData(timestamp_us=timestamp_us, done=bool(done))
    stream.log(done_data, recording_epoch=robot._recording_epoch())
    _record_json_to_daemon(
        robot, DataType.DONE, _DONE_STREAM_NAME, done_data, timestamp_us
    )
    _publish_json_to_p2p(robot, str_id, DataType.DONE, done_data)


def log_joint_positions(
    positions: dict[str, float],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint positions for a robot.

    Args:
        positions: Dictionary mapping joint names to positions (in radians)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If positions is not a dictionary of floats
    """
    _log_group_of_joint_data(
        DataType.JOINT_POSITIONS,
        positions,
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_joint_position(
    name: str,
    position: float,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint positions for a robot.

    Args:
        positions: Dictionary mapping joint names to positions (in radians)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If positions is not a dictionary of floats
    """
    _log_group_of_joint_data(
        DataType.JOINT_POSITIONS,
        {name: position},
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_joint_target_positions(
    target_positions: dict[str, float],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint target positions for a robot.

    Args:
        target_positions: Dictionary mapping joint names to
            target positions (in radians)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If target_positions is not a dictionary of floats
    """
    _log_group_of_joint_data(
        DataType.JOINT_TARGET_POSITIONS,
        target_positions,
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_joint_target_position(
    name: str,
    target_position: float,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint target position for a robot.

    Args:
        name: Name of the joint
        target_position: Target position of the joint (in radians)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If target_position is not a float
    """
    _log_group_of_joint_data(
        DataType.JOINT_TARGET_POSITIONS,
        {name: target_position},
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_joint_velocities(
    velocities: dict[str, float],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint velocities for a robot.

    Args:
        velocities: Dictionary mapping joint names to velocities (in radians/second)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If velocities is not a dictionary of floats
    """
    _log_group_of_joint_data(
        DataType.JOINT_VELOCITIES,
        velocities,
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_joint_velocity(
    name: str,
    velocity: float,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint velocity for a robot.

    Args:
        name: Name of the joint
        velocity: Velocity of the joint (in radians/second)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If velocity is not a float
    """
    _log_group_of_joint_data(
        DataType.JOINT_VELOCITIES,
        {name: velocity},
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_joint_torques(
    torques: dict[str, float],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint torques for a robot.

    Args:
        torques: Dictionary mapping joint names to torques (in Newton-meters)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If torques is not a dictionary of floats
    """
    _log_group_of_joint_data(
        DataType.JOINT_TORQUES,
        torques,
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_joint_torque(
    name: str,
    torque: float,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log joint torque for a robot.

    Args:
        name: Name of the joint
        torque: Torque of the joint (in Newton-meters)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If torque is not a float
    """
    _log_group_of_joint_data(
        DataType.JOINT_TORQUES,
        {name: torque},
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_visual_joint_positions(
    positions: dict[str, float],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log visual joint positions for a robot.

    Visual joint positions are joint positions that are required for URDF
    visualisation but not used during training (e.g. individual finger
    joints in a gripper).

    Args:
        positions: Dictionary mapping joint names to positions (in radians)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If positions is not a dictionary of floats
    """
    _log_group_of_joint_data(
        DataType.VISUAL_JOINT_POSITIONS,
        positions,
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_visual_joint_position(
    name: str,
    position: float,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log visual joint position for a robot.

    Visual joint positions are joint positions that are required for URDF
    visualisation but not used during training (e.g. individual finger
    joints in a gripper).

    Args:
        name: Name of the joint
        position: Position of the joint (in radians)
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If position is not a float
    """
    _log_group_of_joint_data(
        DataType.VISUAL_JOINT_POSITIONS,
        {name: position},
        robot_name,
        instance,
        timestamp,
        dry_run,
    )


def log_pose(
    name: str,
    pose: np.ndarray,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log pose data for a robot.

    Args:
        name: Name of the pose.
        pose: 7-element numpy array: [x, y, z, qx, qy, qz, qw]
        robot_name: Optional robot name.
            If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If pose is not a 7-element numpy array
    """
    timestamp_us = resolve_timestamp_us(timestamp)
    if not isinstance(pose, np.ndarray):
        raise ValueError(
            f"Pose must be a numpy array, got {type(pose).__name__} for '{name}'."
        )
    if len(pose) != 7:
        raise ValueError(
            f"Pose must be a numpy array of length 7, got length {len(pose)} for "
            f"'{name}'."
        )

    storage_name = validate_safe_name(name)
    if dry_run:
        return

    robot = _get_robot(robot_name, instance)
    str_id = f"{DataType.POSES.value}:{name}"
    stream = robot.get_data_stream(str_id)
    if stream is None:
        stream = JsonDataStream(data_type=DataType.POSES, data_type_name=storage_name)
        robot.add_data_stream(str_id, stream)

    assert isinstance(
        stream, JsonDataStream
    ), "Expected stream to be instance of JSONDataStream"

    pose_data = PoseData(timestamp_us=timestamp_us, pose=pose.tolist())
    stream.log(pose_data, recording_epoch=robot._recording_epoch())
    _record_json_to_daemon(robot, DataType.POSES, storage_name, pose_data, timestamp_us)
    _publish_json_to_p2p(robot, str_id, DataType.POSES, pose_data)


def log_end_effector_pose(
    name: str,
    pose: np.ndarray,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log end-effector pose data for a robot.

    Args:
        name: Name of the end effector
        pose: 7-element numpy array: [x, y, z, qx, qy, qz, qw]
        robot_name: Optional robot ID
        instance: Optional instance number
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)
    """
    _log_end_effector_pose(
        name,
        pose,
        robot_name,
        instance,
        resolve_timestamp_us(timestamp),
        dry_run,
        DataType.END_EFFECTOR_POSES,
    )


def log_end_effector_target_pose(
    name: str,
    pose: np.ndarray,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log commanded/target end-effector pose data for a robot.

    This logs the commanded/target end-effector pose, as opposed to
    log_end_effector_pose which logs the actual end-effector pose.

    Args:
        name: Name of the end effector
        pose: 7-element numpy array: [x, y, z, qx, qy, qz, qw]
        robot_name: Optional robot ID
        instance: Optional instance number
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)
    """
    _log_end_effector_pose(
        name,
        pose,
        robot_name,
        instance,
        resolve_timestamp_us(timestamp),
        dry_run,
        DataType.END_EFFECTOR_TARGET_POSES,
    )


def log_end_effector_target_poses(
    poses: dict[str, np.ndarray],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log commanded/target end-effector pose data for a robot.

    This logs the commanded/target end-effector poses, as opposed to
    log_end_effector_pose which logs the actual end-effector pose.

    Args:
        poses: Dictionary mapping end-effector names to 7-element numpy arrays:
            [x, y, z, qx, qy, qz, qw]
        robot_name: Optional robot ID
        instance: Optional instance number
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)
    """
    timestamp_us = resolve_timestamp_us(timestamp)
    for name, pose in poses.items():
        _log_end_effector_pose(
            name,
            pose,
            robot_name,
            instance,
            timestamp_us,
            dry_run,
            DataType.END_EFFECTOR_TARGET_POSES,
        )


def _log_end_effector_pose(
    name: str,
    pose: np.ndarray,
    robot_name: str | None,
    instance: int,
    timestamp_us: int,
    dry_run: bool,
    data_type: DataType,
) -> None:
    """Log one end-effector pose at a resolved microsecond timestamp."""
    if not isinstance(pose, np.ndarray):
        raise ValueError(
            f"End effector pose must be a numpy array, got {type(pose).__name__}."
        )
    if len(pose) != 7:
        raise ValueError(
            f"End effector pose must be a 7-element numpy array, got length "
            f"{len(pose)} for '{name}'."
        )
    if not isinstance(name, str):
        raise ValueError(
            f"End effector names must be strings. " f"{name} is of type {type(name)}"
        )
    # check if last 4 elements of pose are a valid quaternion
    orientation = pose[3:]
    if not np.isclose(np.linalg.norm(orientation), 1.0, atol=1e-4):
        raise ValueError(
            f"End effector pose must be a valid unit quaternion. "
            f"{orientation} is not a valid unit quaternion."
        )

    storage_name = validate_safe_name(name)
    if dry_run:
        return

    robot = _get_robot(robot_name, instance)
    str_id = f"{data_type.value}:{name}"
    stream = robot.get_data_stream(str_id)
    if stream is None:
        stream = JsonDataStream(data_type=data_type, data_type_name=storage_name)
        robot.add_data_stream(str_id, stream)

    assert isinstance(stream, JsonDataStream)

    ee_pose_data = EndEffectorPoseData(timestamp_us=timestamp_us, pose=pose.tolist())
    stream.log(ee_pose_data, recording_epoch=robot._recording_epoch())
    _record_json_to_daemon(robot, data_type, storage_name, ee_pose_data, timestamp_us)
    _publish_json_to_p2p(robot, str_id, data_type, ee_pose_data)


def log_parallel_gripper_open_amount(
    name: str,
    value: float,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log parallel gripper open amount data for a robot.

    Args:
        name: Name of the parallel gripper
        value: Open amount (0.0 = closed, 1.0 = fully open)
        robot_name: Optional robot ID
        instance: Optional instance number
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)
    """
    _log_parallel_gripper_open_amount(
        name, value, robot_name, instance, resolve_timestamp_us(timestamp), dry_run
    )


def _log_parallel_gripper_open_amount(
    name: str,
    value: float,
    robot_name: str | None,
    instance: int,
    timestamp_us: int,
    dry_run: bool,
) -> None:
    """Log one gripper open amount at a resolved microsecond timestamp."""
    if not isinstance(name, str):
        raise ValueError(
            f"Parallel gripper names must be strings. " f"{name} is not a string."
        )
    if not isinstance(value, float):
        raise ValueError(
            f"Parallel gripper open amounts must be floats. " f"{value} is not a float."
        )
    if value < 0.0 or value > 1.0:
        raise ValueError("Parallel gripper open amounts must be between 0.0 and 1.0.")

    storage_name = validate_safe_name(name)
    if dry_run:
        return

    robot = _get_robot(robot_name, instance)
    str_id = f"{DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS.value}:{name}"
    stream = robot.get_data_stream(str_id)
    if stream is None:
        stream = JsonDataStream(
            data_type=DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS,
            data_type_name=storage_name,
        )
        robot.add_data_stream(str_id, stream)

    assert isinstance(stream, JsonDataStream)

    parallel_gripper_open_amount_data = ParallelGripperOpenAmountData(
        timestamp_us=timestamp_us, open_amount=value
    )
    stream.log(
        parallel_gripper_open_amount_data, recording_epoch=robot._recording_epoch()
    )
    _record_json_to_daemon(
        robot,
        DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS,
        storage_name,
        parallel_gripper_open_amount_data,
        timestamp_us,
    )
    _publish_json_to_p2p(
        robot,
        str_id,
        DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS,
        parallel_gripper_open_amount_data,
    )


def log_parallel_gripper_open_amounts(
    values: dict[str, float],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log parallel gripper open amount data for a robot.

    Args:
        values: Dictionary mapping gripper names to open amounts
            (0.0 = closed, 1.0 = fully open)
        robot_name: Optional robot ID
        instance: Optional instance number
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)
    """
    timestamp_us = resolve_timestamp_us(timestamp)
    for name, value in values.items():
        _log_parallel_gripper_open_amount(
            name, value, robot_name, instance, timestamp_us, dry_run
        )


def log_parallel_gripper_target_open_amount(
    name: str,
    value: float,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log parallel gripper target open amount data for a robot.

    This logs the commanded/target gripper open amount, as opposed to
    log_parallel_gripper_open_amount which logs the actual gripper state.

    Args:
        name: Name of the parallel gripper
        value: Target open amount (0.0 = closed, 1.0 = fully open)
        robot_name: Optional robot ID
        instance: Optional instance number
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)
    """
    _log_parallel_gripper_target_open_amount(
        name, value, robot_name, instance, resolve_timestamp_us(timestamp), dry_run
    )


def _log_parallel_gripper_target_open_amount(
    name: str,
    value: float,
    robot_name: str | None,
    instance: int,
    timestamp_us: int,
    dry_run: bool,
) -> None:
    """Log one gripper target open amount at a resolved microsecond timestamp."""
    if not isinstance(name, str):
        raise ValueError(
            f"Parallel gripper names must be strings. " f"{name} is not a string."
        )
    if not isinstance(value, float):
        raise ValueError(
            f"Parallel gripper target open amounts must be floats. "
            f"{value} is not a float."
        )
    if value < 0.0 or value > 1.0:
        raise ValueError(
            "Parallel gripper target open amounts must be between 0.0 and 1.0."
        )

    storage_name = validate_safe_name(name)
    if dry_run:
        return

    robot = _get_robot(robot_name, instance)
    str_id = f"{DataType.PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS.value}:{name}"
    stream = robot.get_data_stream(str_id)
    if stream is None:
        stream = JsonDataStream(
            data_type=DataType.PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS,
            data_type_name=storage_name,
        )
        robot.add_data_stream(str_id, stream)

    assert isinstance(stream, JsonDataStream)

    parallel_gripper_target_open_amount_data = ParallelGripperOpenAmountData(
        timestamp_us=timestamp_us, open_amount=value
    )
    stream.log(
        parallel_gripper_target_open_amount_data,
        recording_epoch=robot._recording_epoch(),
    )
    _record_json_to_daemon(
        robot,
        DataType.PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS,
        storage_name,
        parallel_gripper_target_open_amount_data,
        timestamp_us,
    )
    _publish_json_to_p2p(
        robot,
        str_id,
        DataType.PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS,
        parallel_gripper_target_open_amount_data,
    )


def log_parallel_gripper_target_open_amounts(
    values: dict[str, float],
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log parallel gripper target open amount data for a robot.

    This logs the commanded/target gripper open amounts, as opposed to
    log_parallel_gripper_open_amounts which logs the actual gripper states.

    Args:
        values: Dictionary mapping gripper names to target open amounts
            (0.0 = closed, 1.0 = fully open)
        robot_name: Optional robot ID
        instance: Optional instance number
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)
    """
    timestamp_us = resolve_timestamp_us(timestamp)
    for name, value in values.items():
        _log_parallel_gripper_target_open_amount(
            name, value, robot_name, instance, timestamp_us, dry_run
        )


def log_language(
    name: str,
    language: str,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log language annotation for a robot.

    Args:
        name: Name of the language annotation
        language: A language string associated with this timestep
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If language is not a string
    """
    timestamp_us = resolve_timestamp_us(timestamp)
    if not isinstance(language, str):
        raise ValueError("Language must be a string")

    storage_name = validate_safe_name(name)
    if dry_run:
        return

    robot = _get_robot(robot_name, instance)
    str_id = f"{DataType.LANGUAGE.value}:{name}"
    stream = robot.get_data_stream(str_id)
    if stream is None:
        stream = JsonDataStream(
            data_type=DataType.LANGUAGE, data_type_name=storage_name
        )
        robot.add_data_stream(str_id, stream)
    assert isinstance(
        stream, JsonDataStream
    ), "Expected stream to be instance of JSONDataStream"

    language_data = LanguageData(timestamp_us=timestamp_us, text=language)
    stream.log(language_data, recording_epoch=robot._recording_epoch())
    _record_json_to_daemon(
        robot, DataType.LANGUAGE, storage_name, language_data, timestamp_us
    )
    _publish_json_to_p2p(robot, str_id, DataType.LANGUAGE, language_data)


def log_rgb(
    name: str,
    rgb: np.ndarray,
    extrinsics: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log RGB image from a camera.

    Args:
        name: Unique identifier for the camera
        rgb: RGB image as numpy array (HxWx3, dtype=uint8)
        extrinsics: Optional extrinsics matrix (4x4)
        intrinsics: Optional intrinsics matrix (3x3)
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If image format is invalid
    """
    if not isinstance(rgb, np.ndarray):
        raise ValueError("Image must be a numpy array")
    if rgb.dtype != np.uint8:
        raise ValueError("Image must be uint8 with range 0-255")
    extrinsics, intrinsics = _validate_extrinsics_intrinsics(extrinsics, intrinsics)
    timestamp_us = resolve_timestamp_us(timestamp)
    rgb_camera_data = RGBCameraData(
        timestamp_us=timestamp_us,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        frame=None,
    )
    _log_camera_data(
        DataType.RGB_IMAGES,
        rgb_camera_data,
        rgb,
        name,
        robot_name,
        instance,
        dry_run,
    )


def log_depth(
    name: str,
    depth: np.ndarray,
    extrinsics: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
    *,
    depth_scale_m: float,
) -> None:
    """Log depth image from a camera.

    Args:
        name: Unique identifier for the camera
        depth: Depth image as an HxW uint16 numpy array in sensor units, with 0
            meaning no return
        extrinsics: Optional extrinsics matrix (4x4)
        intrinsics: Optional intrinsics matrix (3x3)
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)
        depth_scale_m: Meters per sensor unit

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If depth format is invalid
    """
    if not isinstance(depth, np.ndarray):
        raise ValueError("Depth image must be a numpy array")
    if depth.dtype != np.uint16:
        raise ValueError(f"Depth image must be uint16, but got {depth.dtype}")
    if not np.isfinite(depth_scale_m) or depth_scale_m <= 0:
        raise ValueError(f"depth_scale_m must be positive, got {depth_scale_m}")
    depth_scale_m = float(depth_scale_m)
    extrinsics, intrinsics = _validate_extrinsics_intrinsics(extrinsics, intrinsics)
    timestamp_us = resolve_timestamp_us(timestamp)
    depth_camera_data = DepthCameraData(
        timestamp_us=timestamp_us,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        frame=None,
        depth_scale_m=depth_scale_m,
    )
    _log_camera_data(
        DataType.DEPTH_IMAGES,
        depth_camera_data,
        depth.astype("<u2", copy=False),
        name,
        robot_name,
        instance,
        dry_run,
        depth_scale_m=depth_scale_m,
    )


def log_point_cloud(
    name: str,
    points: np.ndarray,
    rgb_points: np.ndarray | None = None,
    extrinsics: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    robot_name: str | None = None,
    instance: int = 0,
    timestamp: float | None = None,
    dry_run: bool = False,
) -> None:
    """Log point cloud data from a camera.

    Args:
        name: Unique identifier for the point cloud
        points: Point cloud as numpy array (Nx3, dtype=float32, in meters)
        rgb_points: Optional RGB values for each point (Nx3, dtype=uint8)
        extrinsics: Optional extrinsics matrix (4x4)
        intrinsics: Optional intrinsics matrix (3x3)
        robot_name: Optional robot ID. If not provided, uses the last initialized robot
        instance: Optional instance number of the robot
        timestamp: Optional timestamp
        dry_run: If True, skip actual logging (validation only)

    Raises:
        RobotError: If no robot is active and no robot_name provided
        ValueError: If point cloud format is invalid
    """
    warn(
        "Point cloud logging is experimental and may change in future releases.",
        ExperimentalPointCloudWarning,
    )
    timestamp_us = resolve_timestamp_us(timestamp)
    if not isinstance(points, np.ndarray):
        raise ValueError("Point cloud must be a numpy array")
    if points.dtype != np.float16:
        raise ValueError("Point cloud must be float16")
    if points.shape[1] != 3:
        raise ValueError("Point cloud must have 3 columns")
    if points.shape[0] > 307200:
        raise ValueError("Point cloud must have at most 307200 points")

    if rgb_points is not None:
        if not isinstance(rgb_points, np.ndarray):
            raise ValueError("RGB point cloud must be a numpy array")
        if rgb_points.dtype != np.uint8:
            raise ValueError("RGB point cloud must be uint8")
        if rgb_points.shape[0] != points.shape[0]:
            raise ValueError(
                "RGB point cloud must have the same number of points as the point cloud"
            )
        if rgb_points.shape[1] != 3:
            raise ValueError("RGB point cloud must have 3 columns")

    storage_name = validate_safe_name(name)
    if dry_run:
        return

    extrinsics, intrinsics = _validate_extrinsics_intrinsics(extrinsics, intrinsics)
    robot = _get_robot(robot_name, instance)
    str_id = f"{DataType.POINT_CLOUDS.value}:{name}"
    stream = robot.get_data_stream(str_id)
    if stream is None:
        stream = PointCloudDataStream(data_type_name=storage_name)
        robot.add_data_stream(str_id, stream)
    assert isinstance(
        stream, PointCloudDataStream
    ), "Expected stream to be instance of PointCloudDataStream"
    point_data = PointCloudData(
        timestamp_us=timestamp_us,
        points=points,
        rgb_points=rgb_points,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
    )
    stream.log(point_data, recording_epoch=robot._recording_epoch())
    _record_json_to_daemon(
        robot, DataType.POINT_CLOUDS, storage_name, point_data, timestamp_us
    )
    _publish_json_to_p2p(robot, str_id, DataType.POINT_CLOUDS, point_data)


def set_video_encoding_options(codec: Codec | str) -> None:
    """Configure how recorded camera video is encoded and uploaded.

    Selects the global RGB video codec (see
    :class:`~neuracore.core.video_encoding.Codec` for what each option produces).
    Depth cameras always keep their lossless storage regardless of this setting.

    The selection applies to every camera and is stored in the active daemon
    profile, so it persists and is picked up for the next recording. Call it
    before ``start_recording``. The ``NCD_VIDEO_CODEC`` environment variable
    overrides the profile value.

    Example:
        >>> import neuracore as nc
        >>> nc.set_video_encoding_options(codec=nc.Codec.H264_MEDIUM)
        >>> nc.start_recording()
        >>> ...  # log frames
        >>> nc.stop_recording()

    Args:
        codec: The video codec to use, e.g. the default
            ``nc.Codec.H264_MEDIUM`` (lossy-only), ``nc.Codec.H264_FAST``
            (lossy-only at a faster preset, for the shortest
            capture-to-cloud wall time) or ``nc.Codec.H264_LOSSLESS``.

    Raises:
        ValueError: If ``codec`` is not a recognised codec.
    """
    try:
        resolved = Codec(codec).value
    except ValueError as error:
        valid = ", ".join(member.value for member in Codec)
        raise ValueError(
            f"Unknown video codec {codec!r}; expected one of: {valid}"
        ) from error

    set_active_profile_video_codec(resolved)
    notify_daemon_config_changed()
