"""Synchronized data retrieval from robot sensors and remote sources.

This module provides functions to collect and synchronize the latest sensor
data from a robot, including camera feeds, joint states, and language inputs.
It supports merging data from local robot streams with data from remote
sources via the Neuracore platform's live data streaming capabilities.
"""

from neuracore_types import DataType, JointData, SynchronizedPoint
from neuracore_types.timestamps import now_us

from neuracore.api.globals import GlobalSingleton
from neuracore.core.exceptions import RobotError, StaleSynchronizedPointError
from neuracore.core.robot import Robot
from neuracore.core.streaming.p2p.consumer.org_nodes_manager import (
    get_org_nodes_manager,
)
from neuracore.core.streaming.p2p.consumer.sync_point_parser import merge_sync_points
from neuracore.core.streaming.p2p.provider.global_live_data_enabled import (
    get_consume_live_data_enabled_manager,
)

# Default age limit for continuous samples.
DEFAULT_SYNC_POINT_MAX_AGE_S = 1.0
# One-shot traces are logged infrequently and are expected to persist.
UNBOUNDED_SYNC_POINT_DATA_TYPES = frozenset({DataType.LANGUAGE, DataType.DONE})
_MICROSECONDS_PER_SECOND = 1_000_000


def _raise_if_stale(sync_point: SynchronizedPoint, max_age_s: float | None) -> None:
    """Raise if any continuous sample is older than ``max_age_s``.

    Args:
        sync_point: Merged local and remote samples.
        max_age_s: Maximum sample age in seconds. ``None`` skips the check.

    Raises:
        ValueError: If ``max_age_s`` is negative.
        StaleSynchronizedPointError: If a continuous sample is too old.
    """
    if max_age_s is None:
        return
    if max_age_s < 0:
        raise ValueError("max_age_s must be a non-negative number or None.")

    now = now_us()
    max_age_us = max_age_s * _MICROSECONDS_PER_SECOND
    stale: list[str] = []
    for data_type, traces in sync_point.data.items():
        if data_type in UNBOUNDED_SYNC_POINT_DATA_TYPES:
            continue
        for name, sample in traces.items():
            age_us = now - sample.timestamp_us
            if age_us > max_age_us:
                age_s = age_us / _MICROSECONDS_PER_SECOND
                stale.append(f"{data_type.value}:{name} ({age_s:.3f}s old)")
    if stale:
        raise StaleSynchronizedPointError(
            "Sync point contains stale traces: " + ", ".join(stale)
        )


def _maybe_add_existing_data(
    existing: JointData | None, to_add: JointData
) -> JointData:
    """Merge joint data from multiple streams into a single data structure.

    Combines joint data while preserving existing values and updating
    timestamps. Used to aggregate data from multiple joint streams.

    Args:
        existing: Existing joint data or None.
        to_add: New joint data to merge.

    Returns:
        Combined JointData with merged values.
    """
    # Check if the joint data already exists
    if existing is None:
        return to_add
    existing.timestamp = to_add.timestamp
    existing.values.update(to_add.values)
    if existing.additional_values and to_add.additional_values:
        existing.additional_values.update(to_add.additional_values)
    return existing


def check_remote_nodes_connected(robot: Robot, num_remote_nodes: int) -> bool:
    """Check if the specified number of remote nodes are connected for a robot.

    Always false if live data is disabled.

    Args:
        robot: The robot instance.
        num_remote_nodes: The number of remote nodes expected to be connected.

    Returns:
        True if the specified number of remote nodes are connected, False
        otherwise, and False until the server has registered the robot.
    """
    if get_consume_live_data_enabled_manager().is_disabled() or robot.instance is None:
        return False

    if not robot.is_registered:
        # Remote nodes find the robot by its server id, so none can connect
        # before the server registers it. Reading robot.id would wait for it.
        return False

    org_node_manager = get_org_nodes_manager(robot.org_id)

    consumer_manager = org_node_manager.get_robot_consumer(
        robot_id=robot.id, robot_instance=robot.instance
    )

    if consumer_manager.num_remote_nodes() < num_remote_nodes:
        return False

    return consumer_manager.all_remote_nodes_connected()


def get_latest_sync_point(
    robot: Robot | None = None,
    include_remote: bool = True,
    max_age_s: float | None = DEFAULT_SYNC_POINT_MAX_AGE_S,
) -> SynchronizedPoint:
    """Create a synchronized data point from a robot's sensor streams.

    Collects the latest data from all active robot streams including
    cameras, joint sensors, and language inputs. Organizes the data
    into a synchronized structure with consistent timestamps.

    Continuous traces (joints, cameras, grippers, poses, custom 1D, and
    similar) must have a sample no older than ``max_age_s``. Language and
    done flags are one-shot and are returned regardless of age. Pass
    ``max_age_s=None`` to return the last sample of every trace.

    This returns whatever remote data has arrived so far, so with include_remote
    call check_remote_nodes_connected first with the expected number of remote nodes,
    if known.

    Args:
        robot: Robot to get data for. Defaults to the active robot.
        include_remote: Whether to merge data gathered from remote nodes.
        max_age_s: Maximum age in seconds for continuous samples. Defaults
            to 1.0. ``None`` disables the age check.

    Returns:
        SynchronizedPoint containing all current sensor data.

    Raises:
        RobotError: If no robot is given and none is connected.
        ValueError: If ``max_age_s`` is negative.
        StaleSynchronizedPointError: If a continuous sample is older than
            ``max_age_s``.
    """
    if robot is None:
        robot = GlobalSingleton()._active_robot
    if robot is None:
        raise RobotError("No active robot. Call connect_robot() first.")
    sync_point = SynchronizedPoint(timestamp_us=now_us())
    for stream_name, stream in robot.list_all_streams().items():
        stream_data = stream.get_latest_data()
        assert stream_data is not None
        data_type_name, name_of_sensor_data = stream_name.split(":", 1)
        data_type = DataType[data_type_name]
        if data_type not in sync_point.data:
            sync_point.data[data_type] = {}
        sync_point.data[data_type][name_of_sensor_data] = stream_data

    if (
        not include_remote
        or get_consume_live_data_enabled_manager().is_disabled()
        or robot.instance is None
    ):
        _raise_if_stale(sync_point, max_age_s)
        return sync_point

    if not robot.is_registered:
        # Remote nodes find the robot by its server id, so none has sent data
        # before the server registers it. Reading robot.id would wait for it.
        _raise_if_stale(sync_point, max_age_s)
        return sync_point

    org_node_manager = get_org_nodes_manager(robot.org_id)

    consumer_manager = org_node_manager.get_robot_consumer(
        robot_id=robot.id, robot_instance=robot.instance
    )

    sync_point = merge_sync_points(sync_point, consumer_manager.get_latest_data())
    _raise_if_stale(sync_point, max_age_s)
    return sync_point
