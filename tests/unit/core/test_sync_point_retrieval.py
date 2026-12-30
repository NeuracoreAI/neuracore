import re
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from neuracore_types import DataType
from neuracore_types.nc_data import DATA_TYPE_TO_NC_DATA_CLASS

import neuracore as nc
import neuracore.core.get_latest_sync_point as sync_point_module
from neuracore.api.logging import ExperimentalPointCloudWarning
from neuracore.core.const import API_URL
from neuracore.core.exceptions import RobotError, StaleSynchronizedPointError
from neuracore.core.get_latest_sync_point import (
    get_latest_sync_point as core_get_latest_sync_point,
)


@dataclass(frozen=True)
class TestConfigItem:
    __test__ = False  # Prevent pytest from collecting this as a test class.
    data: object
    logging_function: Callable
    expected_value: Callable
    suppress_warning: bool = False


class DummyData:
    joint_data = {"joint1": 0.1, "joint2": 0.2, "joint3": 0.3}
    parallel_gripper = {"name": "test_parallel_gripper", "value": 0.5}
    rgb_image = {
        "name": "test_rgb_camera",
        "image": np.zeros((100, 100, 3), dtype=np.uint8),
        "extrinsics": np.eye(4, dtype=np.float32),
        "intrinsics": np.eye(3, dtype=np.float32),
    }
    depth_image = {
        "name": "test_depth_camera",
        "image": np.full((100, 100), 1000, dtype=np.uint16),
        "depth_scale_m": 0.001,
        "extrinsics": np.eye(4, dtype=np.float32),
        "intrinsics": np.eye(3, dtype=np.float32),
    }
    end_effector_pose = {
        "name": "test_end_effector",
        "pose": np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }
    pose = {
        "name": "test_pose",
        "pose": np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }
    language = {"name": "test_language", "text": "a dummy statement"}
    custom_1d = {
        "name": "test_custom_1d",
        "data": np.array([1.0, 2.0, 3.0], dtype=np.float32),
    }
    point_cloud = {
        "name": "test_point_cloud",
        "points": np.zeros((10, 3), dtype=np.float16),
        "rgb_points": np.zeros((10, 3), dtype=np.uint8),
        "extrinsics": np.eye(4, dtype=np.float32),
        "intrinsics": np.eye(3, dtype=np.float32),
    }


def setup_test_config():

    return {
        DataType.JOINT_POSITIONS: TestConfigItem(
            data=DummyData.joint_data,
            logging_function=lambda data: nc.log_joint_positions(positions=data),
            expected_value=lambda data: {
                name: {"value": value} for name, value in data.items()
            },
        ),
        DataType.JOINT_TARGET_POSITIONS: TestConfigItem(
            data=DummyData.joint_data,
            logging_function=lambda data: nc.log_joint_target_positions(
                target_positions=data
            ),
            expected_value=lambda data: {
                name: {"value": value} for name, value in data.items()
            },
        ),
        DataType.JOINT_VELOCITIES: TestConfigItem(
            data=DummyData.joint_data,
            logging_function=lambda data: nc.log_joint_velocities(velocities=data),
            expected_value=lambda data: {
                name: {"value": value} for name, value in data.items()
            },
        ),
        DataType.JOINT_TORQUES: TestConfigItem(
            data=DummyData.joint_data,
            logging_function=lambda data: nc.log_joint_torques(torques=data),
            expected_value=lambda data: {
                name: {"value": value} for name, value in data.items()
            },
        ),
        DataType.VISUAL_JOINT_POSITIONS: TestConfigItem(
            data=DummyData.joint_data,
            logging_function=lambda data: nc.log_visual_joint_positions(positions=data),
            expected_value=lambda data: {
                name: {"value": value} for name, value in data.items()
            },
        ),
        DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS: TestConfigItem(
            data=DummyData.parallel_gripper,
            logging_function=lambda data: nc.log_parallel_gripper_open_amount(
                name=data["name"],
                value=data["value"],
            ),
            expected_value=lambda data: {data["name"]: {"open_amount": data["value"]}},
        ),
        DataType.PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS: TestConfigItem(
            data=DummyData.parallel_gripper,
            logging_function=lambda data: nc.log_parallel_gripper_target_open_amount(
                name=data["name"],
                value=data["value"],
            ),
            expected_value=lambda data: {data["name"]: {"open_amount": data["value"]}},
        ),
        DataType.RGB_IMAGES: TestConfigItem(
            data=DummyData.rgb_image,
            logging_function=lambda data: nc.log_rgb(
                name=data["name"],
                rgb=data["image"],
                extrinsics=data["extrinsics"],
                intrinsics=data["intrinsics"],
            ),
            expected_value=lambda data: {
                data["name"]: {
                    "frame": data["image"],
                    "extrinsics": data["extrinsics"],
                    "intrinsics": data["intrinsics"],
                }
            },
        ),
        DataType.DEPTH_IMAGES: TestConfigItem(
            data=DummyData.depth_image,
            logging_function=lambda data: nc.log_depth(
                name=data["name"],
                depth=data["image"],
                extrinsics=data["extrinsics"],
                intrinsics=data["intrinsics"],
                depth_scale_m=data["depth_scale_m"],
            ),
            expected_value=lambda data: {
                data["name"]: {
                    "frame": data["image"],
                    "depth_scale_m": data["depth_scale_m"],
                    "extrinsics": data["extrinsics"],
                    "intrinsics": data["intrinsics"],
                }
            },
        ),
        DataType.END_EFFECTOR_POSES: TestConfigItem(
            data=DummyData.end_effector_pose,
            logging_function=lambda data: nc.log_end_effector_pose(
                name=data["name"],
                pose=data["pose"],
            ),
            expected_value=lambda data: {data["name"]: {"pose": data["pose"]}},
        ),
        DataType.END_EFFECTOR_TARGET_POSES: TestConfigItem(
            data=DummyData.end_effector_pose,
            logging_function=lambda data: nc.log_end_effector_target_pose(
                name=data["name"],
                pose=data["pose"],
            ),
            expected_value=lambda data: {data["name"]: {"pose": data["pose"]}},
        ),
        DataType.POSES: TestConfigItem(
            data=DummyData.pose,
            logging_function=lambda data: nc.log_pose(
                name=data["name"],
                pose=data["pose"],
            ),
            expected_value=lambda data: {data["name"]: {"pose": data["pose"]}},
        ),
        DataType.LANGUAGE: TestConfigItem(
            data=DummyData.language,
            logging_function=lambda data: nc.log_language(
                name=data["name"], language=data["text"]
            ),
            expected_value=lambda data: {data["name"]: {"text": data["text"]}},
        ),
        DataType.CUSTOM_1D: TestConfigItem(
            data=DummyData.custom_1d,
            logging_function=lambda data: nc.log_custom_1d(
                name=data["name"], data=data["data"]
            ),
            expected_value=lambda data: {data["name"]: {"data": data["data"]}},
        ),
        DataType.POINT_CLOUDS: TestConfigItem(
            data=DummyData.point_cloud,
            logging_function=lambda data: nc.log_point_cloud(
                name=data["name"],
                points=data["points"],
                rgb_points=data["rgb_points"],
                extrinsics=data["extrinsics"],
                intrinsics=data["intrinsics"],
            ),
            expected_value=lambda data: {
                data["name"]: {
                    "points": data["points"],
                    "rgb_points": data["rgb_points"],
                    "extrinsics": data["extrinsics"].astype(np.float16),
                    "intrinsics": data["intrinsics"].astype(np.float16),
                }
            },
            suppress_warning=True,
        ),
    }


test_configs = setup_test_config()
# Keep track of any datatypes that do not yet have a test config
MISSING_DATA_TYPES = set(DataType) - set(test_configs)


def log_mock_data():
    for test_config in test_configs.values():
        if test_config.suppress_warning:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ExperimentalPointCloudWarning)
                test_config.logging_function(test_config.data)
        else:
            test_config.logging_function(test_config.data)


def assert_field_equal(actual, expected) -> None:
    if expected is None:
        assert actual is None
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, (list, tuple)):
        np.testing.assert_array_equal(np.array(actual), np.array(expected))
    elif isinstance(expected, (float, int, np.floating, np.integer)):
        assert abs(float(actual) - float(expected)) < 1e-6
    else:
        assert actual == expected


def build_expected_data():
    return {
        data_type: test_config.expected_value(test_config.data)
        for data_type, test_config in test_configs.items()
    }


def test_log_and_retrieve_sync_point(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """Test logging random data and retrieving via sync point."""
    if MISSING_DATA_TYPES:
        pytest.skip(
            f"Missing test configs for: {sorted(dt.value for dt in MISSING_DATA_TYPES)}"
        )

    nc.login("test_api_key")

    mock_auth_requests.post(
        re.compile(f"{API_URL}/org/[^/]+/robots(\\?.*)?"),
        json={"robot_id": "mock_robot_id", "has_urdf": False, "archived": False},
        status_code=200,
    )
    nc.connect_robot("test-robot")

    log_mock_data()

    expected_data = build_expected_data()

    assert set(expected_data.keys()) == set(
        DataType
    ), "Not all data types being tested."

    sync_point = nc.get_latest_sync_point(include_remote=False)

    for data_type in DataType:
        assert data_type in sync_point.data, f"Sync point missing {data_type} datatype"

        expected_data_for_type = expected_data[data_type]
        for name, expected_fields in expected_data_for_type.items():
            assert (
                name in sync_point.data[data_type]
            ), f"Sync point missing 'sensor label {name}' for {data_type}"

            expected_nc_data_class = DATA_TYPE_TO_NC_DATA_CLASS[data_type]
            nc_data = expected_nc_data_class.model_validate(
                sync_point.data[data_type][name]
            )

            for field_name, expected_value in expected_fields.items():
                assert hasattr(nc_data, field_name), (
                    f"Sync point missing field '{field_name}' "
                    f"for {expected_nc_data_class.__name__}"
                )
                assert_field_equal(getattr(nc_data, field_name), expected_value)


def _register_robot_with_unique_id(request, context):
    context.status_code = 200
    return {
        "robot_id": f"{request.json()['name']}-id",
        "has_urdf": False,
        "archived": False,
    }


def test_sync_point_uses_the_requested_robot(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """Test each robot's sync point holds only that robot's data."""
    nc.login("test_api_key")
    mock_auth_requests.post(
        re.compile(f"{API_URL}/org/[^/]+/robots(\\?.*)?"),
        json=_register_robot_with_unique_id,
    )
    nc.connect_robot("robot-a")
    nc.connect_robot("robot-b")

    nc.log_joint_positions({"joint_on_a": 1.0}, robot_name="robot-a")
    nc.log_joint_positions({"joint_on_b": 2.0}, robot_name="robot-b")

    sync_point_a = nc.get_latest_sync_point(robot_name="robot-a", include_remote=False)
    sync_point_b = nc.get_latest_sync_point(robot_name="robot-b", include_remote=False)

    assert set(sync_point_a.data[DataType.JOINT_POSITIONS]) == {"joint_on_a"}
    assert set(sync_point_b.data[DataType.JOINT_POSITIONS]) == {"joint_on_b"}


def test_sync_point_by_name_returns_connected_robot_data(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """Return the connected robot's data when requested by name."""
    nc.login("test_api_key")
    mock_auth_requests.post(
        re.compile(f"{API_URL}/org/[^/]+/robots(\\?.*)?"),
        json=_register_robot_with_unique_id,
    )
    nc.connect_robot("robot-a")

    nc.log_joint_positions({"joint_on_a": 1.0}, robot_name="robot-a")

    sync_point = nc.get_latest_sync_point(robot_name="robot-a", include_remote=False)

    assert set(sync_point.data[DataType.JOINT_POSITIONS]) == {"joint_on_a"}


def test_sync_point_for_unregistered_robot_raises_robot_error(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """Raise RobotError when the requested robot name is not registered."""
    nc.login("test_api_key")
    mock_auth_requests.post(
        re.compile(f"{API_URL}/org/[^/]+/robots(\\?.*)?"),
        json=_register_robot_with_unique_id,
    )
    nc.connect_robot("robot-a")

    with pytest.raises(RobotError, match="not initialized"):
        nc.get_latest_sync_point(robot_name="robot-b", include_remote=False)


def test_sync_point_does_not_wait_for_the_server_to_register_the_robot(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    fake_registry,
    monkeypatch,
):
    """Before the server registers the robot, only this machine's data is returned."""
    live_data_on = SimpleNamespace(is_disabled=lambda: False)
    monkeypatch.setattr(
        sync_point_module,
        "get_consume_live_data_enabled_manager",
        lambda: live_data_on,
    )

    def no_remote_nodes(org_id):
        raise AssertionError("remote nodes are looked up by the server's robot id")

    monkeypatch.setattr(sync_point_module, "get_org_nodes_manager", no_remote_nodes)
    nc.login("test_api_key")
    fake_registry.set_robot_state("robot-a", "pending", "daemon_offline")
    nc.connect_robot("robot-a")
    nc.log_joint_positions({"joint_on_a": 1.0}, robot_name="robot-a")

    sync_point = nc.get_latest_sync_point(robot_name="robot-a", include_remote=True)

    assert set(sync_point.data[DataType.JOINT_POSITIONS]) == {"joint_on_a"}
    assert not nc.check_remote_nodes_connected(robot_name="robot-a")


def test_sync_point_without_a_connected_robot_raises_robot_error(reset_neuracore):
    """Test collecting a sync point with no connected robot raises RobotError."""
    with pytest.raises(RobotError, match="No active robot"):
        core_get_latest_sync_point(include_remote=False)


def _connect_robot_for_sync_point(mock_auth_requests) -> None:
    nc.login("test_api_key")
    mock_auth_requests.post(
        re.compile(f"{API_URL}/org/[^/]+/robots(\\?.*)?"),
        json={"robot_id": "mock_robot_id", "has_urdf": False, "archived": False},
        status_code=200,
    )
    nc.connect_robot("test-robot")


def test_fresh_continuous_samples_are_returned(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """A just-logged joint sample is inside the default freshness window."""
    _connect_robot_for_sync_point(mock_auth_requests)
    nc.log_joint_positions({"joint1": 0.4})

    sync_point = nc.get_latest_sync_point(include_remote=False)

    assert sync_point.data[DataType.JOINT_POSITIONS]["joint1"].value == 0.4


def test_stale_continuous_samples_raise(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """A continuous sample older than the window is rejected."""
    _connect_robot_for_sync_point(mock_auth_requests)
    nc.log_joint_positions({"joint1": 0.4}, timestamp=time.time() - 2.0)

    with pytest.raises(StaleSynchronizedPointError, match="JOINT_POSITIONS:joint1"):
        nc.get_latest_sync_point(include_remote=False)


def test_old_language_and_done_are_returned(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """One-shot traces stay available after the continuous window has passed."""
    _connect_robot_for_sync_point(mock_auth_requests)
    stale_at = time.time() - 5.0
    nc.log_joint_positions({"joint1": 0.4})
    nc.log_language(name="instruction", language="pick", timestamp=stale_at)
    nc.log_done(False, timestamp=stale_at)

    sync_point = nc.get_latest_sync_point(include_remote=False)

    assert sync_point.data[DataType.LANGUAGE]["instruction"].text == "pick"
    assert sync_point.data[DataType.DONE]["done"].done is False
    assert sync_point.data[DataType.JOINT_POSITIONS]["joint1"].value == 0.4


def test_max_age_none_returns_stale_continuous_samples(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """Disabling the window restores last-sample retrieval."""
    _connect_robot_for_sync_point(mock_auth_requests)
    nc.log_joint_positions({"joint1": 0.4}, timestamp=time.time() - 2.0)

    sync_point = nc.get_latest_sync_point(include_remote=False, max_age_s=None)

    assert sync_point.data[DataType.JOINT_POSITIONS]["joint1"].value == 0.4


def test_negative_max_age_raises_value_error(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """A negative window is rejected before samples are inspected."""
    _connect_robot_for_sync_point(mock_auth_requests)
    nc.log_joint_positions({"joint1": 0.4})

    with pytest.raises(ValueError, match="max_age_s"):
        nc.get_latest_sync_point(include_remote=False, max_age_s=-0.1)
