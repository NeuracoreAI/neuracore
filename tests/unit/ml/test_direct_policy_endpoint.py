"""Tests for core endpoint functionality.

This module tests the DirectPolicy and other core endpoint classes.
"""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from neuracore_types import (
    DATA_TYPE_TO_NC_DATA_CLASS,
    BatchedJointData,
    DataType,
    JointData,
    RGBCameraData,
    SynchronizedPoint,
)

import neuracore as nc
import neuracore.api.endpoints as endpoints
from neuracore.core.const import API_URL
from neuracore.core.endpoint import DirectPolicy
from neuracore.core.exceptions import (
    InsufficientSynchronizedPointError,
    RobotError,
    StaleSynchronizedPointError,
)
from tests.unit.conftest import TEST_API_KEY
from tests.unit.ml.conftest import (
    REMOTE_CAMERA_NAME,
    REMOTE_FRAME,
    REMOTE_JOINT_NAMES,
    remote_camera_data,
    remote_joint_data,
    remote_sync_point,
)

TEST_ROBOT_ID = "test_robot"
TEST_ROBOT_PAYLOAD = {"robot_id": "mock_robot_id", "has_urdf": True}


@pytest.fixture(autouse=True)
def daemon_confirms_test_robot_with_mocked_id(fake_registry) -> None:
    """connect_robot takes the robot id from the daemon, not the server mock."""
    fake_registry.robot_ids[TEST_ROBOT_ID] = TEST_ROBOT_PAYLOAD["robot_id"]


TRAIN_RUN_NAME = "test_run"
TRAIN_JOB_ID = "job_123"


def _indexed_names(*names: str) -> dict[int, str]:
    """Return explicitly indexed names for embodiment descriptions."""
    return {index: name for index, name in enumerate(names)}


MULTI_NODE_INPUT_EMBODIMENT_DESCRIPTION = {
    DataType.JOINT_POSITIONS: _indexed_names(*REMOTE_JOINT_NAMES),
    DataType.RGB_IMAGES: _indexed_names(REMOTE_CAMERA_NAME),
}
MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION = {
    DataType.JOINT_TARGET_POSITIONS: _indexed_names(*REMOTE_JOINT_NAMES),
}


def _ordered_names(names_or_mapping):
    """Return sensor names in configured order for test fixtures."""
    if isinstance(names_or_mapping, dict):
        return [
            name
            for _, name in sorted(
                names_or_mapping.items(), key=lambda item: int(item[0])
            )
        ]
    return list(names_or_mapping)


def _mock_policy_output(output_embodiment_description):
    """Build a named policy output from an embodiment description."""
    output = {}
    for data_type, names_or_mapping in output_embodiment_description.items():
        output[data_type] = {
            name: BatchedJointData(value=torch.zeros((1, 3, 1)))
            for name in _ordered_names(names_or_mapping)
        }
    return output


def _build_multi_node_policy(mock_policy_inference_class, mock_model_path):
    """Build a DirectPolicy over a mocked PolicyInference for the multi-node tests."""
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = MULTI_NODE_INPUT_EMBODIMENT_DESCRIPTION
    mock_policy.output_embodiment_description = MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION
    mock_policy.return_value = _mock_policy_output(
        MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION
    )
    mock_policy_inference_class.return_value = mock_policy

    policy = DirectPolicy(
        input_embodiment_description=MULTI_NODE_INPUT_EMBODIMENT_DESCRIPTION,
        output_embodiment_description=MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION,
        model_path=mock_model_path,
        org_id="test_org",
    )
    return policy, mock_policy


def test_resolve_robot_id_returns_explicit_robot_id(monkeypatch):
    """When only robot_id is provided, it should be returned without lookup."""

    assert (
        endpoints._resolve_robot_id(robot_id="robot-123", robot_name=None, instance=0)
        == "robot-123"
    )


def test_resolve_robot_id_resolves_robot_name_via_get_robot(monkeypatch):
    """When only robot_name is provided, it should resolve via get_robot."""
    robot_name = "my-robot"
    instance = 2
    stub_robot = SimpleNamespace(id="resolved-robot-id")
    mock_get_robot = MagicMock(return_value=stub_robot)
    monkeypatch.setattr("neuracore.api.core.get_robot", mock_get_robot)

    resolved = endpoints._resolve_robot_id(
        robot_id=None, robot_name=robot_name, instance=instance
    )
    assert resolved == "resolved-robot-id"
    mock_get_robot.assert_called_once_with(robot_name, instance)


def test_resolve_robot_id_prioritizes_robot_id_when_both_are_provided(caplog):
    """When both selectors are provided, robot_id should take precedence."""
    resolved = endpoints._resolve_robot_id(
        robot_id="robot-123", robot_name="my-robot", instance=0
    )
    assert resolved == "robot-123"


def test_resolve_robot_id_falls_back_to_active_robot(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    monkeypatch,
    mock_urdf,
):
    """When neither selector is provided, use the active robot."""
    nc.login("test_api_key")
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/robots",
        json={"robot_id": "mock_robot_id", "has_urdf": True},
        status_code=200,
    )
    nc.connect_robot("test_robot", urdf_path=mock_urdf)

    resolved = endpoints._resolve_robot_id(robot_id=None, robot_name=None, instance=0)
    assert resolved == "mock_robot_id"


def test_resolve_robot_id_raises_when_no_active_robot(reset_neuracore):
    """When neither selector is provided and there is no active robot, raise."""
    with pytest.raises(RobotError, match="No active robot"):
        endpoints._resolve_robot_id(robot_id=None, robot_name=None, instance=0)


def _login_and_connect_robot(
    mock_auth_requests, mocked_org_id: str, *, mock_urdf: str | None = None
) -> None:
    nc.login(TEST_API_KEY)
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/robots",
        json=TEST_ROBOT_PAYLOAD,
        status_code=200,
    )
    if mock_urdf is not None:
        nc.connect_robot(TEST_ROBOT_ID, urdf_path=mock_urdf)
    else:
        nc.connect_robot(TEST_ROBOT_ID)


def _mock_training_job_metadata(mock_auth_requests, mocked_org_id: str) -> None:
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/training/jobs/{TRAIN_JOB_ID}",
        json={
            "input_cross_embodiment_description": {
                "mock_robot_id": {"JOINT_POSITIONS": {"0": "joint1"}}
            },
            "output_cross_embodiment_description": {
                "mock_robot_id": {"JOINT_TARGET_POSITIONS": {"0": "joint1"}}
            },
        },
        status_code=200,
    )


def _setup_direct_policy_train_run_mocks(
    mock_auth_requests,
    mocked_org_id: str,
    port: int,
    *,
    job_id: str = TRAIN_JOB_ID,
    train_run_name: str = TRAIN_RUN_NAME,
) -> None:
    localhost = f"http://127.0.0.1:{port}"
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/training/jobs",
        json=[{
            "id": job_id,
            "name": train_run_name,
            "status": "completed",
        }],
        status_code=200,
    )
    _mock_training_job_metadata(mock_auth_requests, mocked_org_id)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/training/jobs/{job_id}/model_url",
        json={"url": f"{localhost}/model.nc.zip", "train_run_name": train_run_name},
        status_code=200,
    )
    mock_auth_requests.get(
        f"{localhost}/model.nc.zip",
        content=b"dummy model content",
        status_code=200,
    )


def _patch_policy_inference_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model = SimpleNamespace(
        eval=lambda: None,
        model_init_description=SimpleNamespace(
            input_dataset_statistics={},
            output_prediction_horizon=1,
        ),
    )
    monkeypatch.setattr(
        "neuracore.ml.utils.policy_inference.load_model_from_nc_archive",
        lambda model_file, device=None: (
            fake_model,
            {},
            {},
            {"JOINT_POSITIONS": []},
            {},
        ),
    )


def _assert_policy_embodiments_from_job_metadata(direct_policy: DirectPolicy) -> None:
    assert direct_policy._policy.input_embodiment_description[
        DataType.JOINT_POSITIONS
    ] == {"0": "joint1"}
    assert direct_policy._policy.output_embodiment_description[
        DataType.JOINT_TARGET_POSITIONS
    ] == {"0": "joint1"}


def test_policy_loads_embodiments_from_job_metadata_for_robot_id(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    monkeypatch,
):
    """Direct policy should load embodiments from job metadata when robot_id is set."""
    nc.login(TEST_API_KEY)
    port = np.random.randint(8000, 9000)
    _setup_direct_policy_train_run_mocks(mock_auth_requests, mocked_org_id, port)
    _patch_policy_inference_model_load(monkeypatch)

    direct_policy = nc.policy(
        train_run_name=TRAIN_RUN_NAME,
        robot_id=TEST_ROBOT_PAYLOAD["robot_id"],
    )

    _assert_policy_embodiments_from_job_metadata(direct_policy)


def test_policy_loads_embodiments_from_job_metadata_for_robot_name(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    monkeypatch,
    mock_urdf,
):
    """Direct policy should resolve robot_name and load job metadata embodiments."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id, mock_urdf=mock_urdf)
    port = np.random.randint(8000, 9000)
    _setup_direct_policy_train_run_mocks(mock_auth_requests, mocked_org_id, port)
    _patch_policy_inference_model_load(monkeypatch)

    direct_policy = nc.policy(
        train_run_name=TRAIN_RUN_NAME,
        robot_name=TEST_ROBOT_ID,
    )

    _assert_policy_embodiments_from_job_metadata(direct_policy)


def test_policy_loads_embodiments_from_job_metadata_for_active_robot(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    monkeypatch,
    mock_urdf,
):
    """Direct policy should use the active robot when no robot selector is provided."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id, mock_urdf=mock_urdf)
    port = np.random.randint(8000, 9000)
    _setup_direct_policy_train_run_mocks(mock_auth_requests, mocked_org_id, port)
    _patch_policy_inference_model_load(monkeypatch)

    direct_policy = nc.policy(train_run_name=TRAIN_RUN_NAME)

    _assert_policy_embodiments_from_job_metadata(direct_policy)


def test_policy_raises_when_missing_embodiments_and_robot_selector(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mock_model_mar,
    monkeypatch,
):
    """Direct policy requires embodiments or a robot_id/robot_name/active robot."""
    nc.login(TEST_API_KEY)
    _patch_policy_inference_model_load(monkeypatch)
    with pytest.raises(ValueError, match="Missing input_embodiment_description"):
        nc.policy(model_file=mock_model_mar)


@pytest.fixture
def mock_model_path(tmp_path):
    """Create a mock model file path."""
    model_file = tmp_path / "model.nc.zip"
    model_file.touch()
    return model_file


@pytest.fixture
def mock_policy_inference():
    """Create a mock PolicyInference object."""
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = {}
    mock_policy.output_embodiment_description = {}
    mock_policy.return_value = _mock_policy_output(
        {DataType.JOINT_TARGET_POSITIONS: {0: "joint1"}}
    )
    return mock_policy


@pytest.fixture
def sample_sync_point_with_multiple_data_types():
    """Create a SynchronizedPoint with multiple data types."""
    return SynchronizedPoint(
        timestamp=1234567890.0,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp=1234567890.0, value=0.1),
                "joint2": JointData(timestamp=1234567890.0, value=0.2),
            },
            DataType.JOINT_VELOCITIES: {
                "joint1": JointData(timestamp=1234567890.0, value=0.01),
            },
            DataType.RGB_IMAGES: {
                "camera1": RGBCameraData(
                    timestamp=1234567890.0,
                    frame=np.zeros((100, 100, 3), dtype=np.uint8),
                    extrinsics=np.eye(4, dtype=np.float16),
                    intrinsics=np.eye(3, dtype=np.float16),
                ),
                "camera2": RGBCameraData(
                    timestamp=1234567890.0,
                    frame=np.ones((100, 100, 3), dtype=np.uint8),
                    extrinsics=np.eye(4, dtype=np.float16),
                    intrinsics=np.eye(3, dtype=np.float16),
                ),
            },
            DataType.JOINT_TORQUES: {
                "joint1": JointData(timestamp=1234567890.0, value=1.0),
            },
        },
    )


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_filters_to_input_embodiment_description_only(
    mock_policy_inference_class,
    mock_model_path,
    sample_sync_point_with_multiple_data_types,
):
    """Test _predict only includes data types from input_embodiment_description."""
    # Setup: Model only expects JOINT_POSITIONS and RGB_IMAGES
    input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names("joint1", "joint2"),
        DataType.RGB_IMAGES: _indexed_names("camera1"),
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: _indexed_names("joint1"),
    }

    # Create mock PolicyInference instance
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.output_embodiment_description = output_embodiment_description
    mock_policy.return_value = _mock_policy_output(output_embodiment_description)
    mock_policy_inference_class.return_value = mock_policy

    # Create DirectPolicy
    policy = DirectPolicy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_path=mock_model_path,
        org_id="test_org",
    )

    # Call _predict with sync point containing more data types than model expects
    policy._predict(sample_sync_point_with_multiple_data_types)

    # Verify that PolicyInference was called
    assert mock_policy.call_count == 1

    # Get the sync point that was passed to PolicyInference
    [called_sync_point] = mock_policy.call_args[0][0]

    # Verify only expected data types are present
    assert DataType.JOINT_POSITIONS in called_sync_point.data
    assert DataType.RGB_IMAGES in called_sync_point.data

    # Verify filtered out data types are NOT present
    assert DataType.JOINT_VELOCITIES not in called_sync_point.data
    assert DataType.JOINT_TORQUES not in called_sync_point.data

    # Verify the original sync point was mutated (data was filtered in place)
    assert DataType.JOINT_POSITIONS in sample_sync_point_with_multiple_data_types.data
    assert DataType.RGB_IMAGES in sample_sync_point_with_multiple_data_types.data
    assert (
        DataType.JOINT_VELOCITIES not in sample_sync_point_with_multiple_data_types.data
    )
    assert DataType.JOINT_TORQUES not in sample_sync_point_with_multiple_data_types.data

    # Verify the data content is preserved for filtered types
    assert (
        called_sync_point.data[DataType.JOINT_POSITIONS]["joint1"]
        == sample_sync_point_with_multiple_data_types.data[DataType.JOINT_POSITIONS][
            "joint1"
        ]
    )
    np.testing.assert_array_equal(
        called_sync_point.data[DataType.RGB_IMAGES]["camera1"].frame,
        sample_sync_point_with_multiple_data_types.data[DataType.RGB_IMAGES][
            "camera1"
        ].frame,
    )


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
@patch("neuracore.core.endpoint.get_latest_sync_point")
@patch("neuracore.core.endpoint.GlobalSingleton")
def test_predict_filters_when_sync_point_is_none(
    _mock_global_singleton,
    mock_get_latest_sync_point,
    mock_policy_inference_class,
    mock_model_path,
    sample_sync_point_with_multiple_data_types,
):
    """Test predict() filters the sync point it gathers when none is passed."""
    # Setup: Model only expects JOINT_POSITIONS
    input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names("joint1", "joint2"),
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: _indexed_names("joint1"),
    }

    # Mock get_latest_sync_point to return sync point with multiple data types
    mock_get_latest_sync_point.return_value = sample_sync_point_with_multiple_data_types

    # Create mock PolicyInference instance
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.output_embodiment_description = output_embodiment_description
    mock_policy.return_value = _mock_policy_output(output_embodiment_description)
    mock_policy_inference_class.return_value = mock_policy

    # Create DirectPolicy
    policy = DirectPolicy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_path=mock_model_path,
        org_id="test_org",
    )

    policy.predict()

    # Once at construction to start the robot consumer, once in predict()
    assert mock_get_latest_sync_point.call_count == 2

    # Verify that PolicyInference was called
    assert mock_policy.call_count == 1

    # Get the sync point that was passed to PolicyInference
    [called_sync_point] = mock_policy.call_args[0][0]

    # Verify only expected data types are present
    assert DataType.JOINT_POSITIONS in called_sync_point.data

    # Verify filtered out data types are NOT present
    assert DataType.JOINT_VELOCITIES not in called_sync_point.data
    assert DataType.RGB_IMAGES not in called_sync_point.data
    assert DataType.JOINT_TORQUES not in called_sync_point.data


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_filters_when_sync_point_missing_expected_data_types(
    mock_policy_inference_class,
    mock_model_path,
):
    """Test _predict skips missing model-required data types gracefully."""
    # Setup: Model expects JOINT_POSITIONS and RGB_IMAGES
    input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names("joint1"),
        DataType.RGB_IMAGES: _indexed_names("camera1"),
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: _indexed_names("joint1"),
    }

    # Create sync point with only JOINT_POSITIONS (missing RGB_IMAGES)
    sync_point = SynchronizedPoint(
        timestamp=1234567890.0,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp=1234567890.0, value=0.1),
            },
        },
    )

    # Create mock PolicyInference instance
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.output_embodiment_description = output_embodiment_description
    mock_policy.return_value = _mock_policy_output(output_embodiment_description)
    mock_policy_inference_class.return_value = mock_policy

    # Create DirectPolicy
    policy = DirectPolicy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_path=mock_model_path,
        org_id="test_org",
    )

    # Call _predict - should filter to only include JOINT_POSITIONS
    policy._predict(sync_point)

    # Get the sync point that was passed to PolicyInference
    [called_sync_point] = mock_policy.call_args[0][0]

    # Verify only available data type is present
    assert DataType.JOINT_POSITIONS in called_sync_point.data
    assert DataType.RGB_IMAGES not in called_sync_point.data


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_filters_with_empty_input_embodiment_description(
    mock_policy_inference_class,
    mock_model_path,
    sample_sync_point_with_multiple_data_types,
):
    """Test that _predict handles empty input_embodiment_description correctly."""
    # Setup: Model expects no inputs (edge case)
    input_embodiment_description = {}
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: {"0": "joint1"},
    }

    # Create mock PolicyInference instance
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.output_embodiment_description = output_embodiment_description
    mock_policy.return_value = _mock_policy_output(output_embodiment_description)
    mock_policy_inference_class.return_value = mock_policy

    # Create DirectPolicy
    policy = DirectPolicy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_path=mock_model_path,
        org_id="test_org",
    )

    # Call _predict
    policy._predict(sample_sync_point_with_multiple_data_types)

    # Get the sync point that was passed to PolicyInference
    [called_sync_point] = mock_policy.call_args[0][0]

    # Verify sync point has no data (all filtered out)
    assert len(called_sync_point.data) == 0


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_filters_preserves_all_sensors_for_selected_data_types(
    mock_policy_inference_class,
    mock_model_path,
):
    """Test that filtering preserves all sensors/labels for selected data types."""
    # Setup: Model expects JOINT_POSITIONS with multiple joints
    input_embodiment_description = {
        DataType.JOINT_POSITIONS: {0: "joint1", 1: "joint2", 2: "joint3"},
        DataType.RGB_IMAGES: {0: "camera1", 1: "camera2"},
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: {0: "joint1"},
    }

    # Create sync point with multiple sensors per data type
    sync_point = SynchronizedPoint(
        timestamp=1234567890.0,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp=1234567890.0, value=0.1),
                "joint2": JointData(timestamp=1234567890.0, value=0.2),
                "joint3": JointData(timestamp=1234567890.0, value=0.3),
            },
            DataType.RGB_IMAGES: {
                "camera1": RGBCameraData(
                    timestamp=1234567890.0,
                    frame=np.zeros((100, 100, 3), dtype=np.uint8),
                    extrinsics=np.eye(4, dtype=np.float16),
                    intrinsics=np.eye(3, dtype=np.float16),
                ),
                "camera2": RGBCameraData(
                    timestamp=1234567890.0,
                    frame=np.ones((100, 100, 3), dtype=np.uint8),
                    extrinsics=np.eye(4, dtype=np.float16),
                    intrinsics=np.eye(3, dtype=np.float16),
                ),
            },
            DataType.JOINT_VELOCITIES: {
                "joint1": JointData(timestamp=1234567890.0, value=0.01),
            },
        },
    )

    # Create mock PolicyInference instance
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.output_embodiment_description = output_embodiment_description
    mock_policy.return_value = _mock_policy_output(output_embodiment_description)
    mock_policy_inference_class.return_value = mock_policy

    # Create DirectPolicy
    policy = DirectPolicy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_path=mock_model_path,
        org_id="test_org",
    )

    # Call _predict
    policy._predict(sync_point)

    # Get the sync point that was passed to PolicyInference
    [called_sync_point] = mock_policy.call_args[0][0]

    # Verify all sensors for selected data types are preserved
    assert len(called_sync_point.data[DataType.JOINT_POSITIONS]) == 3
    assert "joint1" in called_sync_point.data[DataType.JOINT_POSITIONS]
    assert "joint2" in called_sync_point.data[DataType.JOINT_POSITIONS]
    assert "joint3" in called_sync_point.data[DataType.JOINT_POSITIONS]

    assert len(called_sync_point.data[DataType.RGB_IMAGES]) == 2
    assert "camera1" in called_sync_point.data[DataType.RGB_IMAGES]
    assert "camera2" in called_sync_point.data[DataType.RGB_IMAGES]

    # Verify filtered out data type is not present
    assert DataType.JOINT_VELOCITIES not in called_sync_point.data


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
@patch("neuracore.core.endpoint.get_latest_sync_point")
@patch("neuracore.core.endpoint.GlobalSingleton")
def test_predict_filters_multiple_streams_logged_scenario(
    _mock_global_singleton,
    mock_get_latest_sync_point,
    mock_policy_inference_class,
    mock_model_path,
):
    """Test filtering when multiple streams are logged but only a subset is selected.

    This simulates the real-world scenario where:
    1. Multiple data streams are logged (joint positions, velocities, images, etc.)
    2. Model only expects a subset (e.g., just joint positions and one camera)
    3. Only the expected subset should be passed to the model
    """
    # Setup: Model only expects JOINT_POSITIONS and one RGB camera
    input_embodiment_description = {
        DataType.JOINT_POSITIONS: {0: "arm_joint1", 1: "arm_joint2"},
        DataType.RGB_IMAGES: {0: "top_camera"},
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: {0: "arm_joint1", 1: "arm_joint2"},
    }

    # Create sync point simulating multiple logged streams
    sync_point_with_all_streams = SynchronizedPoint(
        timestamp=1234567890.0,
        data={
            DataType.JOINT_POSITIONS: {
                "arm_joint1": JointData(timestamp=1234567890.0, value=0.1),
                "arm_joint2": JointData(timestamp=1234567890.0, value=0.2),
            },
            DataType.JOINT_VELOCITIES: {
                "arm_joint1": JointData(timestamp=1234567890.0, value=0.01),
            },
            DataType.JOINT_TORQUES: {
                "arm_joint1": JointData(timestamp=1234567890.0, value=1.0),
            },
            DataType.RGB_IMAGES: {
                "top_camera": RGBCameraData(
                    timestamp=1234567890.0,
                    frame=np.zeros((100, 100, 3), dtype=np.uint8),
                    extrinsics=np.eye(4, dtype=np.float16),
                    intrinsics=np.eye(3, dtype=np.float16),
                ),
                "side_camera": RGBCameraData(
                    timestamp=1234567890.0,
                    frame=np.ones((100, 100, 3), dtype=np.uint8),
                    extrinsics=np.eye(4, dtype=np.float16),
                    intrinsics=np.eye(3, dtype=np.float16),
                ),
            },
            DataType.DEPTH_IMAGES: {
                "top_camera": (
                    DATA_TYPE_TO_NC_DATA_CLASS[DataType.DEPTH_IMAGES].sample()
                ),
            },
        },
    )

    # Mock get_latest_sync_point to return sync point with all streams
    mock_get_latest_sync_point.return_value = sync_point_with_all_streams

    # Create mock PolicyInference instance
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.output_embodiment_description = output_embodiment_description
    mock_policy.return_value = _mock_policy_output(output_embodiment_description)
    mock_policy_inference_class.return_value = mock_policy

    # Create DirectPolicy
    policy = DirectPolicy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_path=mock_model_path,
        org_id="test_org",
    )

    policy.predict()

    # Once at construction to start the robot consumer, once in predict()
    assert mock_get_latest_sync_point.call_count == 2

    # Verify that PolicyInference was called
    assert mock_policy.call_count == 1

    # Get the sync point that was passed to PolicyInference
    [called_sync_point] = mock_policy.call_args[0][0]

    # Verify only expected data types are present
    assert DataType.JOINT_POSITIONS in called_sync_point.data
    assert DataType.RGB_IMAGES in called_sync_point.data

    # Verify filtered out data types are NOT present
    assert DataType.JOINT_VELOCITIES not in called_sync_point.data
    assert DataType.JOINT_TORQUES not in called_sync_point.data
    assert DataType.DEPTH_IMAGES not in called_sync_point.data

    # Verify the original sync point was mutated
    assert DataType.JOINT_POSITIONS in sync_point_with_all_streams.data
    assert DataType.RGB_IMAGES in sync_point_with_all_streams.data
    assert DataType.JOINT_VELOCITIES not in sync_point_with_all_streams.data
    assert DataType.JOINT_TORQUES not in sync_point_with_all_streams.data
    assert DataType.DEPTH_IMAGES not in sync_point_with_all_streams.data

    # Verify all sensors for selected data types are preserved
    assert len(called_sync_point.data[DataType.JOINT_POSITIONS]) == 2
    assert "arm_joint1" in called_sync_point.data[DataType.JOINT_POSITIONS]
    assert "arm_joint2" in called_sync_point.data[DataType.JOINT_POSITIONS]

    assert (
        len(called_sync_point.data[DataType.RGB_IMAGES]) == 2
    )  # Both cameras preserved
    assert "top_camera" in called_sync_point.data[DataType.RGB_IMAGES]
    assert "side_camera" in called_sync_point.data[DataType.RGB_IMAGES]


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_filters_with_single_data_type(
    mock_policy_inference_class,
    mock_model_path,
    sample_sync_point_with_multiple_data_types,
):
    """Test filtering when model only expects a single data type."""
    # Setup: Model only expects RGB_IMAGES
    input_embodiment_description = {
        DataType.RGB_IMAGES: {0: "camera1", 1: "camera2"},
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: {0: "joint1"},
    }

    # Create mock PolicyInference instance
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.output_embodiment_description = output_embodiment_description
    mock_policy.return_value = _mock_policy_output(output_embodiment_description)
    mock_policy_inference_class.return_value = mock_policy

    # Create DirectPolicy
    policy = DirectPolicy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_path=mock_model_path,
        org_id="test_org",
    )

    # Call _predict
    policy._predict(sample_sync_point_with_multiple_data_types)

    # Get the sync point that was passed to PolicyInference
    [called_sync_point] = mock_policy.call_args[0][0]

    # Verify only RGB_IMAGES is present
    assert DataType.RGB_IMAGES in called_sync_point.data
    assert len(called_sync_point.data) == 1

    # Verify all other data types are filtered out
    assert DataType.JOINT_POSITIONS not in called_sync_point.data
    assert DataType.JOINT_VELOCITIES not in called_sync_point.data
    assert DataType.JOINT_TORQUES not in called_sync_point.data


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_connect_direct_policy_with_train_run(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
):
    """Test connecting to a direct in-process policy using a training run name."""
    nc.login(TEST_API_KEY)
    port = np.random.randint(8000, 9000)
    _setup_direct_policy_train_run_mocks(
        mock_auth_requests,
        mocked_org_id,
        port,
        job_id="job_direct_123",
        train_run_name="test_run_direct",
    )

    input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names(["joint1"]),
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: _indexed_names(["joint1"]),
    }

    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.return_value = {
        DataType.JOINT_TARGET_POSITIONS: {
            "joint1": BatchedJointData(value=torch.full((1, 1, 1), 0.1))
        }
    }
    mock_policy_inference_class.return_value = mock_policy

    direct_policy = nc.policy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        train_run_name="test_run_direct",
    )

    preds = direct_policy.predict(
        sync_point=SynchronizedPoint(
            timestamp=1234567890.0,
            data={
                DataType.JOINT_POSITIONS: {
                    "joint1": JointData(timestamp=1234567890.0, value=0.1),
                },
            },
        )
    )
    assert DataType.JOINT_TARGET_POSITIONS in preds
    assert "joint1" in preds[DataType.JOINT_TARGET_POSITIONS]

    assert mock_policy_inference_class.call_args.kwargs["job_id"] == "job_direct_123"


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_connect_direct_policy_with_model_file(
    mock_policy_inference_class,
    temp_config_dir,
    mock_model_mar,
    mock_auth_requests,
    reset_neuracore,
):
    """Test connecting to a direct in-process policy using a local model file."""
    nc.login(TEST_API_KEY)

    input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names(["joint1"]),
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: _indexed_names(["joint1"]),
    }

    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.return_value = {
        DataType.JOINT_TARGET_POSITIONS: {
            "joint1": BatchedJointData(value=torch.full((1, 1, 1), 0.1))
        }
    }
    mock_policy_inference_class.return_value = mock_policy

    direct_policy = nc.policy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_file=mock_model_mar,
    )

    sync_point = SynchronizedPoint(
        timestamp=1234567890.0,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp=1234567890.0, value=0.1),
            },
            DataType.JOINT_TARGET_POSITIONS: {
                "joint1": JointData(timestamp=1234567890.0, value=0.9),
            },
        },
    )

    preds = direct_policy.predict(sync_point=sync_point)
    assert preds == {
        DataType.JOINT_TARGET_POSITIONS: {
            "joint1": BatchedJointData(value=torch.full((1, 1, 1), 0.1))
        }
    }

    [called_sync_point] = mock_policy.call_args[0][0]
    assert set(called_sync_point.data.keys()) == {DataType.JOINT_POSITIONS}


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_merges_remote_node_data_into_sync_point(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
    mock_model_path,
):
    """Joints logged in this process merge with a camera logged on another node."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    patch_remote_node_data(lambda: remote_sync_point(remote_camera_data()))
    policy, mock_policy = _build_multi_node_policy(
        mock_policy_inference_class, mock_model_path
    )

    nc.log_joint_positions(positions={name: 0.5 for name in REMOTE_JOINT_NAMES})
    policy.predict()

    [called_sync_point] = mock_policy.call_args[0][0]
    assert set(called_sync_point.data) == {
        DataType.JOINT_POSITIONS,
        DataType.RGB_IMAGES,
    }
    assert set(called_sync_point.data[DataType.JOINT_POSITIONS]) == set(
        REMOTE_JOINT_NAMES
    )
    np.testing.assert_array_equal(
        called_sync_point.data[DataType.RGB_IMAGES][REMOTE_CAMERA_NAME].frame,
        REMOTE_FRAME,
    )


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_uses_only_remote_node_data_when_nothing_logged_locally(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
    mock_model_path,
):
    """The predicting process may contribute nothing and still get a full input."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    patch_remote_node_data(
        lambda: remote_sync_point(remote_joint_data(), remote_camera_data())
    )
    policy, mock_policy = _build_multi_node_policy(
        mock_policy_inference_class, mock_model_path
    )

    policy.predict()

    [called_sync_point] = mock_policy.call_args[0][0]
    assert set(called_sync_point.data) == set(
        MULTI_NODE_INPUT_EMBODIMENT_DESCRIPTION.keys()
    )
    assert set(called_sync_point.data[DataType.JOINT_POSITIONS]) == set(
        REMOTE_JOINT_NAMES
    )
    assert REMOTE_CAMERA_NAME in called_sync_point.data[DataType.RGB_IMAGES]


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_retries_until_remote_node_data_arrives(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
    monkeypatch,
    mock_model_path,
):
    """predict() waits for every input trace before running the model once."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)

    attempts = {"count": 0}

    def get_remote_data() -> SynchronizedPoint:
        # The camera node only starts delivering frames on the third attempt.
        attempts["count"] += 1
        payloads = [remote_joint_data()]
        if attempts["count"] >= 3:
            payloads.append(remote_camera_data())
        return remote_sync_point(*payloads)

    patch_remote_node_data(get_remote_data)
    policy, mock_policy = _build_multi_node_policy(
        mock_policy_inference_class, mock_model_path
    )
    monkeypatch.setattr("neuracore.core.endpoint.time.sleep", lambda _seconds: None)

    predictions = policy.predict(timeout=5)

    assert DataType.JOINT_TARGET_POSITIONS in predictions
    assert attempts["count"] == 3
    mock_policy.assert_called_once()
    [called_sync_point] = mock_policy.call_args[0][0]
    assert REMOTE_CAMERA_NAME in called_sync_point.data[DataType.RGB_IMAGES]


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_fails_immediately_with_zero_timeout_when_trace_missing(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
    mock_model_path,
):
    """A zero timeout polls once and names the traces that are still missing."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    consumer = patch_remote_node_data(lambda: remote_sync_point(remote_joint_data()))
    policy, mock_policy = _build_multi_node_policy(
        mock_policy_inference_class, mock_model_path
    )
    calls_after_init = consumer.calls

    with pytest.raises(
        InsufficientSynchronizedPointError,
        match=f"{DataType.RGB_IMAGES.value}:{REMOTE_CAMERA_NAME}",
    ):
        policy.predict(timeout=0)

    assert consumer.calls == calls_after_init + 1
    mock_policy.assert_not_called()


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_times_out_when_trace_never_arrives(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
    mock_model_path,
):
    """predict() polls until the timeout and then raises without running the model."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    consumer = patch_remote_node_data(lambda: remote_sync_point(remote_joint_data()))
    policy, mock_policy = _build_multi_node_policy(
        mock_policy_inference_class, mock_model_path
    )
    calls_after_init = consumer.calls

    with pytest.raises(InsufficientSynchronizedPointError, match="Timed out"):
        policy.predict(timeout=0.05)

    assert consumer.calls > calls_after_init + 1
    mock_policy.assert_not_called()


def test_predict_rejects_negative_timeout():
    with pytest.raises(ValueError, match="non-negative"):
        DirectPolicy.predict(MagicMock(), timeout=-1)


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_waits_until_stale_traces_are_refreshed(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    monkeypatch,
    mock_model_path,
):
    """predict() keeps polling while continuous traces are stale, then succeeds."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names(*REMOTE_JOINT_NAMES),
    }
    mock_policy.output_embodiment_description = MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION
    mock_policy.return_value = _mock_policy_output(
        MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION
    )
    mock_policy_inference_class.return_value = mock_policy
    policy = DirectPolicy(
        input_embodiment_description=mock_policy.input_embodiment_description,
        output_embodiment_description=MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION,
        model_path=mock_model_path,
        org_id="test_org",
        include_remote=False,
    )

    nc.log_joint_positions(
        positions={name: 0.5 for name in REMOTE_JOINT_NAMES},
        timestamp=time.time() - 2.0,
    )

    def refresh(_seconds: float) -> None:
        nc.log_joint_positions(positions={name: 0.5 for name in REMOTE_JOINT_NAMES})

    monkeypatch.setattr("neuracore.core.endpoint.time.sleep", refresh)

    predictions = policy.predict(timeout=5)

    assert DataType.JOINT_TARGET_POSITIONS in predictions
    mock_policy.assert_called_once()


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_times_out_when_traces_stay_stale(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    mock_model_path,
):
    """A zero timeout fails immediately when continuous traces are already stale."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names(*REMOTE_JOINT_NAMES),
    }
    mock_policy.output_embodiment_description = MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION
    mock_policy.return_value = _mock_policy_output(
        MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION
    )
    mock_policy_inference_class.return_value = mock_policy
    policy = DirectPolicy(
        input_embodiment_description=mock_policy.input_embodiment_description,
        output_embodiment_description=MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION,
        model_path=mock_model_path,
        org_id="test_org",
        include_remote=False,
    )

    nc.log_joint_positions(
        positions={name: 0.5 for name in REMOTE_JOINT_NAMES},
        timestamp=time.time() - 2.0,
    )

    with pytest.raises(InsufficientSynchronizedPointError, match="fresh traces"):
        policy.predict(timeout=0)

    mock_policy.assert_not_called()
    with pytest.raises(StaleSynchronizedPointError):
        nc.get_latest_sync_point(include_remote=False)


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
@patch("neuracore.core.endpoint.get_latest_sync_point")
def test_predict_without_sync_point_or_connected_robot_raises(
    mock_get_latest_sync_point,
    mock_policy_inference_class,
    reset_neuracore,
    mock_model_path,
):
    """predict() explains both ways to supply data when it has neither."""
    policy, mock_policy = _build_multi_node_policy(
        mock_policy_inference_class, mock_model_path
    )

    with pytest.raises(RobotError, match="did not pass a sync point to predict"):
        policy.predict()

    mock_get_latest_sync_point.assert_not_called()
    mock_policy.assert_not_called()


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_policy_init_starts_robot_consumer(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
    mock_model_path,
):
    """Constructing a policy reads remote data once so the consumer starts early."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    consumer = patch_remote_node_data(lambda: remote_sync_point())

    _build_multi_node_policy(mock_policy_inference_class, mock_model_path)

    assert consumer.calls == 1


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
@patch("neuracore.core.endpoint.get_latest_sync_point")
def test_policy_init_skips_robot_consumer_without_active_robot(
    mock_get_latest_sync_point,
    mock_policy_inference_class,
    reset_neuracore,
    mock_model_path,
):
    """A policy built without a connected robot doesn't try to read its data."""
    _build_multi_node_policy(mock_policy_inference_class, mock_model_path)

    mock_get_latest_sync_point.assert_not_called()


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_ignores_remote_node_data_when_include_remote_is_false(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
    mock_model_path,
):
    """include_remote=False never reads remote nodes, at init or in predict()."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    consumer = patch_remote_node_data(lambda: remote_sync_point(remote_camera_data()))
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names(*REMOTE_JOINT_NAMES),
    }
    mock_policy.return_value = _mock_policy_output(
        MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION
    )
    mock_policy_inference_class.return_value = mock_policy
    policy = DirectPolicy(
        input_embodiment_description=mock_policy.input_embodiment_description,
        output_embodiment_description=MULTI_NODE_OUTPUT_EMBODIMENT_DESCRIPTION,
        model_path=mock_model_path,
        org_id="test_org",
        include_remote=False,
    )

    nc.log_joint_positions(positions={name: 0.5 for name in REMOTE_JOINT_NAMES})
    policy.predict(timeout=0)

    assert consumer.calls == 0
    [called_sync_point] = mock_policy.call_args[0][0]
    assert set(called_sync_point.data) == {DataType.JOINT_POSITIONS}


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_ignores_remote_node_data_when_consume_live_data_disabled(
    mock_policy_inference_class,
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
    mock_model_path,
):
    """With live data consumption off, remote nodes are never consulted."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    consumer = patch_remote_node_data(
        lambda: remote_sync_point(remote_camera_data()), consume_enabled=False
    )
    policy, mock_policy = _build_multi_node_policy(
        mock_policy_inference_class, mock_model_path
    )

    nc.log_joint_positions(positions={name: 0.5 for name in REMOTE_JOINT_NAMES})
    # The camera only exists on a remote node, so the policy can never see it.
    with pytest.raises(InsufficientSynchronizedPointError, match=REMOTE_CAMERA_NAME):
        policy.predict(timeout=0)

    assert consumer.calls == 0
    mock_policy.assert_not_called()


def _joint_sync_point(timestamp: float, value: float = 0.0) -> SynchronizedPoint:
    return SynchronizedPoint(
        timestamp=timestamp,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp=timestamp, value=value),
            }
        },
    )


def _direct_policy_with_horizon(
    mock_policy_inference_class,
    mock_model_path,
    *,
    horizon: int,
    cache_observation_history: bool,
):
    input_embodiment_description = {
        DataType.JOINT_POSITIONS: _indexed_names("joint1"),
    }
    output_embodiment_description = {
        DataType.JOINT_TARGET_POSITIONS: _indexed_names("joint1"),
    }
    mock_policy = MagicMock()
    mock_policy.input_embodiment_description = input_embodiment_description
    mock_policy.output_embodiment_description = output_embodiment_description
    mock_policy.input_observation_horizon = horizon
    mock_policy.return_value = _mock_policy_output(output_embodiment_description)
    mock_policy_inference_class.return_value = mock_policy
    policy = DirectPolicy(
        input_embodiment_description=input_embodiment_description,
        output_embodiment_description=output_embodiment_description,
        model_path=mock_model_path,
        org_id="test_org",
        cache_observation_history=cache_observation_history,
    )
    return policy, mock_policy


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_errors_on_single_point_when_horizon_requires_buffer(
    mock_policy_inference_class,
    mock_model_path,
):
    policy, mock_policy = _direct_policy_with_horizon(
        mock_policy_inference_class,
        mock_model_path,
        horizon=3,
        cache_observation_history=False,
    )

    with pytest.raises(ValueError, match="input_observation_horizon"):
        policy.predict(sync_point=_joint_sync_point(0.0))
    mock_policy.assert_not_called()


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_rejects_explicit_list_of_wrong_length(
    mock_policy_inference_class,
    mock_model_path,
):
    policy, mock_policy = _direct_policy_with_horizon(
        mock_policy_inference_class,
        mock_model_path,
        horizon=3,
        cache_observation_history=False,
    )

    with pytest.raises(ValueError, match="input_observation_horizon"):
        policy.predict(sync_points=[_joint_sync_point(0.0), _joint_sync_point(0.1)])
    mock_policy.assert_not_called()


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_predict_rejects_positional_list(
    mock_policy_inference_class,
    mock_model_path,
):
    policy, mock_policy = _direct_policy_with_horizon(
        mock_policy_inference_class,
        mock_model_path,
        horizon=3,
        cache_observation_history=False,
    )
    points = [_joint_sync_point(0.1 * index) for index in range(3)]

    with pytest.raises(TypeError, match="sync_points"):
        policy.predict(points)
    mock_policy.assert_not_called()


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
def test_cache_observation_history_stacks_window_and_reset_clears_it(
    mock_policy_inference_class,
    mock_model_path,
):
    policy, mock_policy = _direct_policy_with_horizon(
        mock_policy_inference_class,
        mock_model_path,
        horizon=3,
        cache_observation_history=True,
    )
    original = _joint_sync_point(0.2, 7.0)

    policy.predict(sync_point=_joint_sync_point(0.0, 1.0))
    policy.predict(sync_point=_joint_sync_point(0.1, 2.0))
    policy.predict(sync_point=original)

    called = mock_policy.call_args[0][0]
    assert len(called) == 3
    assert [float(point.timestamp) for point in called] == [0.0, 0.1, 0.2]
    original.data[DataType.JOINT_POSITIONS]["joint1"].value = 99.0
    assert float(called[-1].data[DataType.JOINT_POSITIONS]["joint1"].value) == 7.0

    policy.reset()
    policy.predict(sync_point=_joint_sync_point(1.0, 4.0))
    after_reset = mock_policy.call_args[0][0]
    assert len(after_reset) == 3
    assert all(float(point.timestamp) == 1.0 for point in after_reset)


@patch("neuracore.ml.utils.policy_inference.PolicyInference")
@patch("neuracore.core.endpoint.get_latest_sync_point")
@patch("neuracore.core.endpoint.GlobalSingleton")
def test_predict_without_sync_point_stacks_live_window(
    _mock_global_singleton,
    mock_get_latest_sync_point,
    mock_policy_inference_class,
    mock_model_path,
):
    """predict() with no argument caches each live sync point into the window."""
    policy, mock_policy = _direct_policy_with_horizon(
        mock_policy_inference_class,
        mock_model_path,
        horizon=2,
        cache_observation_history=True,
    )
    mock_get_latest_sync_point.side_effect = [
        _joint_sync_point(0.0, 1.0),
        _joint_sync_point(0.1, 2.0),
    ]

    policy.predict()
    policy.predict()

    called = mock_policy.call_args[0][0]
    assert [float(point.timestamp) for point in called] == [0.0, 0.1]
    assert [
        float(point.data[DataType.JOINT_POSITIONS]["joint1"].value) for point in called
    ] == [1.0, 2.0]
