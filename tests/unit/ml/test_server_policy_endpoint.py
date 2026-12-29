"""Tests for server endpoint connection, deployment, and inference."""

import re
from typing import cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
import torch
from neuracore_types import BatchedJointData, BatchedNCData, DataType, SynchronizedPoint
from neuracore_types.endpoints.endpoint_requests import DeploymentRequest
from neuracore_types.training.training import GPUType

import neuracore as nc
from neuracore.core.const import API_URL
from neuracore.core.endpoint import EndpointError, Policy, ServerPolicy
from neuracore.core.utils.image_string_encoder import ImageStringEncoder
from tests.unit.conftest import TEST_API_KEY
from tests.unit.ml.conftest import (
    REMOTE_CAMERA_NAME,
    REMOTE_FRAME,
    REMOTE_GRIPPER_NAMES,
    remote_camera_data,
    remote_gripper_data,
    remote_sync_point,
)

B = 1
PREDICTION_HORIZON = 3
TEST_ROBOT_ID = "test_robot"
TEST_ROBOT_PAYLOAD = {"robot_id": "mock_robot_id", "has_urdf": True}


@pytest.fixture(autouse=True)
def daemon_confirms_test_robot_with_mocked_id(fake_registry) -> None:
    """connect_robot takes the robot id from the daemon, not the server mock."""
    fake_registry.robot_ids[TEST_ROBOT_ID] = TEST_ROBOT_PAYLOAD["robot_id"]


FAKE_PREDICTED_DATA: dict[DataType, dict[str, BatchedNCData]] = {
    DataType.JOINT_TARGET_POSITIONS: {
        "joint1": BatchedJointData(value=torch.full((B, PREDICTION_HORIZON, 1), 0.1)),
        "joint2": BatchedJointData(value=torch.full((B, PREDICTION_HORIZON, 1), 0.2)),
        "joint3": BatchedJointData(value=torch.full((B, PREDICTION_HORIZON, 1), 0.3)),
    }
}
FAKE_PREDICTED_DATA_JSON = {
    k: {name: data.model_dump(mode="json") for name, data in v.items()}
    for k, v in FAKE_PREDICTED_DATA.items()
}


def _indexed_names(names: list[str] | tuple[str, ...]) -> dict[int, str]:
    return {index: name for index, name in enumerate(names)}


def _login_and_connect_robot(mock_auth_requests, mocked_org_id: str) -> None:
    nc.login(TEST_API_KEY)
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/robots",
        json=TEST_ROBOT_PAYLOAD,
        status_code=200,
    )
    nc.connect_robot(TEST_ROBOT_ID)


def _mock_deploy_endpoint(mock_auth_requests, mocked_org_id: str) -> None:
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/deploy",
        json={"id": "endpoint_123", "name": "test_endpoint", "status": "deploying"},
        status_code=200,
    )


def _mock_training_job_metadata(mock_auth_requests, mocked_org_id: str) -> None:
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/training/jobs/job_123",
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


def _assert_deployed_embodiments_from_job_metadata(request_body: dict) -> None:
    assert request_body["input_embodiment_description"]["JOINT_POSITIONS"] == {
        "0": "joint1"
    }
    assert request_body["output_embodiment_description"]["JOINT_TARGET_POSITIONS"] == {
        "0": "joint1"
    }


def _local_server_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def _last_predict_sync_points(mock_auth_requests) -> list[dict]:
    body = mock_auth_requests.request_history[-1].json()
    assert isinstance(body, list) and body
    return body


def _mock_local_server_http(
    mock_auth_requests, port: int, *, predict: bool = False
) -> str:
    localhost = _local_server_url(port)
    mock_auth_requests.get(f"{localhost}/ping", status_code=200)
    if predict:
        mock_auth_requests.post(
            f"{localhost}/predict",
            json=FAKE_PREDICTED_DATA_JSON,
            status_code=200,
        )
    return localhost


def _setup_policy_local_server_train_run_mocks(
    mock_auth_requests, mocked_org_id: str, port: int, *, predict: bool = False
) -> str:
    localhost = _mock_local_server_http(mock_auth_requests, port, predict=predict)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/training/jobs",
        json=[{
            "id": "job_123",
            "name": "test_run",
            "status": "completed",
        }],
        status_code=200,
    )
    _mock_training_job_metadata(mock_auth_requests, mocked_org_id)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/training/jobs/job_123/model_url",
        json={"url": f"{localhost}/model.nc.zip", "train_run_name": "test_run"},
        status_code=200,
    )
    mock_auth_requests.get(
        f"{localhost}/model.nc.zip",
        content=b"dummy model content",
        status_code=200,
    )
    return localhost


def _patch_subprocess_for_local_server(
    monkeypatch, *, capture: bool = False
) -> list[list[str]]:
    captured_commands: list[list[str]] = []

    def popen(cmd, **kwargs):
        if capture:
            captured_commands.append(cmd)
        return mock_subprocess_popen(cmd, **kwargs)

    monkeypatch.setattr("subprocess.Popen", popen)
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: None)
    return captured_commands


def _assert_local_policy_passes_robot_id(
    local_endpoint, captured_commands: list[list[str]], expected_robot_id: str
) -> None:
    assert local_endpoint.robot_id == expected_robot_id
    cmd = captured_commands[0]
    robot_id_flag_index = cmd.index("--robot-id")
    assert cmd[robot_id_flag_index + 1] == expected_robot_id


def _log_default_inputs() -> None:
    nc.log_joint_positions(positions={"joint1": 0.5, "joint2": 0.5, "joint3": 0.5})
    nc.log_parallel_gripper_open_amounts(values={"left_arm": 0.5, "right_arm": 0.5})
    nc.log_rgb("top_camera", np.zeros((100, 100, 3), dtype=np.uint8))


def _assert_joint_prediction_matches_expected(
    predictions: dict[DataType, dict[str, BatchedNCData]],
) -> None:
    assert isinstance(predictions, dict)
    assert DataType.JOINT_TARGET_POSITIONS in predictions
    assert (
        predictions[DataType.JOINT_TARGET_POSITIONS].keys()
        == FAKE_PREDICTED_DATA[DataType.JOINT_TARGET_POSITIONS].keys()
    )
    prediction_values = [
        cast(BatchedJointData, batched_joint_data).value.numpy()
        for batched_joint_data in predictions[DataType.JOINT_TARGET_POSITIONS].values()
    ]
    expected_values = [
        cast(BatchedJointData, batched_joint_data).value.numpy()
        for batched_joint_data in FAKE_PREDICTED_DATA[
            DataType.JOINT_TARGET_POSITIONS
        ].values()
    ]
    assert np.array_equal(prediction_values, expected_values)


def _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id: str):
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints",
        json=[{"id": "test_endpoint_id", "name": "test_endpoint", "status": "active"}],
        status_code=200,
    )
    return nc.policy_remote_server("test_endpoint")


EMPTY_SYNC_POINT = SynchronizedPoint(timestamp=0.0)


class _StubPolicy(Policy):
    def __init__(self, predict_impl):
        super().__init__(include_remote=False)
        self._predict_impl = predict_impl

    def _predict(self, sync_point):
        return self._predict_impl(sync_point)


INPUT_EMBODIMENT_DESCRIPTION = {
    DataType.JOINT_POSITIONS: _indexed_names(["joint1", "joint2", "joint3"]),
    DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS: _indexed_names(["left_arm", "right_arm"]),
    DataType.RGB_IMAGES: _indexed_names(["top_camera"]),
}

OUTPUT_EMBODIMENT_DESCRIPTION = {
    DataType.JOINT_TARGET_POSITIONS: _indexed_names(["joint1", "joint2", "joint3"]),
    DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS: _indexed_names(["left_arm", "right_arm"]),
}


def mock_subprocess_popen(*args, **kwargs):
    """Mock subprocess.Popen for local endpoint tests."""

    class MockProcess:
        def __init__(self):
            self.stdout = None
            self.stderr = None
            self.pid = -1

        def terminate(self):
            pass

        def wait(self):
            pass

        def poll(self):
            pass

    return MockProcess()


def test_connect_remote_endpoint(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test connecting to a remote server endpoint."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)

    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )

    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)

    _log_default_inputs()

    _assert_joint_prediction_matches_expected(endpoint.predict())


def test_remote_endpoint_filters_sync_point_from_endpoint_input_description(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Remote endpoints should only receive data types declared in metadata."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)

    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints",
        json=[{
            "id": "test_endpoint_id",
            "name": "test_endpoint",
            "status": "active",
            "input_embodiment_description": {
                "JOINT_POSITIONS": {
                    "0": "joint1",
                    "1": "joint2",
                    "2": "joint3",
                }
            },
        }],
        status_code=200,
    )
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )

    endpoint = nc.policy_remote_server("test_endpoint")

    _log_default_inputs()

    endpoint.predict()

    request_body = _last_predict_sync_points(mock_auth_requests)
    assert len(request_body) == 1
    assert set(request_body[0]["data"]) == {"JOINT_POSITIONS"}
    assert set(request_body[0]["data"]["JOINT_POSITIONS"]) == {
        "joint1",
        "joint2",
        "joint3",
    }


def test_policy_predict_raises_for_negative_timeout():
    """Policy should reject timeout values < 0."""
    policy = _StubPolicy(lambda _sync_point: {})

    with pytest.raises(ValueError, match="Timeout must be a non-negative number."):
        policy.predict(sync_point=EMPTY_SYNC_POINT, timeout=-1)


def test_set_checkpoint_success(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Server policy should post epoch to set_checkpoint endpoint."""
    nc.login(TEST_API_KEY)
    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/set_checkpoint",
        json={},
        status_code=200,
    )

    endpoint.set_checkpoint(epoch=3)

    request_body = mock_auth_requests.request_history[-1].json()
    assert request_body == {"epoch": 3}


@pytest.mark.parametrize(
    "kwargs,error_message",
    [
        (
            {"checkpoint_file": "checkpoint.pt"},
            "Setting checkpoint by file is not supported in server policies.",
        ),
        ({"epoch": None}, "Must specify epoch to set checkpoint."),
        (
            {"epoch": -2},
            re.escape("Epoch must be -1 (last) or a non-negative integer."),
        ),
    ],
)
def test_set_checkpoint_validation_errors(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    kwargs,
    error_message,
):
    """set_checkpoint should validate epoch/checkpoint_file arguments."""
    nc.login(TEST_API_KEY)
    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)

    with pytest.raises(ValueError, match=error_message):
        endpoint.set_checkpoint(**kwargs)


def test_set_checkpoint_raises_endpoint_error_for_non_200_response(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """set_checkpoint should raise EndpointError when response is non-200."""
    nc.login(TEST_API_KEY)
    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/set_checkpoint",
        status_code=500,
        text="Internal Server Error",
    )

    with pytest.raises(
        EndpointError,
        match="Failed to set checkpoint: 500 - Internal Server Error",
    ):
        endpoint.set_checkpoint(epoch=1)


def test_set_checkpoint_raises_endpoint_error_for_connection_error(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    mock_session,
):
    """set_checkpoint should wrap requests ConnectionError in EndpointError."""
    nc.login(TEST_API_KEY)
    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)
    mock_session.post.side_effect = requests.exceptions.ConnectionError()
    with (
        patch(
            "neuracore.core.endpoint.thread_local_session", return_value=mock_session
        ),
        pytest.raises(
            EndpointError,
            match=(
                "Failed to connect to endpoint, please check your internet "
                "connection and try again."
            ),
        ),
    ):
        endpoint.set_checkpoint(epoch=1)


def test_set_checkpoint_raises_endpoint_error_for_request_exception(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    mock_session,
):
    """set_checkpoint should wrap generic RequestException in EndpointError."""
    nc.login(TEST_API_KEY)
    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)
    mock_session.post.side_effect = requests.exceptions.Timeout("timeout")
    with (
        patch(
            "neuracore.core.endpoint.thread_local_session", return_value=mock_session
        ),
        pytest.raises(EndpointError, match="Failed to set checkpoint: timeout"),
    ):
        endpoint.set_checkpoint(epoch=1)


def test_connect_nonexistent_remote_endpoint(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test connecting to a non-existent endpoint."""
    nc.login(TEST_API_KEY)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints",
        json=[],
        status_code=200,
    )

    # Attempt to connect to non-existent endpoint should raise an error
    with pytest.raises(
        Exception, match="No endpoint found with name: non_existent_endpoint"
    ):
        nc.policy_remote_server("non_existent_endpoint")


def test_connect_inactive_remote_endpoint(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test connecting to an inactive endpoint."""
    nc.login(TEST_API_KEY)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints",
        json=[
            {"id": "test_endpoint_id", "name": "test_endpoint", "status": "deploying"}
        ],
        status_code=200,
    )

    # Attempt to connect to inactive endpoint should raise an error
    with pytest.raises(Exception, match="Endpoint test_endpoint is not active"):
        nc.policy_remote_server("test_endpoint")


def test_connect_active_remote_endpoint_with_duplicate_name(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test connecting to active endpoint when duplicate names exist."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)

    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints",
        json=[
            {"id": "inactive_endpoint_id", "name": "test_endpoint", "status": "failed"},
            {"id": "active_endpoint_id", "name": "test_endpoint", "status": "active"},
        ],
        status_code=200,
    )
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/active_endpoint_id/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )

    endpoint = nc.policy_remote_server("test_endpoint")

    _log_default_inputs()

    _assert_joint_prediction_matches_expected(endpoint.predict())


def test_connect_multiple_active_remote_endpoints_with_duplicate_name(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test error when multiple active endpoints have the same name."""
    nc.login(TEST_API_KEY)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints",
        json=[
            {"id": "active_endpoint_1", "name": "test_endpoint", "status": "active"},
            {"id": "active_endpoint_2", "name": "test_endpoint", "status": "active"},
        ],
        status_code=200,
    )

    with pytest.raises(
        Exception, match="Multiple active endpoints found with name test_endpoint"
    ):
        nc.policy_remote_server("test_endpoint")


def test_connect_local_endpoint(
    temp_config_dir,
    mock_model_mar,
    reset_neuracore,
    monkeypatch,
    mock_auth_requests,
    mocked_org_id,
):
    """Test connecting to a local endpoint."""

    port = np.random.randint(8000, 9000)
    _mock_local_server_http(mock_auth_requests, port, predict=True)
    _patch_subprocess_for_local_server(monkeypatch)

    _login_and_connect_robot(mock_auth_requests, mocked_org_id)

    local_endpoint = nc.policy_local_server(
        input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
        output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
        model_file=mock_model_mar,
        port=port,
    )

    _log_default_inputs()

    _assert_joint_prediction_matches_expected(local_endpoint.predict())

    local_endpoint.disconnect()


def test_local_endpoint_filters_sync_point_from_input_description(
    temp_config_dir,
    mock_model_mar,
    reset_neuracore,
    monkeypatch,
    mock_auth_requests,
    mocked_org_id,
):
    """Local endpoints should only receive configured input data types."""
    port = np.random.randint(8000, 9000)
    _mock_local_server_http(mock_auth_requests, port, predict=True)
    _patch_subprocess_for_local_server(monkeypatch)

    _login_and_connect_robot(mock_auth_requests, mocked_org_id)

    local_endpoint = nc.policy_local_server(
        input_embodiment_description={
            DataType.JOINT_POSITIONS: _indexed_names(["joint1", "joint2", "joint3"]),
        },
        output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
        model_file=mock_model_mar,
        port=port,
    )

    _log_default_inputs()
    local_endpoint.predict()

    request_body = _last_predict_sync_points(mock_auth_requests)
    assert len(request_body) == 1
    assert set(request_body[0]["data"]) == {"JOINT_POSITIONS"}
    assert set(request_body[0]["data"]["JOINT_POSITIONS"]) == {
        "joint1",
        "joint2",
        "joint3",
    }

    local_endpoint.disconnect()


def test_deploy_model(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test model deployment."""
    nc.login(TEST_API_KEY)

    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/deploy",
        json={"id": "endpoint_123", "name": "test_endpoint", "status": "deploying"},
        status_code=200,
    )

    # Deploy model
    result = nc.deploy_model(
        job_id="job_123",
        name="test_endpoint",
        input_embodiment_description={
            DataType.RGB_IMAGES: _indexed_names(["top_camera"]),
            DataType.JOINT_POSITIONS: _indexed_names(["joint1", "joint2", "joint3"]),
        },
        output_embodiment_description={
            DataType.JOINT_TARGET_POSITIONS: _indexed_names(
                ["joint1", "joint2", "joint3"]
            ),
        },
    )

    # Verify result
    assert result is not None
    assert result["id"] == "endpoint_123"
    assert result["name"] == "test_endpoint"
    assert result["status"] == "deploying"
    request_body = mock_auth_requests.request_history[-1].json()
    assert request_body["input_embodiment_description"]["RGB_IMAGES"] == {
        "0": "top_camera"
    }
    assert request_body["input_embodiment_description"]["JOINT_POSITIONS"] == {
        "0": "joint1",
        "1": "joint2",
        "2": "joint3",
    }
    assert request_body["output_embodiment_description"]["JOINT_TARGET_POSITIONS"] == {
        "0": "joint1",
        "1": "joint2",
        "2": "joint3",
    }
    assert request_body == DeploymentRequest(
        training_id="job_123",
        name="test_endpoint",
        input_embodiment_description={
            DataType.RGB_IMAGES: _indexed_names(["top_camera"]),
            DataType.JOINT_POSITIONS: _indexed_names(["joint1", "joint2", "joint3"]),
        },
        output_embodiment_description={
            DataType.JOINT_TARGET_POSITIONS: _indexed_names(
                ["joint1", "joint2", "joint3"]
            ),
        },
        config={"gpu_type": GPUType.NVIDIA_TESLA_V100},
    ).model_dump(mode="json")


def test_deploy_model_includes_ttl_and_default_config(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test model deployment serializes ttl and the default config."""
    nc.login(TEST_API_KEY)
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/deploy",
        json={"id": "endpoint_123", "name": "test_endpoint", "status": "deploying"},
        status_code=200,
    )

    nc.deploy_model(
        job_id="job_123",
        name="test_endpoint",
        input_embodiment_description={
            DataType.RGB_IMAGES: _indexed_names(["top_camera"]),
        },
        output_embodiment_description={
            DataType.JOINT_TARGET_POSITIONS: _indexed_names(["joint1"]),
        },
        ttl=1800,
    )

    request_body = mock_auth_requests.request_history[-1].json()
    assert request_body["ttl"] == 1800
    assert (
        request_body["config"]
        == DeploymentRequest(
            training_id="job_123",
            name="test_endpoint",
            ttl=1800,
            input_embodiment_description={
                DataType.RGB_IMAGES: _indexed_names(["top_camera"]),
            },
            output_embodiment_description={
                DataType.JOINT_TARGET_POSITIONS: _indexed_names(["joint1"]),
            },
            config={"gpu_type": GPUType.NVIDIA_TESLA_V100},
        ).model_dump(mode="json")["config"]
    )


def test_get_remote_endpoint_status(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test getting endpoint status."""
    nc.login(TEST_API_KEY)

    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/endpoint_123",
        json={"id": "endpoint_123", "name": "test_endpoint", "status": "active"},
        status_code=200,
    )

    # Get status
    status = nc.get_endpoint_status("endpoint_123")

    # Verify status
    assert status == "active"


def test_delete_remote_endpoint(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test deleting an endpoint."""
    nc.login(TEST_API_KEY)

    mock_auth_requests.delete(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/endpoint_123",
        status_code=200,
    )

    # Delete endpoint (should not raise exception)
    nc.delete_endpoint("endpoint_123")

    # Verify the delete request was made
    assert mock_auth_requests.called
    assert mock_auth_requests.request_history[-1].method == "DELETE"
    assert (
        mock_auth_requests.request_history[-1].url
        == f"{API_URL}/org/{mocked_org_id}/models/endpoints/endpoint_123"
    )


def test_deploy_model_failure(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Test handling of deployment failures."""
    nc.login(TEST_API_KEY)

    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/deploy",
        status_code=500,
        text="Internal Server Error",
    )

    # Attempt to deploy should raise an exception
    with pytest.raises(ValueError, match="Error deploying model"):
        nc.deploy_model(
            job_id="job_123",
            name="test_endpoint",
            input_embodiment_description={
                DataType.RGB_IMAGES: _indexed_names(["top_camera"]),
                DataType.JOINT_POSITIONS: _indexed_names(
                    ["joint1", "joint2", "joint3"]
                ),
            },
            output_embodiment_description={
                DataType.JOINT_TARGET_POSITIONS: _indexed_names(
                    ["joint1", "joint2", "joint3"]
                ),
            },
        )


def test_deploy_model_endpoint_name_conflict_shows_backend_detail(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Deployment name conflicts should surface a clear terminal error."""
    nc.login(TEST_API_KEY)

    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/deploy",
        status_code=409,
        json={
            "detail": {
                "error": "Endpoint with name test_endpoint already exists",
            }
        },
    )

    with pytest.raises(
        ValueError,
        match="Error deploying model: Endpoint with name test_endpoint already exists",
    ):
        nc.deploy_model(
            job_id="job_123",
            name="test_endpoint",
            input_embodiment_description={
                DataType.RGB_IMAGES: _indexed_names(["top_camera"]),
            },
            output_embodiment_description={
                DataType.JOINT_TARGET_POSITIONS: _indexed_names(["joint1"]),
            },
        )


def test_deploy_model_loads_embodiments_from_job_metadata_for_robot_id(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Deploy model should load embodiments from job metadata when robot_id is set."""
    nc.login(TEST_API_KEY)
    _mock_deploy_endpoint(mock_auth_requests, mocked_org_id)
    _mock_training_job_metadata(mock_auth_requests, mocked_org_id)

    result = nc.deploy_model(
        job_id="job_123",
        name="test_endpoint",
        robot_id=TEST_ROBOT_PAYLOAD["robot_id"],
    )

    assert result["id"] == "endpoint_123"
    _assert_deployed_embodiments_from_job_metadata(
        mock_auth_requests.request_history[-1].json()
    )


def test_deploy_model_loads_embodiments_from_job_metadata_for_robot_name(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Deploy model should resolve robot_name and load job metadata embodiments."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    _mock_deploy_endpoint(mock_auth_requests, mocked_org_id)
    _mock_training_job_metadata(mock_auth_requests, mocked_org_id)

    result = nc.deploy_model(
        job_id="job_123",
        name="test_endpoint",
        robot_name=TEST_ROBOT_ID,
    )

    assert result["id"] == "endpoint_123"
    _assert_deployed_embodiments_from_job_metadata(
        mock_auth_requests.request_history[-1].json()
    )


def test_deploy_model_loads_embodiments_from_job_metadata_for_active_robot(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Deploy model should use the active robot when no robot selector is provided."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    _mock_deploy_endpoint(mock_auth_requests, mocked_org_id)
    _mock_training_job_metadata(mock_auth_requests, mocked_org_id)

    result = nc.deploy_model(
        job_id="job_123",
        name="test_endpoint",
    )

    assert result["id"] == "endpoint_123"
    _assert_deployed_embodiments_from_job_metadata(
        mock_auth_requests.request_history[-1].json()
    )


def test_deploy_model_raises_when_missing_embodiments_and_robot_selector(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Deploy model requires embodiments or a robot_id/robot_name."""
    nc.login(TEST_API_KEY)
    with pytest.raises(ValueError, match="Missing input_embodiment_description"):
        nc.deploy_model(
            job_id="job_123",
            name="test_endpoint",
        )


def test_policy_local_server_loads_embodiments_from_job_metadata_for_robot_id(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id, monkeypatch
):
    """Local server should pass robot_id to the server when embodiments are omitted."""
    nc.login(TEST_API_KEY)
    port = np.random.randint(8000, 9000)
    _setup_policy_local_server_train_run_mocks(mock_auth_requests, mocked_org_id, port)
    captured_commands = _patch_subprocess_for_local_server(monkeypatch, capture=True)

    local_endpoint = nc.policy_local_server(
        train_run_name="test_run",
        port=port,
        robot_id=TEST_ROBOT_PAYLOAD["robot_id"],
    )
    try:
        _assert_local_policy_passes_robot_id(
            local_endpoint,
            captured_commands,
            TEST_ROBOT_PAYLOAD["robot_id"],
        )
    finally:
        local_endpoint.disconnect()


def test_policy_local_server_loads_embodiments_from_job_metadata_for_robot_name(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id, monkeypatch
):
    """Local server should resolve robot_name and pass robot_id to the server."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    port = np.random.randint(8000, 9000)
    _setup_policy_local_server_train_run_mocks(mock_auth_requests, mocked_org_id, port)
    captured_commands = _patch_subprocess_for_local_server(monkeypatch, capture=True)

    local_endpoint = nc.policy_local_server(
        train_run_name="test_run",
        port=port,
        robot_name=TEST_ROBOT_ID,
    )
    try:
        _assert_local_policy_passes_robot_id(
            local_endpoint,
            captured_commands,
            TEST_ROBOT_PAYLOAD["robot_id"],
        )
    finally:
        local_endpoint.disconnect()


def test_policy_local_server_loads_embodiments_from_job_metadata_for_active_robot(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id, monkeypatch
):
    """Local server should use the active robot when no robot selector is provided."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    port = np.random.randint(8000, 9000)
    _setup_policy_local_server_train_run_mocks(mock_auth_requests, mocked_org_id, port)
    captured_commands = _patch_subprocess_for_local_server(monkeypatch, capture=True)

    local_endpoint = nc.policy_local_server(
        train_run_name="test_run",
        port=port,
    )
    try:
        _assert_local_policy_passes_robot_id(
            local_endpoint,
            captured_commands,
            TEST_ROBOT_PAYLOAD["robot_id"],
        )
    finally:
        local_endpoint.disconnect()


def test_policy_local_server_raises_when_missing_embodiments_and_robot_selector(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    """Local server requires embodiments or a robot_id/robot_name/active robot."""
    nc.login(TEST_API_KEY)
    with pytest.raises(ValueError, match="Missing input_embodiment_description"):
        nc.policy_local_server(train_run_name="test_run")


def test_connect_local_endpoint_with_train_run(
    temp_config_dir, mock_auth_requests, reset_neuracore, monkeypatch, mocked_org_id
):
    """Test connecting to a local endpoint using a training run name."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    port = np.random.randint(8000, 9000)
    _setup_policy_local_server_train_run_mocks(
        mock_auth_requests, mocked_org_id, port, predict=True
    )
    _patch_subprocess_for_local_server(monkeypatch)

    # Connect using train run name
    local_endpoint = nc.policy_local_server(
        input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
        output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
        train_run_name="test_run",
        port=port,
    )
    _log_default_inputs()

    _assert_joint_prediction_matches_expected(local_endpoint.predict())

    local_endpoint.disconnect()


def test_connect_local_endpoint_invalid_args(
    temp_config_dir, mock_auth_requests, reset_neuracore
):
    """Test connecting to a local endpoint with invalid arguments."""
    nc.login(TEST_API_KEY)

    with pytest.raises(
        ValueError, match="Cannot specify both train_run_name and model_file"
    ):
        nc.policy_local_server(
            input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
            output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
            model_file="model.nc.zip",
            train_run_name="test_run",
        )

    with pytest.raises(
        ValueError, match="Must specify either train_run_name or model_file"
    ):
        nc.policy_local_server(
            input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
            output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
        )


def test_remote_endpoint_sends_remote_node_data_in_predict_request(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    patch_remote_node_data,
):
    """Data logged on other nodes must survive serialization onto the wire."""
    _login_and_connect_robot(mock_auth_requests, mocked_org_id)
    patch_remote_node_data(
        lambda: remote_sync_point(remote_camera_data(), remote_gripper_data())
    )
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )
    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)

    # Only the joints come from this process; the camera and grippers are
    # contributed by other nodes.
    nc.log_joint_positions(positions={"joint1": 0.5, "joint2": 0.5, "joint3": 0.5})

    _assert_joint_prediction_matches_expected(endpoint.predict())

    request_body = _last_predict_sync_points(mock_auth_requests)
    assert len(request_body) == 1
    point = request_body[0]
    assert set(point["data"]) == {
        "JOINT_POSITIONS",
        "RGB_IMAGES",
        "PARALLEL_GRIPPER_OPEN_AMOUNTS",
    }
    assert set(point["data"]["JOINT_POSITIONS"]) == {
        "joint1",
        "joint2",
        "joint3",
    }
    assert set(point["data"]["PARALLEL_GRIPPER_OPEN_AMOUNTS"]) == set(
        REMOTE_GRIPPER_NAMES
    )
    # Frames are transmitted as PNG data URIs, not raw arrays.
    encoded_frame = point["data"]["RGB_IMAGES"][REMOTE_CAMERA_NAME]["frame"]
    assert encoded_frame.startswith("data:image/png;base64,")
    np.testing.assert_array_equal(
        ImageStringEncoder.decode_image(encoded_frame), REMOTE_FRAME
    )


def _joint_sync_point(timestamp: float, value: float = 0.0) -> SynchronizedPoint:
    from neuracore_types import JointData

    return SynchronizedPoint(
        timestamp=timestamp,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp=timestamp, value=value),
            }
        },
    )


def test_remote_endpoint_posts_a_json_array_when_horizon_is_greater_than_one(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    nc.login(TEST_API_KEY)
    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/model_info",
        json={"input_observation_horizon": 3, "frequency": 10.0},
        status_code=200,
    )
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )
    points = [_joint_sync_point(0.1 * index) for index in range(3)]

    endpoint.predict(sync_points=points)

    request_body = _last_predict_sync_points(mock_auth_requests)
    assert len(request_body) == 3


def test_remote_endpoint_errors_on_single_point_when_horizon_requires_list(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    nc.login(TEST_API_KEY)
    endpoint = _connect_test_remote_endpoint(mock_auth_requests, mocked_org_id)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/model_info",
        json={"input_observation_horizon": 3, "frequency": 10.0},
        status_code=200,
    )
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )

    with pytest.raises(ValueError, match="input_observation_horizon"):
        endpoint.predict(sync_point=_joint_sync_point(0.0))
    posted = [
        request
        for request in mock_auth_requests.request_history
        if request.method == "POST" and request.url.rstrip("/").endswith("/predict")
    ]
    assert posted == []


def test_remote_endpoint_cache_observation_history_posts_assembled_window(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    nc.login(TEST_API_KEY)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints",
        json=[{"id": "test_endpoint_id", "name": "test_endpoint", "status": "active"}],
        status_code=200,
    )
    endpoint = nc.policy_remote_server("test_endpoint", cache_observation_history=True)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/model_info",
        json={"input_observation_horizon": 3, "frequency": 10.0},
        status_code=200,
    )
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )

    endpoint.predict(sync_point=_joint_sync_point(0.0, 1.0))
    request_body = _last_predict_sync_points(mock_auth_requests)
    assert len(request_body) == 3
    assert all(point["timestamp"] == 0.0 for point in request_body)


def test_remote_clients_share_horizon_and_keep_separate_histories(
    temp_config_dir, mock_auth_requests, reset_neuracore, mocked_org_id
):
    nc.login(TEST_API_KEY)
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints",
        json=[{"id": "test_endpoint_id", "name": "test_endpoint", "status": "active"}],
        status_code=200,
    )
    mock_auth_requests.get(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/model_info",
        json={"input_observation_horizon": 3, "frequency": 10.0},
        status_code=200,
    )
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/models/endpoints/test_endpoint_id/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )
    client_a = nc.policy_remote_server("test_endpoint", cache_observation_history=True)
    client_b = nc.policy_remote_server("test_endpoint", cache_observation_history=True)

    client_a.predict(sync_point=_joint_sync_point(0.0, 1.0))
    client_b.predict(sync_point=_joint_sync_point(1.0, 2.0))

    assert client_a._input_observation_horizon == 3
    assert client_b._input_observation_horizon == 3
    assert client_a._observation_history is not client_b._observation_history
    assert all(
        point.timestamp == 0.0 for point in client_a._observation_history.window()
    )
    assert all(
        point.timestamp == 1.0 for point in client_b._observation_history.window()
    )
    model_info_gets = [
        request
        for request in mock_auth_requests.request_history
        if request.method == "GET" and request.url.rstrip("/").endswith("/model_info")
    ]
    assert len(model_info_gets) == 2


def test_policy_remote_server_connects_by_url_without_cloud_lookup(
    mock_auth_requests, reset_neuracore
):
    base_url = "http://192.168.1.10:8080"
    mock_auth_requests.get(
        f"{base_url}/model_info",
        json={"input_observation_horizon": 3, "frequency": 10.0},
        status_code=200,
    )
    mock_auth_requests.post(
        f"{base_url}/predict",
        json=FAKE_PREDICTED_DATA_JSON,
        status_code=200,
    )
    client_a = nc.policy_remote_server(
        base_url=base_url + "/", cache_observation_history=True
    )
    client_b = nc.policy_remote_server(
        base_url=base_url, cache_observation_history=True
    )
    assert client_a._base_url == base_url
    assert client_b._base_url == base_url

    client_a.predict(sync_point=_joint_sync_point(0.0, 1.0))
    request_body = _last_predict_sync_points(mock_auth_requests)
    assert len(request_body) == 3
    assert all(point["timestamp"] == 0.0 for point in request_body)

    client_b.predict(sync_point=_joint_sync_point(1.0, 2.0))

    assert client_a._input_observation_horizon == 3
    assert client_b._input_observation_horizon == 3
    assert client_a._observation_history is not client_b._observation_history
    assert all(
        point.timestamp == 0.0 for point in client_a._observation_history.window()
    )
    assert all(
        point.timestamp == 1.0 for point in client_b._observation_history.window()
    )
    model_info_gets = [
        request
        for request in mock_auth_requests.request_history
        if request.method == "GET" and request.url.rstrip("/").endswith("/model_info")
    ]
    endpoint_lists = [
        request
        for request in mock_auth_requests.request_history
        if request.url.rstrip("/").endswith("/models/endpoints")
    ]
    assert len(model_info_gets) == 2
    assert endpoint_lists == []


def _model_info_response(
    status_code: int, payload: bytes | None = None
) -> requests.Response:
    """Build a model_info HTTP response for a direct ServerPolicy test."""
    response = requests.Response()
    response.status_code = status_code
    response.url = "http://endpoint.test/model_info"
    response.reason = "status"
    if payload is not None:
        response._content = payload
        response.headers["Content-Type"] = "application/json"
    return response


@patch("neuracore.core.endpoint.thread_local_session")
def test_model_info_outage_is_retried_and_a_missing_route_is_cached(mock_session):
    """Only a 404 is remembered as one observation. A 5xx is tried again."""
    session = MagicMock()
    mock_session.return_value = session
    session.get.side_effect = [
        _model_info_response(500),
        _model_info_response(
            200,
            b'{"input_observation_horizon": 3, "input_observation_stride": 2}',
        ),
    ]
    policy = ServerPolicy(base_url="http://endpoint.test", include_remote=False)

    policy._ensure_observation_horizon()
    assert policy._horizon_loaded is False

    policy._ensure_observation_horizon()
    assert policy._horizon_loaded is True
    assert policy._input_observation_horizon == 3
    assert policy._input_observation_stride == 2
    assert session.get.call_count == 2

    policy._ensure_observation_horizon()
    assert session.get.call_count == 2

    missing = ServerPolicy(base_url="http://endpoint.test", include_remote=False)
    session.get.side_effect = [_model_info_response(404)]
    session.get.reset_mock()
    missing._ensure_observation_horizon()
    assert missing._horizon_loaded is True
    assert missing._input_observation_horizon == 1
    missing._ensure_observation_horizon()
    assert session.get.call_count == 1
