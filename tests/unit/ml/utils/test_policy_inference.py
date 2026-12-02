"""Tests for policy inference."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from neuracore_types import (
    BatchedNCData,
    CrossEmbodimentDescription,
    DataType,
    JointData,
    SynchronizedPoint,
)

from neuracore.core.const import API_URL
from neuracore.ml.preprocessing.base import PreprocessingMethod
from neuracore.ml.utils.policy_inference import PolicyInference


def _make_policy_inference(
    output_embodiment_description: CrossEmbodimentDescription | None = None,
) -> PolicyInference:
    policy_inference = PolicyInference.__new__(PolicyInference)
    policy_inference.output_embodiment_description = output_embodiment_description or {}
    policy_inference.input_embodiment_description = {}
    policy_inference.input_preprocessing_config = {}
    policy_inference.org_id = "test_org"
    policy_inference.job_id = None
    policy_inference.device = torch.device("cpu")
    policy_inference.model = None
    policy_inference.input_dataset_statistics = {}
    policy_inference.prediction_horizon = 1
    policy_inference.input_observation_horizon = 1
    policy_inference.observation_frequency = 10.0
    policy_inference.model = SimpleNamespace(
        model_init_description=SimpleNamespace(
            input_data_types=[],
        )
    )
    return policy_inference


def test_validate_input_sync_point_accepts_mixed_string_and_enum_data_types() -> None:
    policy_inference = _make_policy_inference()
    policy_inference.model = SimpleNamespace(
        model_init_description=SimpleNamespace(
            input_data_types=[DataType.JOINT_POSITIONS, DataType.JOINT_VELOCITIES.value]
        )
    )

    sync_point = SynchronizedPoint(
        timestamp_us=123_000_000,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp_us=123_000_000, value=0.1),
            },
            DataType.JOINT_VELOCITIES: {
                "joint1": JointData(timestamp_us=123_000_000, value=0.2),
            },
        },
    )

    policy_inference._validate_input_sync_point(sync_point)


def test_validate_input_sync_point_raises_when_required_data_type_missing() -> None:
    policy_inference = _make_policy_inference()
    policy_inference.model = SimpleNamespace(
        model_init_description=SimpleNamespace(
            input_data_types=[DataType.JOINT_POSITIONS, DataType.JOINT_VELOCITIES.value]
        )
    )
    sync_point = SynchronizedPoint(
        timestamp_us=123_000_000,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp_us=123_000_000, value=0.1),
            },
        },
    )

    with pytest.raises(
        ValueError,
        match="SynchronizedPoint is missing required data types: JOINT_VELOCITIES",
    ):
        policy_inference._validate_input_sync_point(sync_point)


def test_preprocess_builds_inputs_and_masks_for_multiple_data_types() -> None:
    policy_inference = _make_policy_inference()
    policy_inference.input_embodiment_description = {
        DataType.JOINT_POSITIONS: {0: "joint1"},
        DataType.JOINT_VELOCITIES: {0: "joint1"},
    }
    policy_inference.input_dataset_statistics = {
        DataType.JOINT_POSITIONS: [{"joint1": {}}, {"joint2": {}}],
        DataType.JOINT_VELOCITIES: [{"joint1": {}}],
    }
    sync_point = SynchronizedPoint(
        timestamp_us=123_000_000,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp_us=123_000_000, value=0.1),
            },
            DataType.JOINT_VELOCITIES: {
                "joint1": JointData(timestamp_us=123_000_000, value=0.2),
            },
        },
    )

    batch = policy_inference._preprocess(sync_point)

    assert batch.batch_size == 1
    assert set(batch.inputs.keys()) == {
        DataType.JOINT_POSITIONS,
        DataType.JOINT_VELOCITIES,
    }
    assert batch.inputs_mask[DataType.JOINT_POSITIONS].tolist() == [[1.0, 0.0]]
    assert batch.inputs_mask[DataType.JOINT_VELOCITIES].tolist() == [[1.0]]
    assert len(batch.inputs[DataType.JOINT_POSITIONS]) == 2
    assert len(batch.inputs[DataType.JOINT_VELOCITIES]) == 1


def test_preprocess_pads_missing_cross_embodiment_indices() -> None:
    policy_inference = _make_policy_inference()
    policy_inference.input_embodiment_description = {
        DataType.JOINT_POSITIONS: {
            0: "joint1",
            1: "joint2",
        },
    }
    policy_inference.input_dataset_statistics = {
        DataType.JOINT_POSITIONS: [{"joint1": {}}, {"joint2": {}}, {"joint3": {}}],
    }
    sync_point = SynchronizedPoint(
        timestamp_us=123_000_000,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp_us=123_000_000, value=0.1),
                "joint2": JointData(timestamp_us=123_000_000, value=0.2),
            },
        },
    )

    batch = policy_inference._preprocess(sync_point)

    assert batch.inputs_mask[DataType.JOINT_POSITIONS].tolist() == [[1.0, 1.0, 0.0]]
    assert len(batch.inputs[DataType.JOINT_POSITIONS]) == 3
    joint_values = torch.cat(
        [joint.value for joint in batch.inputs[DataType.JOINT_POSITIONS]], dim=-1
    )
    assert joint_values.shape[-1] == 3
    assert joint_values[0, -1, 2].item() == 0.0


def test_preprocess_raises_when_statistics_for_data_type_missing() -> None:
    policy_inference = _make_policy_inference()
    policy_inference.input_embodiment_description = {
        DataType.JOINT_POSITIONS: {0: "joint1"},
    }
    policy_inference.input_dataset_statistics = {}
    sync_point = SynchronizedPoint(
        timestamp_us=123_000_000,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp_us=123_000_000, value=0.1),
            },
        },
    )

    with pytest.raises(
        ValueError,
        match=("Model was not trained with input statistics for "),
    ):
        policy_inference._preprocess(sync_point)


def test_preprocess_raises_when_received_items_exceed_training_limit() -> None:
    policy_inference = _make_policy_inference()
    policy_inference.input_embodiment_description = {
        DataType.JOINT_POSITIONS: {0: "joint1", 1: "joint2"},
    }
    policy_inference.input_dataset_statistics = {
        DataType.JOINT_POSITIONS: [{"joint1": {}}],
    }
    sync_point = SynchronizedPoint(
        timestamp_us=123_000_000,
        data={
            DataType.JOINT_POSITIONS: {
                "joint1": JointData(timestamp_us=123_000_000, value=0.1),
                "joint2": JointData(timestamp_us=123_000_000, value=0.2),
            },
        },
    )

    with pytest.raises(
        ValueError,
        match="Received 2 items for data type",
    ):
        policy_inference._preprocess(sync_point)


def test_init_loads_embodiments_from_archive_when_robot_id_provided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
            {"robot-1": {"JOINT_POSITIONS": {"0": "joint1"}}},
            {"robot-1": {"JOINT_TARGET_POSITIONS": {"0": "joint1"}}},
            {"JOINT_POSITIONS": []},
            {"JOINT_TARGET_POSITIONS": []},
        ),
    )

    inference = PolicyInference(
        input_embodiment_description=None,
        output_embodiment_description=None,
        input_preprocessing_config=None,
        model_file=Path("dummy.nc.zip"),
        org_id="org",
        robot_id="robot-1",
    )

    assert DataType.JOINT_POSITIONS in inference.input_embodiment_description
    assert DataType.JOINT_TARGET_POSITIONS in inference.output_embodiment_description


def test_init_raises_when_no_descriptions_and_no_robot_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = SimpleNamespace(
        eval=lambda: None,
        model_init_description=SimpleNamespace(
            input_dataset_statistics={},
            output_prediction_horizon=1,
        ),
    )
    monkeypatch.setattr(
        "neuracore.ml.utils.policy_inference.load_model_from_nc_archive",
        lambda model_file, device=None: (fake_model, {}, {}, {}, {}),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Must provide both input_embodiment_description and "
            "output_embodiment_description"
        ),
    ):
        PolicyInference(
            input_embodiment_description=None,
            output_embodiment_description=None,
            input_preprocessing_config=None,
            model_file=Path("dummy.nc.zip"),
            org_id="org",
        )


class _RgbOnlyMethod(PreprocessingMethod):
    @staticmethod
    def allowed_data_types() -> frozenset[DataType]:
        return frozenset({DataType.RGB_IMAGES})

    def __call__(
        self, data: BatchedNCData
    ) -> BatchedNCData:  # pragma: no cover - behavior irrelevant for validation
        return data


def test_init_raises_when_input_preprocessing_method_is_not_allowed_for_data_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
            {"robot-1": {"JOINT_POSITIONS": {"0": "joint1"}}},
            {"robot-1": {"JOINT_TARGET_POSITIONS": {"0": "joint1"}}},
            {DataType.JOINT_POSITIONS: []},
            {"JOINT_TARGET_POSITIONS": []},
        ),
    )

    with pytest.raises(
        ValueError,
        match="is not allowed for data type JOINT_POSITIONS",
    ):
        PolicyInference(
            input_embodiment_description=None,
            output_embodiment_description=None,
            input_preprocessing_config={DataType.JOINT_POSITIONS: [_RgbOnlyMethod()]},
            model_file=Path("dummy.nc.zip"),
            org_id="org",
            robot_id="robot-1",
        )


@pytest.fixture(autouse=True)
def _mock_auth(monkeypatch):
    """Patch get_auth so checkpoint-URL tests don't need real credentials."""
    monkeypatch.setattr(
        "neuracore.ml.utils.policy_inference.get_auth",
        lambda: SimpleNamespace(get_headers=lambda: {"Authorization": "Bearer test"}),
    )


def _checkpoint_urls_base(job_id: str) -> str:
    return f"{API_URL}/org/test_org/training/jobs/{job_id}"


class TestGetCheckpointUrl:
    def test_returns_signed_url_for_named_checkpoint(self, requests_mock):
        policy_inference = _make_policy_inference()
        policy_inference.job_id = "job123"
        requests_mock.get(
            f"{_checkpoint_urls_base('job123')}/checkpoint_url/checkpoint_5.pt",
            json={"url": "https://storage.example.com/signed"},
            status_code=200,
        )

        url = policy_inference._get_checkpoint_url("checkpoint_5.pt")

        assert url == "https://storage.example.com/signed"

    def test_raises_value_error_when_checkpoint_missing(self, requests_mock):
        policy_inference = _make_policy_inference()
        policy_inference.job_id = "job123"
        requests_mock.get(
            f"{_checkpoint_urls_base('job123')}/checkpoint_url/checkpoint_5.pt",
            status_code=404,
        )

        with pytest.raises(ValueError, match="checkpoint_5.pt"):
            policy_inference._get_checkpoint_url("checkpoint_5.pt")


class TestGetLatestCheckpointUrl:
    def test_returns_url_and_resolved_checkpoint_name(self, requests_mock):
        policy_inference = _make_policy_inference()
        policy_inference.job_id = "job123"
        requests_mock.get(
            f"{_checkpoint_urls_base('job123')}/latest_checkpoint_url",
            json={
                "url": "https://storage.example.com/signed",
                "checkpoint_name": "checkpoint_47.pt",
            },
            status_code=200,
        )

        url, checkpoint_name = policy_inference._get_latest_checkpoint_url()

        assert url == "https://storage.example.com/signed"
        assert checkpoint_name == "checkpoint_47.pt"

    def test_raises_value_error_when_no_checkpoints_exist(self, requests_mock):
        policy_inference = _make_policy_inference()
        policy_inference.job_id = "job123"
        requests_mock.get(
            f"{_checkpoint_urls_base('job123')}/latest_checkpoint_url",
            status_code=404,
        )

        with pytest.raises(ValueError, match="No checkpoints found"):
            policy_inference._get_latest_checkpoint_url()


def test_stack_observations_requires_exact_horizon() -> None:
    policy_inference = _make_policy_inference()
    policy_inference.input_observation_horizon = 3
    policy_inference.observation_frequency = 10.0
    policy_inference.input_embodiment_description = {
        DataType.JOINT_POSITIONS: {0: "j0"}
    }
    policy_inference.input_dataset_statistics = {DataType.JOINT_POSITIONS: [object()]}

    points = [
        SynchronizedPoint(
            timestamp=0.1 * index,
            data={
                DataType.JOINT_POSITIONS: {
                    "j0": JointData(timestamp=0.1 * index, value=float(index)),
                }
            },
        )
        for index in range(3)
    ]
    stacked = policy_inference.stack_observations(points)
    joint = stacked.inputs[DataType.JOINT_POSITIONS][0]
    assert joint.value.shape[1] == 3

    with pytest.raises(ValueError, match="input_observation_horizon"):
        policy_inference.stack_observations(points[:1])
