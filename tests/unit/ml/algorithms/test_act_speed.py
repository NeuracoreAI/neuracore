"""ACTSpeed predicts one CUSTOM_1D speed factor per horizon step."""

from typing import cast

import numpy as np
import pytest
import torch
from neuracore_types import (
    BatchedCustom1DData,
    CrossEmbodimentDescription,
    Custom1DDataStats,
    DataItemStats,
    DataType,
    ModelInitDescription,
)
from ordered_set import OrderedSet
from torch.utils.data import DataLoader

from neuracore.ml import BatchedInferenceInputs, BatchedTrainingSamples
from neuracore.ml.algorithms.act_speed.act_speed import ACTSpeed
from neuracore.ml.datasets.pytorch_dummy_dataset import PytorchDummyDataset
from neuracore.ml.utils.device_utils import get_default_device

BS = 2
DEVICE = get_default_device()
HORIZON = 5
INPUTS = OrderedSet([
    DataType.RGB_IMAGES,
    DataType.JOINT_POSITIONS,
])
OUTPUTS = OrderedSet([
    DataType.JOINT_TARGET_POSITIONS,
    DataType.CUSTOM_1D,
])
SMALL_MODEL = {
    "hidden_dim": 64,
    "num_encoder_layers": 1,
    "nheads": 4,
    "dim_feedforward": 128,
    "latent_dim": 32,
}


def _scalar_speed_stats() -> Custom1DDataStats:
    value = np.array([1.0], dtype=np.float32)
    return Custom1DDataStats(data=DataItemStats(mean=value))


def _dataset() -> PytorchDummyDataset:
    inputs: CrossEmbodimentDescription = {
        "robot_1": {data_type: {} for data_type in INPUTS}
    }
    outputs: CrossEmbodimentDescription = {
        "robot_1": {
            DataType.JOINT_TARGET_POSITIONS: {0: "joint1"},
            DataType.CUSTOM_1D: {0: "speed_factor"},
        }
    }
    return PytorchDummyDataset(
        num_samples=4,
        input_cross_embodiment_description=inputs,
        output_cross_embodiment_description=outputs,
        output_prediction_horizon=HORIZON,
    )


def _description(dataset: PytorchDummyDataset) -> ModelInitDescription:
    output_stats = dict(dataset.dataset_statistics["output"])
    output_stats[DataType.CUSTOM_1D] = [_scalar_speed_stats()]
    return ModelInitDescription(
        input_data_types=INPUTS,
        output_data_types=OUTPUTS,
        input_dataset_statistics=dataset.dataset_statistics["input"],
        output_dataset_statistics=output_stats,
        output_prediction_horizon=HORIZON,
    )


def _batch(dataset: PytorchDummyDataset) -> BatchedTrainingSamples:
    loader = DataLoader(
        dataset,
        batch_size=BS,
        collate_fn=dataset.collate_fn,
    )
    batch = cast(BatchedTrainingSamples, next(iter(loader)))
    batch.outputs[DataType.CUSTOM_1D] = [
        BatchedCustom1DData(data=torch.full((BS, HORIZON, 1), 1.5))
    ]
    batch.outputs_mask[DataType.CUSTOM_1D] = torch.ones(BS, 1)
    for data_type in batch.inputs_mask:
        batch.inputs_mask[data_type] = torch.ones_like(batch.inputs_mask[data_type])
    for data_type in batch.outputs_mask:
        batch.outputs_mask[data_type] = torch.ones_like(batch.outputs_mask[data_type])
    return batch.to(DEVICE)


def test_speed_head_forward_and_backward() -> None:
    dataset = _dataset()
    model = ACTSpeed(
        model_init_description=_description(dataset),
        **SMALL_MODEL,
    ).to(DEVICE)
    batch = _batch(dataset)

    model.eval()
    with torch.no_grad():
        output = model(
            BatchedInferenceInputs(
                inputs=batch.inputs,
                inputs_mask=batch.inputs_mask,
                batch_size=batch.batch_size,
            )
        )
    speed = cast(BatchedCustom1DData, output[DataType.CUSTOM_1D][0])
    assert speed.data.shape == (BS, HORIZON, 1)
    assert DataType.JOINT_TARGET_POSITIONS in output

    model.train()
    training_output = model.training_step(batch)
    assert training_output.losses["speed_l1_loss"].ndim == 0
    assert torch.isfinite(training_output.losses["speed_l1_loss"])
    assert torch.isfinite(training_output.metrics["speed_l1"])

    sum(training_output.losses.values()).backward()
    assert model.speed_head.weight.grad is not None
    assert torch.isfinite(model.speed_head.weight.grad).all()


def test_speed_factor_output_is_required() -> None:
    dataset = _dataset()
    description = _description(dataset)
    description.output_data_types = OrderedSet([DataType.JOINT_TARGET_POSITIONS])
    with pytest.raises(ValueError, match="CUSTOM_1D"):
        ACTSpeed(model_init_description=description, **SMALL_MODEL)


def test_speed_factor_must_be_a_single_float() -> None:
    dataset = _dataset()
    description = _description(dataset)
    wide = np.zeros(2, dtype=np.float32)
    description.output_dataset_statistics[DataType.CUSTOM_1D] = [
        Custom1DDataStats(data=DataItemStats(mean=wide))
    ]
    with pytest.raises(ValueError, match="single float"):
        ACTSpeed(model_init_description=description, **SMALL_MODEL)
