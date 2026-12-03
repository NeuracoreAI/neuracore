"""Model that only initializes when an org secret reaches its environment."""

import hashlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from neuracore_types import (
    BatchedJointData,
    BatchedNCData,
    DataType,
    GPUType,
    ModelInitDescription,
)

from neuracore.ml import (
    BatchedInferenceInputs,
    BatchedTrainingOutputs,
    BatchedTrainingSamples,
    NeuracoreModel,
)

# Filled in by test_org_secrets.py before upload.
SECRET_KEY = "__SECRET_KEY__"
EXPECTED_SHA256 = "__EXPECTED_SHA256__"

OUTPUT_DATA_TYPE = DataType.JOINT_TARGET_POSITIONS


def _check_secret() -> None:
    """Raise unless the secret env var holds the expected value."""
    value = os.environ.get(SECRET_KEY)
    if value is None:
        raise RuntimeError(f"{SECRET_KEY} is not set")
    # Compare hashes so the value itself is never in code, config or logs.
    if hashlib.sha256(value.encode()).hexdigest() != EXPECTED_SHA256:
        raise RuntimeError(f"{SECRET_KEY} does not have the expected value")


class SecretEnvModel(NeuracoreModel):
    """Predicts one learned constant per output joint."""

    def __init__(self, model_init_description: ModelInitDescription):
        super().__init__(model_init_description)
        _check_secret()
        num_joints = len(self.output_dataset_statistics[OUTPUT_DATA_TYPE])
        # Validation's sample targets are zero, so start at one to get a gradient.
        self.joint_targets = nn.Parameter(torch.ones(num_joints))

    @staticmethod
    def get_supported_input_data_types() -> set[DataType]:
        return {DataType.JOINT_POSITIONS}

    @staticmethod
    def get_supported_output_data_types() -> set[DataType]:
        return {DataType.JOINT_TARGET_POSITIONS}

    @staticmethod
    def get_supported_gpus() -> frozenset[GPUType]:
        return frozenset({GPUType.NVIDIA_TESLA_V100})

    def forward(
        self, batch: BatchedInferenceInputs
    ) -> dict[DataType, list[BatchedNCData]]:
        predictions = self._predict(batch.batch_size)
        return {OUTPUT_DATA_TYPE: [BatchedJointData(value=p) for p in predictions]}

    def training_step(self, batch: BatchedTrainingSamples) -> BatchedTrainingOutputs:
        predictions = self._predict(batch.batch_size)
        targets = [joint.value for joint in batch.outputs[OUTPUT_DATA_TYPE]]
        losses = [F.mse_loss(p, t) for p, t in zip(predictions, targets)]
        return BatchedTrainingOutputs(
            losses={"mse": torch.stack(losses).mean()}, metrics={}
        )

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        return [torch.optim.Adam(self.parameters(), lr=1e-3)]

    def _predict(self, batch_size: int) -> list[torch.Tensor]:
        """Return one (B, T, 1) tensor per output joint."""
        shape = (batch_size, self.output_prediction_horizon, 1)
        return [target.expand(shape) for target in self.joint_targets]
