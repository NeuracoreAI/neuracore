"""Tests for how algorithm validation records unused trainable parameters.

Multi-GPU training with DistributedDataParallel fails on trainable parameters
that the loss does not reach, unless it searches for them on every step.
Validation records them so training can choose the faster setting when it is
safe.
"""

import textwrap
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from neuracore.ml.utils.validate import (
    AlgorithmCheck,
    find_unused_parameter_names,
    run_validation,
)

MODEL_WITH_UNUSED_LAYER = textwrap.dedent(
    '''
    """Identity model with one layer the loss never reaches."""

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from neuracore_types import DataType, GPUType, ModelInitDescription

    from neuracore.ml import (
        BatchedInferenceInputs,
        BatchedTrainingOutputs,
        BatchedTrainingSamples,
        NeuracoreModel,
    )


    class ModelWithUnusedLayer(NeuracoreModel):
        """y = x, plus a layer that is built but never called."""

        def __init__(self, model_init_description: ModelInitDescription):
            super().__init__(model_init_description)
            self.offset = nn.Parameter(torch.ones(1))
            self.unused_head = nn.Linear(2, 2)
            self.frozen_unused_head = nn.Linear(2, 2)
            self.frozen_unused_head.requires_grad_(False)

        @staticmethod
        def get_supported_input_data_types() -> set[DataType]:
            return {DataType.JOINT_POSITIONS}

        @staticmethod
        def get_supported_output_data_types() -> set[DataType]:
            return {DataType.JOINT_POSITIONS}

        @staticmethod
        def get_supported_gpus() -> frozenset[GPUType]:
            return frozenset({GPUType.NVIDIA_TESLA_V100})

        def forward(self, batch: BatchedInferenceInputs) -> dict:
            return {
                data_type: batch.inputs[data_type]
                for data_type in self.output_data_types
            }

        def training_step(
            self, batch: BatchedTrainingSamples
        ) -> BatchedTrainingOutputs:
            return BatchedTrainingOutputs(
                losses={"anchor": self.offset.square().squeeze()}, metrics={}
            )

        def configure_optimizers(self) -> list[torch.optim.Optimizer]:
            return [torch.optim.Adam(self.parameters(), lr=1e-3)]
'''
)


class TwoHeadModel(nn.Module):
    """A model whose second head the loss can skip."""

    def __init__(self):
        super().__init__()
        self.used_head = nn.Linear(2, 2)
        self.unused_head = nn.Linear(2, 2)
        self.frozen_head = nn.Linear(2, 2)
        self.frozen_head.requires_grad_(False)


def test_find_unused_parameter_names_lists_trainable_parameters_without_gradient():
    model = TwoHeadModel()

    model.used_head(torch.ones(1, 2)).sum().backward()

    assert find_unused_parameter_names(model) == [
        "unused_head.weight",
        "unused_head.bias",
    ]


def test_find_unused_parameter_names_counts_zero_gradient_as_used():
    model = TwoHeadModel()

    # Multiplying by zero still puts the parameters in the autograd graph,
    # which is all DDP needs.
    loss = (
        model.used_head(torch.ones(1, 2)).sum()
        + 0 * model.unused_head(torch.ones(1, 2)).sum()
    )
    loss.backward()

    assert find_unused_parameter_names(model) == []


def test_all_checks_passed_ignores_unused_parameter_names():
    passing_steps = {
        name: True
        for name, field in AlgorithmCheck.model_fields.items()
        if field.annotation is bool
    }

    assert AlgorithmCheck(
        **passing_steps, unused_parameter_names=["head.weight"]
    ).all_checks_passed()
    assert AlgorithmCheck(
        **passing_steps, unused_parameter_names=[]
    ).all_checks_passed()
    assert not AlgorithmCheck(
        **{**passing_steps, "successfully_exported_model": False},
        unused_parameter_names=[],
    ).all_checks_passed()


def test_unused_parameter_names_are_unknown_before_the_backward_pass():
    assert AlgorithmCheck().unused_parameter_names is None


@pytest.fixture
def algorithm_with_unused_layer(tmp_path: Path) -> Path:
    algorithm_dir = tmp_path / "algorithm"
    algorithm_dir.mkdir()
    (algorithm_dir / "model.py").write_text(MODEL_WITH_UNUSED_LAYER)
    return algorithm_dir


def test_run_validation_records_unused_parameters_and_still_passes(
    algorithm_with_unused_layer: Path, tmp_path: Path
):
    algo_check, error_msg = run_validation(
        output_dir=tmp_path / "output",
        algorithm_dir=algorithm_with_unused_layer,
        skip_endpoint_check=True,
        device=torch.device("cpu"),
    )

    assert error_msg == ""
    assert algo_check.all_checks_passed()
    assert algo_check.unused_parameter_names == [
        "unused_head.weight",
        "unused_head.bias",
    ]
