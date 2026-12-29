"""Tests for how the trainer configures DDP's search for unused parameters."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from neuracore.ml import BatchedTrainingOutputs
from neuracore.ml.trainers import distributed_trainer
from neuracore.ml.trainers.distributed_trainer import DistributedTrainer, NestedModule


def _model() -> nn.Module:
    model = nn.Linear(2, 2)
    model.configure_optimizers = lambda: [torch.optim.SGD(model.parameters(), lr=0.1)]
    model.configure_schedulers = lambda optimizers, steps: []
    return model


def _trainer(tmp_path: Path, world_size: int, **kwargs) -> DistributedTrainer:
    return DistributedTrainer(
        model=_model(),
        train_loader=[MagicMock()],
        val_loader=[MagicMock()],
        training_logger=MagicMock(),
        storage_handler=MagicMock(),
        output_dir=tmp_path,
        num_epochs=1,
        validation_rollout_frequency=1,
        world_size=world_size,
        device=torch.device("cpu"),
        **kwargs,
    )


@pytest.fixture
def fake_ddp(monkeypatch):
    """Pretend CUDA is available and record how DDP is constructed."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    ddp = MagicMock(side_effect=lambda module, **_: module)
    monkeypatch.setattr(distributed_trainer, "DDP", ddp)
    return ddp


@pytest.mark.parametrize("find_unused_parameters", [True, False])
def test_ddp_receives_find_unused_parameters(
    tmp_path, fake_ddp, find_unused_parameters
):
    _trainer(tmp_path, world_size=2, find_unused_parameters=find_unused_parameters)

    assert fake_ddp.call_args.kwargs["find_unused_parameters"] is find_unused_parameters


def test_find_unused_parameters_defaults_to_false(tmp_path, fake_ddp):
    _trainer(tmp_path, world_size=2)

    assert fake_ddp.call_args.kwargs["find_unused_parameters"] is False


def test_single_process_training_does_not_use_ddp(tmp_path, fake_ddp):
    _trainer(tmp_path, world_size=1, find_unused_parameters=True)

    fake_ddp.assert_not_called()


class _ModelWithGradMetric(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))

    def training_step(self, batch) -> BatchedTrainingOutputs:
        value = (self.weight * 2).sum()
        return BatchedTrainingOutputs(
            losses={"loss": value}, metrics={"weight_sum": value, "count": 3}
        )


def test_nested_module_detaches_metrics_but_not_losses():
    outputs = NestedModule(_ModelWithGradMetric())(batch=None)

    assert outputs.losses["loss"].requires_grad
    assert not outputs.metrics["weight_sum"].requires_grad
    assert outputs.metrics["count"] == 3
