"""Tests for the check that every trainable parameter receives a gradient.

DDP is built with ``find_unused_parameters=False``, so a parameter that does
not contribute to the loss breaks multi-GPU training on the second step. The
trainer checks for this after the first backward pass.
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from neuracore.ml.trainers.distributed_trainer import DistributedTrainer, NestedModule
from neuracore.ml.utils.gradient_checks import MAX_UNUSED_PARAMETERS_SHOWN


class _Model(nn.Module):
    """A model whose ``unused`` layer never contributes to the loss."""

    def __init__(self, num_unused: int = 1) -> None:
        super().__init__()
        self.used = nn.Linear(2, 1)
        self.unused = nn.ModuleList(nn.Linear(2, 1) for _ in range(num_unused))

    def training_step(self, batch: torch.Tensor) -> torch.Tensor:
        return self.used(batch).sum()

    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        return [torch.optim.SGD(self.parameters(), lr=0.1)]

    def configure_schedulers(self, optimizers, num_training_steps) -> list:
        return []


def _trainer(tmp_path: Path, model: nn.Module) -> DistributedTrainer:
    loader = MagicMock()
    loader.__len__ = lambda _self: 10
    loader.batch_size = 4
    storage_handler = MagicMock()
    storage_handler.log_to_cloud = False

    return DistributedTrainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        training_logger=MagicMock(),
        storage_handler=storage_handler,
        output_dir=tmp_path,
        num_epochs=1,
        validation_rollout_frequency=0,
        device=torch.device("cpu"),
    )


def _backward(model: _Model) -> None:
    model.training_step(torch.ones(1, 2)).backward()


@pytest.fixture
def process_group(tmp_path):
    """A single-process gloo group, so DDP can wrap a model on CPU."""
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{tmp_path / 'dist_init'}",
        rank=0,
        world_size=1,
    )
    yield
    dist.destroy_process_group()


def test_all_parameters_used_passes_silently(tmp_path, caplog):
    model = _Model(num_unused=0)
    trainer = _trainer(tmp_path, model)
    _backward(model)

    with caplog.at_level(logging.WARNING):
        trainer._check_parameters_receive_gradients()

    assert "received no gradient" not in caplog.text


def test_frozen_unused_parameters_are_ignored(tmp_path, caplog):
    """Freezing dead weights is the fix, so it must silence the check."""
    model = _Model()
    model.unused.requires_grad_(False)
    trainer = _trainer(tmp_path, model)
    _backward(model)

    with caplog.at_level(logging.WARNING):
        trainer._check_parameters_receive_gradients()

    assert "received no gradient" not in caplog.text


def test_unused_parameters_only_warn_without_ddp(tmp_path, caplog):
    """On one GPU the dead weights are harmless, so training continues."""
    model = _Model()
    trainer = _trainer(tmp_path, model)
    _backward(model)

    with caplog.at_level(logging.WARNING):
        trainer._check_parameters_receive_gradients()

    assert "unused.0.weight" in caplog.text
    assert "unused.0.bias" in caplog.text
    assert "  - used.weight" not in caplog.text


def test_unused_parameters_fail_under_ddp(tmp_path, process_group):
    model = _Model()
    trainer = _trainer(tmp_path, model)
    trainer.model = DDP(NestedModule(model), find_unused_parameters=False)
    trainer.model(torch.ones(1, 2)).backward()

    with pytest.raises(RuntimeError) as error:
        trainer._check_parameters_receive_gradients()

    # Names come from the unwrapped model, without DDP's "module." prefixes.
    assert "  - unused.0.weight" in str(error.value)
    assert "module." not in str(error.value)


def test_long_lists_of_unused_parameters_are_truncated(tmp_path, caplog):
    model = _Model(num_unused=MAX_UNUSED_PARAMETERS_SHOWN)  # weight + bias each
    trainer = _trainer(tmp_path, model)
    _backward(model)

    with caplog.at_level(logging.WARNING):
        trainer._check_parameters_receive_gradients()

    total = 2 * MAX_UNUSED_PARAMETERS_SHOWN
    assert f"{total} trainable parameter(s)" in caplog.text
    assert f"... and {total - MAX_UNUSED_PARAMETERS_SHOWN} more" in caplog.text
