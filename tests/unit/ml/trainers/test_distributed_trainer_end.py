"""Tests for how DistributedTrainer stops and ends its training logger."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from neuracore.core.exceptions import ComputeLicenseError
from neuracore.ml.trainers.distributed_trainer import DistributedTrainer


@pytest.fixture
def trainer(tmp_path: Path) -> DistributedTrainer:
    model = nn.Linear(2, 2)
    model.configure_optimizers = lambda: [torch.optim.SGD(model.parameters(), lr=0.1)]
    model.configure_schedulers = lambda optimizers, steps: []
    loader = MagicMock()
    loader.__len__ = lambda _self: 1
    loader.__iter__ = lambda _self: iter([MagicMock()])
    loader.batch_size = 1
    trainer = DistributedTrainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        training_logger=MagicMock(supports_histograms=False),
        storage_handler=MagicMock(log_to_cloud=False),
        output_dir=tmp_path,
        num_epochs=1,
        validation_rollout_frequency=0,
        device=torch.device("cpu"),
    )
    trainer.validate = MagicMock(return_value={})
    return trainer


def test_train_ends_the_logger_with_no_error_when_training_completes(trainer):
    trainer.train_epoch = MagicMock(return_value={})

    trainer.train()

    trainer.training_logger.end_training.assert_called_once_with(None)


@pytest.mark.parametrize(
    "error", [KeyboardInterrupt(), SystemExit(1), RuntimeError("out of data")]
)
def test_train_ends_the_logger_with_the_error_that_stopped_training(trainer, error):
    trainer.train_epoch = MagicMock(side_effect=error)

    with pytest.raises(type(error)):
        trainer.train()

    trainer.training_logger.end_training.assert_called_once_with(error)


def test_a_stop_from_the_logger_comes_before_the_next_training_step(trainer):
    stop = ComputeLicenseError("All compute licenses are in use.")
    trainer.training_logger.wait_until_training_may_continue.side_effect = stop

    with pytest.raises(ComputeLicenseError):
        trainer.train()

    trainer.training_logger.end_training.assert_called_once_with(stop)


def test_a_stop_from_the_logger_comes_before_the_next_validation_step(trainer):
    stop = ComputeLicenseError("All compute licenses are in use.")
    trainer.training_logger.wait_until_training_may_continue.side_effect = stop

    with pytest.raises(ComputeLicenseError):
        DistributedTrainer.validate(trainer, epoch=1)
