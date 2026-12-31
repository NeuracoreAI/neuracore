"""Tests for batch size autotuner."""

import functools
import logging
import pickle
import queue
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from neuracore.ml import BatchedTrainingOutputs
from neuracore.ml.datasets.pytorch_synchronized_dataset import (
    PytorchSynchronizedDataset,
)
from neuracore.ml.trainers.batch_autotuner import (
    _WORKER_RESULT_FAILURE,
    MEMORY_TARGET,
    BatchProbeResult,
    BatchSizeAutotuner,
    BatchSizeValidator,
    ProbeSession,
    _BatchSizeEstimationError,
    _calibration_pair,
    _fits_within_budget,
    _memory_budget_bytes,
    _predict_batch_size,
    _probe_batch_size,
    _probe_session_worker,
    _rebuild_probe_optimizers,
    _resolve_batch_size_under_ddp,
    find_optimal_batch_size,
    is_valid_batch_size,
)
from neuracore.ml.utils.memory_monitor import OutOfMemoryError

GB = 1024**3

_RESIZE_PAD_TARGET = "neuracore.ml.preprocessing.methods.resize_pad.ResizePad"
_MINIMAL_ROLE_PREPROCESSING = {
    "input": {"RGB_IMAGES": [{"_target_": _RESIZE_PAD_TARGET, "size": [224, 224]}]},
    "output": {"RGB_IMAGES": [{"_target_": _RESIZE_PAD_TARGET, "size": [224, 224]}]},
}


class DummyDataset(Dataset):
    """Simple dataset that returns a tensor sample."""

    def __init__(self, length: int):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # DataLoader will stack these into a batch; len(batch) will reflect batch size.
        return torch.zeros(2)


class DummyModel(torch.nn.Module):
    """Minimal model to exercise autotuner logic."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        # Simulate transformer models (e.g. GemmaConfig) that are not picklable.
        self._non_picklable = lambda: None

    def forward(self, batch):
        return batch

    def training_step(self, batch):
        # Produce a loss that keeps a grad path to the parameter for backward().
        loss = (self.weight * batch.sum()).mean()
        return BatchedTrainingOutputs(
            losses={"loss": loss},
            metrics={},
        )

    def configure_optimizers(self):
        return [torch.optim.SGD(self.parameters(), lr=0.1)]


def test_find_optimal_batch_size_passes_default_min_max_to_batch_size_autotuner():
    """When cfg omits min/max batch size, default range is [2, train_len].

    Minimum defaults to 2, not 1: a single-sample batch breaks BatchNorm layers.
    """
    cfg = OmegaConf.create({
        "validation_split": 0.2,
        "seed": 42,
        "num_train_workers": 0,
        "num_val_workers": 0,
        "train_preprocessing": _MINIMAL_ROLE_PREPROCESSING,
        "inference_preprocessing": _MINIMAL_ROLE_PREPROCESSING,
    })
    assert "min_batch_size" not in cfg
    assert "max_batch_size" not in cfg

    mock_dataset = Mock(spec=PytorchSynchronizedDataset)
    mock_dataset.__len__ = Mock(return_value=100)
    mock_dataset.collate_fn = lambda x: x

    device = torch.device("cuda:0")
    model_factory = functools.partial(DummyModel, device=device)

    def fake_split_train_val(dataset, validation_split, seed, **kwargs):
        assert len(dataset) == 100
        assert validation_split == 0.2
        return (DummyDataset(80), DummyDataset(20), None)

    mock_autotuner_instance = MagicMock()
    mock_autotuner_instance.estimate_optimal_batch_size.return_value = 4

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner.resolve_input_output_preprocessing",
            return_value=({}, {}),
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.split_train_val_datasets",
            side_effect=fake_split_train_val,
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner._gpu_cache_identity",
            return_value=None,
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.BatchSizeAutotuner",
            return_value=mock_autotuner_instance,
        ) as mock_autotuner_cls,
    ):
        result = find_optimal_batch_size(cfg, model_factory, mock_dataset, device)

    assert result == 4
    mock_autotuner_cls.assert_called_once()
    kwargs = mock_autotuner_cls.call_args.kwargs
    assert kwargs["min_batch_size"] == 2
    assert kwargs["max_batch_size"] == 80  # clamp to train dataset length


def test_find_optimal_batch_size_default_max_allows():
    """With no cfg max, the default ceiling is length of dataset, so it can exceed 512.

    A fixed constant cap would wrongly limit large-VRAM devices; the dataset size
    is the only true hard ceiling, and the memory-aware estimator finds the real
    VRAM limit below it.
    """
    cfg = OmegaConf.create({
        "validation_split": 0.2,
        "seed": 42,
        "num_train_workers": 0,
        "num_val_workers": 0,
        "train_preprocessing": _MINIMAL_ROLE_PREPROCESSING,
        "inference_preprocessing": _MINIMAL_ROLE_PREPROCESSING,
    })
    assert "max_batch_size" not in cfg

    mock_dataset = Mock(spec=PytorchSynchronizedDataset)
    mock_dataset.__len__ = Mock(return_value=10_000)  # train_len 8000 > 512
    mock_dataset.collate_fn = lambda x: x

    device = torch.device("cuda:0")
    model_factory = functools.partial(DummyModel, device=device)

    def fake_split_train_val(dataset, validation_split, seed, **kwargs):
        n = len(dataset)
        train_size = int((1 - validation_split) * n)
        val_size = n - train_size
        return (DummyDataset(train_size), DummyDataset(val_size), None)

    mock_autotuner_instance = MagicMock()
    mock_autotuner_instance.estimate_optimal_batch_size.return_value = 4

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner.resolve_input_output_preprocessing",
            return_value=({}, {}),
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.split_train_val_datasets",
            side_effect=fake_split_train_val,
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner._gpu_cache_identity",
            return_value=None,
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.BatchSizeAutotuner",
            return_value=mock_autotuner_instance,
        ) as mock_autotuner_cls,
    ):
        find_optimal_batch_size(cfg, model_factory, mock_dataset, device)

    kwargs = mock_autotuner_cls.call_args.kwargs
    assert kwargs["max_batch_size"] == 8000  # train_len, well above 512


def test_batch_size_validator_test_batch_size_success():
    """BatchSizeValidator returns True when the subprocess reports success."""
    train_dataset = DummyDataset(length=16)
    device = torch.device("cuda:0")

    with patch("torch.cuda.is_available", return_value=True):
        validator = BatchSizeValidator(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=train_dataset,
            train_dataloader_kwargs={},
            num_iterations=2,
        )

    expected = BatchProbeResult(
        fitted=True, peak_reserved_bytes=1, total_bytes=100, budget_bytes=95
    )
    with (
        patch.object(ProbeSession, "probe", return_value=expected) as mock_run,
        patch.object(ProbeSession, "start"),
        patch.object(ProbeSession, "close"),
    ):
        result = validator.test_batch_size(batch_size=4)

    assert result is True
    mock_run.assert_called_once_with(4)


def test_batch_size_validator_test_batch_size_returns_false_on_subprocess_failure():
    """BatchSizeValidator returns False when the subprocess reports failure."""
    train_dataset = DummyDataset(length=16)
    device = torch.device("cuda:0")

    with patch("torch.cuda.is_available", return_value=True):
        validator = BatchSizeValidator(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=train_dataset,
            train_dataloader_kwargs={},
            num_iterations=2,
        )

    with (
        patch.object(
            ProbeSession, "probe", return_value=BatchProbeResult(fitted=False)
        ) as mock_run,
        patch.object(ProbeSession, "start"),
        patch.object(ProbeSession, "close"),
    ):
        result = validator.test_batch_size(batch_size=4)

    assert result is False
    mock_run.assert_called_once_with(4)


def test_batch_size_validator_spawns_subprocess_and_returns_worker_result():
    """BatchSizeValidator spawns a subprocess and uses the queued result."""
    train_dataset = DummyDataset(length=16)
    device = torch.device("cuda:0")

    with patch("torch.cuda.is_available", return_value=True):
        validator = BatchSizeValidator(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=train_dataset,
            train_dataloader_kwargs={},
            num_iterations=2,
        )

    fake_queue = MagicMock()
    fake_queue.get.return_value = (
        "ok",
        BatchProbeResult(
            fitted=True, peak_reserved_bytes=1, total_bytes=100, budget_bytes=95
        ),
    )

    fake_proc = MagicMock()
    fake_proc.exitcode = 0
    fake_proc.is_alive.return_value = False

    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = fake_queue
    fake_ctx.Process.return_value = fake_proc

    with patch(
        "neuracore.ml.trainers.batch_autotuner.multiprocessing.get_context",
        return_value=fake_ctx,
    ) as mock_get_ctx:
        result = validator.test_batch_size(batch_size=4)

    assert result is True
    mock_get_ctx.assert_called_once_with("spawn")
    fake_ctx.Process.assert_called_once()
    fake_proc.start.assert_called_once()
    fake_proc.join.assert_called()


def test_batch_size_validator_raises_when_worker_crashes():
    """A worker that dies is a crash, not a "too big" batch."""
    train_dataset = DummyDataset(length=16)
    device = torch.device("cuda:0")

    with patch("torch.cuda.is_available", return_value=True):
        validator = BatchSizeValidator(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=train_dataset,
            train_dataloader_kwargs={},
            num_iterations=2,
        )

    fake_queue = MagicMock()
    fake_proc = MagicMock()
    fake_proc.exitcode = -9  # e.g. killed by SIGKILL (OOM killer)
    fake_proc.is_alive.return_value = False

    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = fake_queue
    fake_ctx.Process.return_value = fake_proc

    fake_queue.get.side_effect = queue.Empty

    with (
        patch(
            "neuracore.ml.trainers.batch_autotuner.multiprocessing.get_context",
            return_value=fake_ctx,
        ),
        pytest.raises(RuntimeError, match="probe worker crashed"),
    ):
        validator.test_batch_size(batch_size=4)


def test_batch_size_validator_raises_on_worker_failure_result():
    """Unexpected worker failures should propagate as RuntimeError."""
    train_dataset = DummyDataset(length=16)
    device = torch.device("cuda:0")

    with patch("torch.cuda.is_available", return_value=True):
        validator = BatchSizeValidator(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=train_dataset,
            train_dataloader_kwargs={},
            num_iterations=2,
        )

    fake_queue = MagicMock()
    fake_queue.get.return_value = ("fail", "ValueError('shape mismatch')")

    fake_proc = MagicMock()
    fake_proc.exitcode = 0
    fake_proc.is_alive.return_value = False

    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = fake_queue
    fake_ctx.Process.return_value = fake_proc

    with (
        patch(
            "neuracore.ml.trainers.batch_autotuner.multiprocessing.get_context",
            return_value=fake_ctx,
        ),
        pytest.raises(
            RuntimeError, match="Unexpected failure while probing batch size 4"
        ),
    ):
        validator.test_batch_size(batch_size=4)


def test_batch_size_validator_returns_false_on_worker_oom_failure():
    """Worker-reported OOM remains a normal batch-size failure signal."""
    train_dataset = DummyDataset(length=16)
    device = torch.device("cuda:0")

    with patch("torch.cuda.is_available", return_value=True):
        validator = BatchSizeValidator(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=train_dataset,
            train_dataloader_kwargs={},
            num_iterations=2,
        )

    fake_queue = MagicMock()
    fake_queue.get.return_value = ("ok", BatchProbeResult(fitted=False))

    fake_proc = MagicMock()
    fake_proc.exitcode = 0
    fake_proc.is_alive.return_value = False

    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = fake_queue
    fake_ctx.Process.return_value = fake_proc

    with patch(
        "neuracore.ml.trainers.batch_autotuner.multiprocessing.get_context",
        return_value=fake_ctx,
    ):
        result = validator.test_batch_size(batch_size=4)

    assert result is False


def test_batch_size_validator_requires_cuda_device():
    """BatchSizeValidator rejects non-CUDA devices."""
    train_dataset = DummyDataset(length=16)
    device = torch.device("cpu")

    with (
        patch("torch.cuda.is_available", return_value=False),
        pytest.raises(ValueError, match="only supported on GPUs"),
    ):
        BatchSizeValidator(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=train_dataset,
            train_dataloader_kwargs={},
            num_iterations=2,
        )


def test_probe_worker_routes_logs_by_level(capsys):
    def probe(**kwargs):
        probe_logger = logging.getLogger("neuracore.ml.trainers.batch_autotuner")
        probe_logger.info("probe progress")
        probe_logger.warning("probe warning")
        raise ValueError("probe exploded")

    command_queue = queue.Queue()
    command_queue.put(("probe", 8))
    result_queue = Mock()
    root = logging.getLogger()
    # A spawned worker starts with no root handlers, unlike the pytest process.
    with (
        patch.object(root, "handlers", []),
        patch.object(root, "level", logging.WARNING),
        patch(
            "neuracore.ml.trainers.batch_autotuner._probe_batch_size",
            side_effect=probe,
        ),
    ):
        _probe_session_worker(
            command_queue,
            result_queue,
            MagicMock(),
            MagicMock(),
            {},
            1,
            "cpu",
        )

    result_queue.put.assert_called_once_with(
        (_WORKER_RESULT_FAILURE, repr(ValueError("probe exploded")))
    )
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "INFO:neuracore.ml.trainers.batch_autotuner:probe progress"
    ]
    err_lines = captured.err.splitlines()
    assert err_lines[0] == "WARNING:neuracore.ml.trainers.batch_autotuner:probe warning"
    assert "Unhandled exception while probing batch size 8" in err_lines[1]
    assert err_lines[2] == "Traceback (most recent call last):"
    assert err_lines[-1] == "ValueError: probe exploded"


def test_rebuild_probe_optimizers_drops_previous_state():
    """Each probe starts with a new optimizer so Adam state is built at that batch."""
    model = DummyModel(torch.device("cpu"))
    first = _rebuild_probe_optimizers(model, None, torch.device("cpu"))
    first[0].state[model.weight]["momentum_buffer"] = torch.tensor(1.0)

    second = _rebuild_probe_optimizers(model, first, torch.device("cpu"))

    assert second[0] is not first[0]
    assert second[0].state == {}


def test_probe_batch_size_returns_false_on_torch_cuda_oom():
    """CUDA OOM is treated as an expected batch-size failure."""
    model = MagicMock()
    model.configure_optimizers.return_value = []

    with (
        patch("neuracore.ml.trainers.batch_autotuner.MemoryMonitor"),
        patch("neuracore.ml.trainers.batch_autotuner.DataLoader"),
        patch("neuracore.ml.trainers.batch_autotuner._train_probe") as mock_train_probe,
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.max_memory_allocated", return_value=0),
        patch("torch.cuda.is_available", return_value=False),
    ):
        mock_train_probe.side_effect = torch.cuda.OutOfMemoryError("OOM")
        result = _probe_batch_size(
            model=model,
            train_dataset=DummyDataset(length=8),
            train_dataloader_kwargs={},
            num_iterations=1,
            batch_size=4,
            device=torch.device("cuda:0"),
        )

    assert isinstance(result, BatchProbeResult)
    assert result.fitted is False


def test_probe_batch_size_raises_on_non_oom_runtime_error():
    """Runtime errors unrelated to OOM should abort probing."""
    model = MagicMock()
    model.configure_optimizers.return_value = []

    with (
        patch("neuracore.ml.trainers.batch_autotuner.MemoryMonitor"),
        patch("neuracore.ml.trainers.batch_autotuner.DataLoader"),
        patch("neuracore.ml.trainers.batch_autotuner._train_probe") as mock_train_probe,
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.is_available", return_value=False),
    ):
        mock_train_probe.side_effect = RuntimeError("shape mismatch in model head")
        with pytest.raises(RuntimeError, match="shape mismatch in model head"):
            _probe_batch_size(
                model=model,
                train_dataset=DummyDataset(length=8),
                train_dataloader_kwargs={},
                num_iterations=1,
                batch_size=4,
                device=torch.device("cuda:0"),
            )


def test_probe_batch_size_raises_on_generic_exception():
    """Non-runtime unexpected exceptions should also abort probing."""
    model = MagicMock()
    model.configure_optimizers.return_value = []

    with (
        patch("neuracore.ml.trainers.batch_autotuner.MemoryMonitor"),
        patch("neuracore.ml.trainers.batch_autotuner.DataLoader"),
        patch("neuracore.ml.trainers.batch_autotuner._train_probe") as mock_train_probe,
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.is_available", return_value=False),
    ):
        mock_train_probe.side_effect = ValueError("bad data shape")
        with pytest.raises(ValueError, match="bad data shape"):
            _probe_batch_size(
                model=model,
                train_dataset=DummyDataset(length=8),
                train_dataloader_kwargs={},
                num_iterations=1,
                batch_size=4,
                device=torch.device("cuda:0"),
            )


def test_probe_batch_size_gives_actionable_error_on_batchnorm_single_sample():
    """A BatchNorm 'more than 1 value per channel' error becomes an actionable
    message telling the user to raise min_batch_size."""
    model = MagicMock()
    model.configure_optimizers.return_value = []

    with (
        patch("neuracore.ml.trainers.batch_autotuner.MemoryMonitor"),
        patch("neuracore.ml.trainers.batch_autotuner.DataLoader"),
        patch("neuracore.ml.trainers.batch_autotuner._train_probe") as mock_train_probe,
        patch("torch.cuda.reset_peak_memory_stats"),
        patch("torch.cuda.is_available", return_value=False),
    ):
        mock_train_probe.side_effect = ValueError(
            "Expected more than 1 value per channel when training, got input size "
            "torch.Size([1, 16])"
        )
        with pytest.raises(ValueError, match="min_batch_size >= 2"):
            _probe_batch_size(
                model=model,
                train_dataset=DummyDataset(length=8),
                train_dataloader_kwargs={},
                num_iterations=1,
                batch_size=1,
                device=torch.device("cuda:0"),
            )


def test_batch_size_validator_handles_non_picklable_model_attributes():
    """test_batch_size succeeds even when model instances have non-picklable attributes.

    Simulates a transformer model where instance attributes (e.g. GemmaConfig)
    are not picklable. The subprocess receives a picklable factory callable rather
    than a model instance, so the pickling error never occurs.
    """
    train_dataset = DummyDataset(length=16)
    device = torch.device("cuda:0")

    # DummyModel has self._non_picklable = lambda: None — instances are not picklable.
    # However, functools.partial(DummyModel, device=device) is picklable because
    # it holds only the class reference and a plain torch.device, never an instance.
    model_factory = functools.partial(DummyModel, device=device)

    with patch("torch.cuda.is_available", return_value=True):
        validator = BatchSizeValidator(
            model_factory=model_factory,
            device=device,
            train_dataset=train_dataset,
            train_dataloader_kwargs={},
            num_iterations=2,
        )

    fake_queue = MagicMock()
    fake_queue.get.return_value = (
        "ok",
        BatchProbeResult(
            fitted=True, peak_reserved_bytes=1, total_bytes=100, budget_bytes=95
        ),
    )
    fake_proc = MagicMock()
    fake_proc.exitcode = 0
    fake_proc.is_alive.return_value = False

    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = fake_queue
    fake_ctx.Process.return_value = fake_proc

    def start_that_pickles_args():
        # Reproduce what spawn does: pickle-serialize every arg before sending to
        # the subprocess. Skip args[0] (the result_queue IPC object) since it is
        # always an OS primitive, not a plain Python value. Check all remaining
        # args: none of them should be a model instance.
        # args[0] and args[1] are the command and result queues.
        for arg in fake_ctx.Process.call_args.kwargs["args"][2:]:
            pickle.dumps(arg)

    fake_proc.start.side_effect = start_that_pickles_args

    with patch(
        "neuracore.ml.trainers.batch_autotuner.multiprocessing.get_context",
        return_value=fake_ctx,
    ):
        result = validator.test_batch_size(batch_size=4)

    assert result is True


def test_is_valid_batch_size_clamps_when_exceeding_train_dataset_size():
    """is_valid_batch_size clamps oversized batch_size to train dataset length."""
    cfg = OmegaConf.create({
        "validation_split": 0.2,
        "seed": 42,
        "num_train_workers": 0,
        "num_val_workers": 0,
        "train_preprocessing": _MINIMAL_ROLE_PREPROCESSING,
        "inference_preprocessing": _MINIMAL_ROLE_PREPROCESSING,
    })

    mock_dataset = Mock(spec=PytorchSynchronizedDataset)
    mock_dataset.__len__ = Mock(return_value=100)
    mock_dataset.collate_fn = lambda x: x

    device = torch.device("cuda:0")
    model_factory = functools.partial(DummyModel, device=device)

    def fake_split_train_val(dataset, validation_split, seed, **kwargs):
        assert validation_split == 0.2
        return (DummyDataset(80), DummyDataset(20), None)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner.resolve_input_output_preprocessing",
            return_value=({}, {}),
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.split_train_val_datasets",
            side_effect=fake_split_train_val,
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.BatchSizeValidator.probe_batch_size",
            return_value=BatchProbeResult(
                fitted=True, peak_reserved_bytes=1 * GB, total_bytes=100 * GB
            ),
        ) as mock_probe_batch_size,
    ):
        result = is_valid_batch_size(
            cfg=cfg,
            model_factory=model_factory,
            dataset=mock_dataset,
            batch_size=256,
            device=device,
        )

    assert result is True
    mock_probe_batch_size.assert_called_once_with(80)


def test_is_valid_batch_size_rejects_batch_above_shared_target():
    """A batch whose peak is above 95% of VRAM is invalid.

    The old check rejected anything above 0.9 * 0.6 = 54%, which refused the
    batch the autotuner had just chosen. The shared target is 95%.
    """
    cfg = OmegaConf.create({
        "validation_split": 0.2,
        "seed": 42,
        "num_train_workers": 0,
        "num_val_workers": 0,
    })

    mock_dataset = Mock(spec=PytorchSynchronizedDataset)
    mock_dataset.__len__ = Mock(return_value=100)
    mock_dataset.collate_fn = lambda x: x

    device = torch.device("cuda:0")
    model_factory = functools.partial(DummyModel, device=device)

    def fake_split_train_val(dataset, validation_split, seed, **kwargs):
        n = len(dataset)
        train_size = int((1 - validation_split) * n)
        val_size = n - train_size
        return (DummyDataset(train_size), DummyDataset(val_size), None)

    # Fits the probe process but peak reserved is 96% of total, above the
    # 95% shared target.
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner.resolve_input_output_preprocessing",
            return_value=({}, {}),
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.split_train_val_datasets",
            side_effect=fake_split_train_val,
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.BatchSizeValidator.probe_batch_size",
            return_value=BatchProbeResult(
                fitted=True, peak_reserved_bytes=96 * GB, total_bytes=100 * GB
            ),
        ),
    ):
        result = is_valid_batch_size(
            cfg=cfg,
            model_factory=model_factory,
            dataset=mock_dataset,
            batch_size=64,
            device=device,
        )

    assert result is False


def test_is_valid_batch_size_accepts_batch_within_shared_target():
    """A batch whose peak reserved is within 95% of VRAM is valid."""
    cfg = OmegaConf.create({
        "validation_split": 0.2,
        "seed": 42,
        "num_train_workers": 0,
        "num_val_workers": 0,
    })

    mock_dataset = Mock(spec=PytorchSynchronizedDataset)
    mock_dataset.__len__ = Mock(return_value=100)
    mock_dataset.collate_fn = lambda x: x

    device = torch.device("cuda:0")
    model_factory = functools.partial(DummyModel, device=device)

    def fake_split_train_val(dataset, validation_split, seed, **kwargs):
        n = len(dataset)
        train_size = int((1 - validation_split) * n)
        val_size = n - train_size
        return (DummyDataset(train_size), DummyDataset(val_size), None)

    # Fits at 50% of total, under the 95% shared target.
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner.resolve_input_output_preprocessing",
            return_value=({}, {}),
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.split_train_val_datasets",
            side_effect=fake_split_train_val,
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.BatchSizeValidator.probe_batch_size",
            return_value=BatchProbeResult(
                fitted=True, peak_reserved_bytes=50 * GB, total_bytes=100 * GB
            ),
        ),
    ):
        result = is_valid_batch_size(
            cfg=cfg,
            model_factory=model_factory,
            dataset=mock_dataset,
            batch_size=64,
            device=device,
        )

    assert result is True


def test_is_valid_batch_size_rejects_when_probe_ooms():
    """A probe that OOMs (fitted=False) is invalid regardless of memory fields."""
    cfg = OmegaConf.create({
        "validation_split": 0.2,
        "seed": 42,
        "num_train_workers": 0,
        "num_val_workers": 0,
    })

    mock_dataset = Mock(spec=PytorchSynchronizedDataset)
    mock_dataset.__len__ = Mock(return_value=100)
    mock_dataset.collate_fn = lambda x: x

    device = torch.device("cuda:0")
    model_factory = functools.partial(DummyModel, device=device)

    def fake_split_train_val(dataset, validation_split, seed, **kwargs):
        n = len(dataset)
        train_size = int((1 - validation_split) * n)
        val_size = n - train_size
        return (DummyDataset(train_size), DummyDataset(val_size), None)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner.resolve_input_output_preprocessing",
            return_value=({}, {}),
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.split_train_val_datasets",
            side_effect=fake_split_train_val,
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.BatchSizeValidator.probe_batch_size",
            return_value=BatchProbeResult(fitted=False),
        ),
    ):
        result = is_valid_batch_size(
            cfg=cfg,
            model_factory=model_factory,
            dataset=mock_dataset,
            batch_size=64,
            device=device,
        )

    assert result is False


def _fitting_result(peak: int, total: int) -> BatchProbeResult:
    budget = int(MEMORY_TARGET * total)
    return BatchProbeResult(
        fitted=peak <= budget,
        peak_reserved_bytes=peak,
        total_bytes=total,
        budget_bytes=budget,
    )


def test_fits_within_budget_true_when_under_target():
    """peak 90GB <= 95GB (95% of 100GB) fits the shared target."""
    result = BatchProbeResult(
        fitted=True, peak_reserved_bytes=90 * GB, total_bytes=100 * GB
    )
    assert _fits_within_budget(result)


def test_fits_within_budget_false_when_over_target():
    """peak 96GB > 95GB shared target is not valid."""
    result = BatchProbeResult(
        fitted=True, peak_reserved_bytes=96 * GB, total_bytes=100 * GB
    )
    assert not _fits_within_budget(result)


def test_fits_within_budget_false_when_allocator_retried():
    """A probe that needed allocator retries does not fit."""
    result = BatchProbeResult(
        fitted=True,
        peak_reserved_bytes=50 * GB,
        total_bytes=100 * GB,
        alloc_retries=1,
    )
    assert not _fits_within_budget(result)


def test_fits_within_budget_false_when_not_fitted():
    """An OOM'd probe is never within budget."""
    result = BatchProbeResult(fitted=False, total_bytes=100 * GB)
    assert not _fits_within_budget(result)


def test_memory_budget_subtracts_memory_outside_pytorch():
    """95% of total minus memory the caching allocator does not own."""
    device = torch.device("cuda:0")
    with (
        patch("torch.cuda.mem_get_info", return_value=(20 * GB, 100 * GB)),
        patch("torch.cuda.memory_reserved", return_value=70 * GB),
    ):
        budget, total, outside = _memory_budget_bytes(device)
    assert total == 100 * GB
    assert outside == 10 * GB
    assert budget == int(MEMORY_TARGET * 100 * GB) - 10 * GB


def test_calibration_pair_prefers_8_and_16():
    assert _calibration_pair(2, 512) == (8, 16)


def test_calibration_pair_uses_two_smallest_when_16_is_out_of_range():
    assert _calibration_pair(2, 10) == (2, 3)


def test_calibration_pair_single_legal_size():
    assert _calibration_pair(4, 4) == (4, None)


def test_predict_batch_size_from_two_points():
    """Fixed 10GB and 1GB/sample against a 95GB budget predicts batch 85."""
    budget = int(MEMORY_TARGET * 100 * GB)
    out = _predict_batch_size(
        low=8,
        low_peak=18 * GB,
        high=16,
        high_peak=26 * GB,
        budget_bytes=budget,
        min_batch_size=2,
        max_batch_size=512,
    )
    assert out == 85


def test_predict_batch_size_raises_on_flat_slope():
    with pytest.raises(_BatchSizeEstimationError):
        _predict_batch_size(
            low=8,
            low_peak=8 * GB,
            high=16,
            high_peak=8 * GB,
            budget_bytes=95 * GB,
            min_batch_size=2,
            max_batch_size=512,
        )


def test_batch_probe_result_defaults():
    """fitted result defaults memory fields to zero and is picklable for spawn."""
    result = BatchProbeResult(fitted=True)
    assert result.peak_reserved_bytes == 0
    assert result.total_bytes == 0
    assert result.alloc_retries == 0
    assert pickle.loads(pickle.dumps(result)) == result


def test_measure_batch_size_returns_probe_result():
    """probe_batch_size surfaces the BatchProbeResult from the session."""
    device = torch.device("cuda:0")
    with patch("torch.cuda.is_available", return_value=True):
        validator = BatchSizeValidator(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=DummyDataset(length=64),
            train_dataloader_kwargs={},
        )

    expected = BatchProbeResult(
        fitted=True, peak_reserved_bytes=5, total_bytes=10, budget_bytes=9
    )
    with (
        patch.object(ProbeSession, "start"),
        patch.object(ProbeSession, "close"),
        patch.object(ProbeSession, "probe", return_value=expected) as mock_run,
    ):
        result = validator.probe_batch_size(16)
        assert validator.test_batch_size(16) is True

    assert result == expected
    assert mock_run.call_args_list[0][0][0] == 16


def test_probe_batch_size_rejects_allocator_retries():
    """A completed probe that retried allocations after warmup is not a fit."""
    model = MagicMock()
    model.configure_optimizers.return_value = []
    device = torch.device("cuda:0")
    with (
        patch("neuracore.ml.trainers.batch_autotuner.MemoryMonitor"),
        patch("neuracore.ml.trainers.batch_autotuner.DataLoader"),
        patch("neuracore.ml.trainers.batch_autotuner._train_probe"),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.reset_accumulated_memory_stats"),
        patch("torch.cuda.reset_peak_memory_stats"),
        patch(
            "torch.cuda.memory_stats",
            side_effect=[
                {"num_alloc_retries": 1},
                {"num_alloc_retries": 3},
            ],
        ),
        patch("torch.cuda.max_memory_reserved", return_value=10 * GB),
        patch("torch.cuda.max_memory_allocated", return_value=9 * GB),
        patch("torch.cuda.memory_reserved", return_value=11 * GB),
        patch(
            "neuracore.ml.trainers.batch_autotuner._memory_budget_bytes",
            return_value=(90 * GB, 100 * GB, 0),
        ),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.empty_cache"),
    ):
        result = _probe_batch_size(
            model=model,
            train_dataset=DummyDataset(length=32),
            train_dataloader_kwargs={},
            num_iterations=2,
            batch_size=8,
            device=device,
        )
    assert result.fitted is False
    assert result.alloc_retries == 2


def test_probe_batch_size_ignores_warmup_allocator_retries():
    """Retries that happen only while warmup builds one-off state still fit."""
    model = MagicMock()
    model.configure_optimizers.return_value = []
    device = torch.device("cuda:0")
    with (
        patch("neuracore.ml.trainers.batch_autotuner.MemoryMonitor"),
        patch("neuracore.ml.trainers.batch_autotuner.DataLoader"),
        patch("neuracore.ml.trainers.batch_autotuner._train_probe"),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.reset_accumulated_memory_stats"),
        patch("torch.cuda.reset_peak_memory_stats"),
        patch(
            "torch.cuda.memory_stats",
            side_effect=[
                {"num_alloc_retries": 2},
                {"num_alloc_retries": 2},
            ],
        ),
        patch("torch.cuda.max_memory_reserved", return_value=10 * GB),
        patch("torch.cuda.max_memory_allocated", return_value=9 * GB),
        patch("torch.cuda.memory_reserved", return_value=11 * GB),
        patch(
            "neuracore.ml.trainers.batch_autotuner._memory_budget_bytes",
            return_value=(90 * GB, 100 * GB, 0),
        ),
        patch("torch.cuda.synchronize"),
        patch("torch.cuda.empty_cache"),
    ):
        result = _probe_batch_size(
            model=model,
            train_dataset=DummyDataset(length=32),
            train_dataloader_kwargs={},
            num_iterations=2,
            batch_size=8,
            device=device,
        )
    assert result.fitted is True
    assert result.alloc_retries == 0


def test_probe_batch_size_releases_warmup_cache_before_measuring():
    """The measured peak starts after warmup's cached blocks are released.

    reset_peak_memory_stats starts the peak from the memory reserved at that
    moment, so emptying the cache must come first or the peak is warmup's.
    """
    model = MagicMock()
    model.configure_optimizers.return_value = []
    device = torch.device("cuda:0")
    calls = MagicMock()
    with (
        patch("neuracore.ml.trainers.batch_autotuner.MemoryMonitor"),
        patch("neuracore.ml.trainers.batch_autotuner.DataLoader"),
        patch(
            "neuracore.ml.trainers.batch_autotuner._train_probe",
            side_effect=lambda *a, **k: calls.train_probe(),
        ),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.reset_accumulated_memory_stats"),
        patch(
            "torch.cuda.reset_peak_memory_stats",
            side_effect=lambda *a: calls.reset_peak(),
        ),
        patch(
            "torch.cuda.empty_cache",
            side_effect=lambda *a: calls.empty_cache(),
        ),
        patch("torch.cuda.memory_stats", return_value={"num_alloc_retries": 0}),
        patch("torch.cuda.memory_reserved", return_value=12 * GB),
        patch("torch.cuda.max_memory_reserved", return_value=10 * GB),
        patch("torch.cuda.max_memory_allocated", return_value=9 * GB),
        patch(
            "neuracore.ml.trainers.batch_autotuner._memory_budget_bytes",
            return_value=(90 * GB, 100 * GB, 0),
        ),
        patch("torch.cuda.synchronize"),
    ):
        result = _probe_batch_size(
            model=model,
            train_dataset=DummyDataset(length=32),
            train_dataloader_kwargs={},
            num_iterations=2,
            batch_size=8,
            device=device,
        )

    names = [c[0] for c in calls.mock_calls]
    warmup = names.index("train_probe")
    measured = names.index("train_probe", warmup + 1)
    between = names[warmup + 1 : measured]
    assert between == ["empty_cache", "reset_peak"]
    assert result.fitted is True
    assert result.reserved_after_warmup_bytes == 12 * GB
    assert result.peak_allocated_bytes == 9 * GB
    assert result.peak_reserved_bytes == 10 * GB


@pytest.fixture
def dummy_cfg_and_dataset():
    cfg = OmegaConf.create({
        "validation_split": 0.2,
        "seed": 42,
        "num_train_workers": 0,
        "num_val_workers": 0,
        "train_preprocessing": _MINIMAL_ROLE_PREPROCESSING,
        "inference_preprocessing": _MINIMAL_ROLE_PREPROCESSING,
    })
    device = torch.device("cuda:0")
    dataset = Mock(spec=PytorchSynchronizedDataset)
    dataset.__len__ = Mock(return_value=1000)
    dataset.collate_fn = lambda x: x
    model_factory = functools.partial(DummyModel, device=device)

    def fake_split_train_val(ds, validation_split, seed, **kwargs):
        n = len(ds)
        train_size = int((1 - validation_split) * n)
        val_size = n - train_size
        return (DummyDataset(train_size), DummyDataset(val_size), None)

    with (
        patch(
            "neuracore.ml.trainers.batch_autotuner.resolve_input_output_preprocessing",
            return_value=({}, {}),
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner.split_train_val_datasets",
            side_effect=fake_split_train_val,
        ),
    ):
        yield cfg, dataset, model_factory, device


def _make_autotuner(device, max_batch_size=512, min_batch_size=2):
    with patch("torch.cuda.is_available", return_value=True):
        return BatchSizeAutotuner(
            model_factory=functools.partial(DummyModel, device=device),
            device=device,
            train_dataset=DummyDataset(length=4000),
            train_dataloader_kwargs={},
            min_batch_size=min_batch_size,
            max_batch_size=max_batch_size,
        )


def test_estimate_optimal_raises_when_min_batch_oom():
    """If even the smallest batch OOMs, nothing fits -> OutOfMemoryError."""
    device = torch.device("cuda:0")
    autotuner = _make_autotuner(device)

    with (
        patch.object(
            BatchSizeValidator,
            "probe_batch_size",
            return_value=BatchProbeResult(fitted=False),
        ),
        pytest.raises(OutOfMemoryError),
    ):
        autotuner.estimate_optimal_batch_size()


def test_estimate_optimal_bisects_when_second_calibration_ooms():
    """Batch 16 OOMs and 8 fits, so bisection lands on the largest fit below 16."""
    device = torch.device("cuda:0")
    autotuner = _make_autotuner(device)

    def fake_probe(batch_size):
        fits = batch_size <= 13
        return BatchProbeResult(
            fitted=fits,
            peak_reserved_bytes=(batch_size * GB if fits else 0),
            total_bytes=100 * GB,
            budget_bytes=int(MEMORY_TARGET * 100 * GB),
        )

    with patch.object(BatchSizeValidator, "probe_batch_size", side_effect=fake_probe):
        result = autotuner.estimate_optimal_batch_size()

    assert result == 13


def test_estimate_optimal_uses_max_when_slope_is_flat():
    """Flat memory cannot be extrapolated, so a fitting max batch is kept whole."""
    device = torch.device("cuda:0")
    autotuner = _make_autotuner(device, max_batch_size=64)

    with patch.object(
        BatchSizeValidator,
        "probe_batch_size",
        side_effect=lambda batch_size: _fitting_result(5 * GB, 100 * GB),
    ):
        result = autotuner.estimate_optimal_batch_size()

    assert result == 64


def test_estimate_optimal_confirms_linear_prediction_without_shrinking():
    """8 and 16 give 1GB/sample; the predicted batch is kept when it fits."""
    device = torch.device("cuda:0")
    autotuner = _make_autotuner(device, max_batch_size=512)
    total = 100 * GB
    budget = int(MEMORY_TARGET * total)

    def peak_bytes(batch_size):
        return 10 * GB + batch_size * GB

    def fake_probe(batch_size):
        peak = peak_bytes(batch_size)
        return BatchProbeResult(
            fitted=peak <= budget,
            peak_reserved_bytes=peak,
            total_bytes=total,
            budget_bytes=budget,
        )

    with patch.object(
        BatchSizeValidator, "probe_batch_size", side_effect=fake_probe
    ) as mock_probe:
        result = autotuner.estimate_optimal_batch_size()

    assert result == 85
    assert autotuner.chosen_peak_reserved_bytes == peak_bytes(85)
    probed = [call.args[0] for call in mock_probe.call_args_list]
    assert probed[:2] == [8, 16]
    assert 85 in probed


def test_estimate_optimal_bisects_when_prediction_does_not_fit():
    """A convex curve makes the linear prediction overshoot; bisection corrects it."""
    device = torch.device("cuda:0")
    autotuner = _make_autotuner(device, max_batch_size=512)
    total = 10 * GB
    budget = int(MEMORY_TARGET * total)

    def peak_bytes(batch_size):
        return int((1.0 + 0.02 * batch_size + 0.0002 * batch_size * batch_size) * GB)

    def fake_probe(batch_size):
        peak = peak_bytes(batch_size)
        fits = peak <= budget
        return BatchProbeResult(
            fitted=fits,
            peak_reserved_bytes=peak if fits else 0,
            total_bytes=total,
            budget_bytes=budget,
        )

    with patch.object(BatchSizeValidator, "probe_batch_size", side_effect=fake_probe):
        result = autotuner.estimate_optimal_batch_size()

    assert peak_bytes(result) <= budget
    assert peak_bytes(result + 1) > budget


def test_estimate_optimal_bisects_down_when_batch_8_ooms():
    """If batch 8 does not fit, search between min_batch_size and 8."""
    device = torch.device("cuda:0")
    autotuner = _make_autotuner(device, min_batch_size=2)

    def fake_probe(batch_size):
        fits = batch_size <= 5
        return BatchProbeResult(
            fitted=fits,
            peak_reserved_bytes=(batch_size * GB if fits else 0),
            total_bytes=100 * GB,
            budget_bytes=int(MEMORY_TARGET * 100 * GB),
        )

    with patch.object(BatchSizeValidator, "probe_batch_size", side_effect=fake_probe):
        result = autotuner.estimate_optimal_batch_size()

    assert result == 5


def test_find_optimal_uses_estimate_and_logs_peak(dummy_cfg_and_dataset, caplog):
    """find_optimal_batch_size returns the estimate and logs its peak percent."""
    cfg, dataset, model_factory, device = dummy_cfg_and_dataset

    def estimate(self):
        self.chosen_peak_reserved_bytes = 80 * GB
        self.chosen_total_bytes = 100 * GB
        return 123

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner._gpu_cache_identity",
            return_value=None,
        ),
        patch.object(BatchSizeAutotuner, "estimate_optimal_batch_size", estimate),
        caplog.at_level(logging.INFO),
    ):
        result = find_optimal_batch_size(cfg, model_factory, dataset, device)

    assert result == 123
    assert "chosen batch size=123" in caplog.text
    assert "peak 80.0%" in caplog.text


def test_find_optimal_verifies_under_ddp_when_world_size_exceeds_one(
    dummy_cfg_and_dataset,
):
    """Multi-GPU jobs replace the single-GPU candidate with the DDP result."""
    cfg, dataset, model_factory, device = dummy_cfg_and_dataset

    def estimate(self):
        self.chosen_peak_reserved_bytes = 80 * GB
        self.chosen_total_bytes = 100 * GB
        return 64

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner._gpu_cache_identity",
            return_value=None,
        ),
        patch.object(BatchSizeAutotuner, "estimate_optimal_batch_size", estimate),
        patch(
            "neuracore.ml.trainers.batch_autotuner._resolve_batch_size_under_ddp",
            return_value=(32, 90 * GB, 100 * GB),
        ) as mock_ddp,
    ):
        result = find_optimal_batch_size(
            cfg, model_factory, dataset, device, world_size=2
        )

    assert result == 32
    assert mock_ddp.call_args.kwargs["candidate"] == 64
    assert mock_ddp.call_args.kwargs["world_size"] == 2
    assert mock_ddp.call_args.kwargs["search"] is True


def test_find_optimal_reuses_cache(dummy_cfg_and_dataset, tmp_path, caplog):
    """A second call with the same GPU, model, and config skips probing."""
    cfg, dataset, model_factory, device = dummy_cfg_and_dataset

    def estimate(self):
        self.chosen_peak_reserved_bytes = 80 * GB
        self.chosen_total_bytes = 100 * GB
        return 40

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("neuracore.ml.trainers.batch_autotuner.BATCH_SIZE_CACHE_DIR", tmp_path),
        patch(
            "neuracore.ml.trainers.batch_autotuner._gpu_cache_identity",
            return_value=("Tesla T4", 16 * GB),
        ),
        patch.object(
            BatchSizeAutotuner,
            "estimate_optimal_batch_size",
            side_effect=estimate,
            autospec=True,
        ) as mock_estimate,
        caplog.at_level(logging.INFO),
    ):
        first = find_optimal_batch_size(cfg, model_factory, dataset, device)
        second = find_optimal_batch_size(cfg, model_factory, dataset, device)

    assert first == 40
    assert second == 40
    mock_estimate.assert_called_once()
    assert "cache hit" in caplog.text
    assert list(tmp_path.glob("*.json"))


def test_cache_key_changes_with_cuda_alloc_conf(dummy_cfg_and_dataset, monkeypatch):
    """Allocator settings belong in the cache key so old measurements are unused."""
    from neuracore.ml.trainers.batch_autotuner import _cache_key

    cfg, _, _, device = dummy_cfg_and_dataset
    with patch(
        "neuracore.ml.trainers.batch_autotuner._gpu_cache_identity",
        return_value=("Tesla T4", 16 * GB),
    ):
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        with_expandable = _cache_key(cfg, device, 1, 2, 512)
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "")
        without_expandable = _cache_key(cfg, device, 1, 2, 512)

    assert with_expandable is not None
    assert without_expandable is not None
    assert with_expandable != without_expandable


def test_is_valid_batch_size_requires_ddp_agreement(dummy_cfg_and_dataset):
    """A fixed batch that fits on one GPU is still rejected when DDP does not."""
    cfg, dataset, model_factory, device = dummy_cfg_and_dataset
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner.BatchSizeValidator.probe_batch_size",
            return_value=_fitting_result(50 * GB, 100 * GB),
        ),
        patch(
            "neuracore.ml.trainers.batch_autotuner._resolve_batch_size_under_ddp",
            return_value=(None, 0, 0),
        ) as mock_ddp,
    ):
        result = is_valid_batch_size(
            cfg=cfg,
            model_factory=model_factory,
            dataset=dataset,
            batch_size=32,
            device=device,
            world_size=2,
        )

    assert result is False
    assert mock_ddp.call_args.kwargs["search"] is False


def test_resolve_batch_size_under_ddp_reads_spawn_result():
    """The parent returns the batch the DDP ranks agreed on."""
    device = torch.device("cuda:0")

    def spawn(entry, args, nprocs, join):
        assert nprocs == 2
        assert join is True
        result_queue = args[1]
        result_queue.put(("ok", 16, 70 * GB, 100 * GB))

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "neuracore.ml.trainers.batch_autotuner.torch_mp.spawn", side_effect=spawn
        ),
    ):
        batch_size, peak, total = _resolve_batch_size_under_ddp(
            model_factory=functools.partial(DummyModel, device=device),
            train_dataset=DummyDataset(length=64),
            train_dataloader_kwargs={},
            candidate=32,
            min_batch_size=2,
            world_size=2,
            search=True,
        )

    assert batch_size == 16
    assert peak == 70 * GB
    assert total == 100 * GB
