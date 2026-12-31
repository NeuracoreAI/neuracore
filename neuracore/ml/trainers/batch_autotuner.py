"""Auto-tuner for finding the optimal batch size for model training.

One process builds the model once and probes batch sizes 8 and 16 to measure
the memory each extra sample costs. The chosen batch fills 95% of the GPU
minus memory held outside PyTorch. A confirming probe accepts that size, and
a failure bisects down to the last size that fit. Multi-GPU jobs then repeat
the check under DistributedDataParallel.
"""

import gc
import hashlib
import json
import logging
import multiprocessing
import os
import queue as queue_module
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as torch_mp
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from torch.utils.data import DataLoader, Dataset

from neuracore.core.const import DEFAULT_CACHE_DIR
from neuracore.ml import BatchedTrainingOutputs, NeuracoreModel
from neuracore.ml.datasets.pytorch_synchronized_dataset import (
    PytorchSynchronizedDataset,
)
from neuracore.ml.logging.stream_handlers import build_stream_handlers
from neuracore.ml.utils.dataset_utils import split_train_val_datasets
from neuracore.ml.utils.device_utils import cpu_count
from neuracore.ml.utils.memory_monitor import MemoryMonitor, OutOfMemoryError
from neuracore.ml.utils.preprocessing import resolve_input_output_preprocessing

logger = logging.getLogger(__name__)

# expandable_segments must be set before the CUDA caching allocator starts.
# Training sets this in the process environment; keep a default here so a
# probe worker that imported this module first still gets the same allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Fraction of GPU memory the chosen batch may fill. Memory held outside
# PyTorch (driver, other processes, NCCL once it exists) is subtracted.
MEMORY_TARGET = 0.95

# Calibration probes. Their difference cancels fixed memory (weights, Adam).
_CALIBRATION_BATCH_SIZES = (8, 16)

# Warmup absorbs one-off allocations. The measured steps are the steady state.
_NUM_WARMUP_ITERATIONS = 1

# DDP verification runs this many optimizer steps (warmup plus measured).
DDP_PROBE_STEPS = 3

# Training's process group uses 12355. The probe group must not take that port.
_DDP_PROBE_PORT = "12356"

_WORKER_RESULT_SUCCESS = "ok"
_WORKER_RESULT_FAILURE = "fail"
_SUBPROCESS_TERMINATE_TIMEOUT_S = 5.0
_PROBE_POLL_TIMEOUT_S = 0.2

BATCH_SIZE_CACHE_DIR = DEFAULT_CACHE_DIR / "batch_size_cache"


@dataclass
class BatchProbeResult:
    """Result of probing a single batch size.

    Attributes:
        fitted: True when the batch ran without OOM, without allocator retries
            after warmup, and with peak reserved memory at or below the budget.
        peak_reserved_bytes: Peak reserved GPU memory during the measured
            steps. Warmup's cached blocks are released before measuring.
        total_bytes: Total VRAM of the probe device.
        outside_bytes: Memory held outside the PyTorch caching allocator.
        budget_bytes: ``MEMORY_TARGET * total - outside``.
        alloc_retries: Caching-allocator retries observed during the measured
            steps. Warmup retries are excluded.
        peak_allocated_bytes: Peak allocated (live tensor) memory during the
            measured steps. Logged for diagnosis; not part of the fit rule.
        reserved_after_warmup_bytes: Reserved memory right after warmup,
            before the cache is released. Logged for diagnosis.
    """

    fitted: bool
    peak_reserved_bytes: int = 0
    total_bytes: int = 0
    outside_bytes: int = 0
    budget_bytes: int = 0
    alloc_retries: int = 0
    peak_allocated_bytes: int = 0
    reserved_after_warmup_bytes: int = 0


class _BatchSizeEstimationError(Exception):
    """Raised when the per-sample slope cannot be used to predict a batch."""


def _memory_budget_bytes(device: torch.device) -> tuple[int, int, int]:
    """Return ``(budget, total, outside)`` for one GPU.

    Outside-PyTorch memory is whatever ``mem_get_info`` says is occupied
    beyond the caching allocator's reserved blocks.
    """
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    reserved_bytes = int(torch.cuda.memory_reserved(device))
    outside_bytes = max(0, int(total_bytes) - int(free_bytes) - reserved_bytes)
    budget_bytes = int(MEMORY_TARGET * int(total_bytes) - outside_bytes)
    return max(0, budget_bytes), int(total_bytes), outside_bytes


def _fits_within_budget(result: BatchProbeResult) -> bool:
    """Return True when a probe result is inside the shared memory target.

    A batch that merely avoided an exception is not enough: allocator retries
    and a peak above ``95% of VRAM minus non-PyTorch memory`` both reject it.
    """
    if not result.fitted or result.alloc_retries > 0:
        return False
    if result.total_bytes <= 0:
        return False
    budget_bytes = result.budget_bytes
    if budget_bytes <= 0:
        budget_bytes = int(
            MEMORY_TARGET * result.total_bytes - max(0, result.outside_bytes)
        )
    return result.peak_reserved_bytes <= budget_bytes


def _calibration_pair(
    min_batch_size: int, max_batch_size: int
) -> tuple[int, int | None]:
    """Return the two probe sizes used to measure memory per sample.

    Prefers 8 and 16 when both sit inside ``[min_batch_size, max_batch_size]``.
    Otherwise returns the two smallest distinct sizes in that range. A range
    of one size returns ``(size, None)``.
    """
    if min_batch_size > max_batch_size:
        raise ValueError(
            f"min_batch_size ({min_batch_size}) must be "
            f"<= max_batch_size ({max_batch_size})"
        )
    low_cal, high_cal = _CALIBRATION_BATCH_SIZES
    if min_batch_size <= low_cal and high_cal <= max_batch_size:
        return low_cal, high_cal
    if min_batch_size == max_batch_size:
        return min_batch_size, None
    return min_batch_size, min_batch_size + 1


def _predict_batch_size(
    low: int,
    low_peak: int,
    high: int,
    high_peak: int,
    budget_bytes: int,
    min_batch_size: int,
    max_batch_size: int,
) -> int:
    """Predict the batch that fills ``budget_bytes`` from two probe points.

    ``peak(high) - peak(low)`` cancels fixed memory, so the slope is the
    cost of one extra sample.

    Raises:
        _BatchSizeEstimationError: The two sizes match or memory does not grow.
    """
    if high == low:
        raise _BatchSizeEstimationError("probe batch sizes are identical")
    slope = (high_peak - low_peak) / (high - low)
    if slope <= 0:
        raise _BatchSizeEstimationError(
            f"non-positive memory slope ({slope:.0f} bytes/sample); "
            "linear model unusable"
        )
    predicted = low + int((budget_bytes - low_peak) / slope)
    clamped = max(min_batch_size, min(predicted, max_batch_size))
    logger.info(
        "[autotune:fit] slope(%s,%s)=%.1f MB/sample | budget=%.3f GB | "
        "predicted=%s | clamped=%s",
        low,
        high,
        slope / (1024**2),
        budget_bytes / (1024**3),
        predicted,
        clamped,
    )
    return clamped


def _bisect_sizes(lo_fit: int, hi_fail: int, fits: Callable[[int], bool]) -> int:
    """Return the largest size in ``(lo_fit, hi_fail)`` for which ``fits`` is true.

    ``lo_fit`` is already known to fit and ``hi_fail`` is already known not to.
    """
    while lo_fit + 1 < hi_fail:
        mid = (lo_fit + hi_fail) // 2
        if fits(mid):
            lo_fit = mid
        else:
            hi_fail = mid
    return lo_fit


def _log_probe(batch_size: int, result: BatchProbeResult) -> None:
    """Log the measured peak reserved memory for one probe."""
    pct = (
        100.0 * result.peak_reserved_bytes / result.total_bytes
        if result.total_bytes
        else 0.0
    )
    logger.info(
        "[autotune:estimate] probe batch=%s -> peak reserved %.3f GB "
        "(%.1f%% of %.3f GB total) budget=%.3f GB fitted=%s retries=%s "
        "peak allocated=%.3f GB reserved after warmup=%.3f GB",
        batch_size,
        result.peak_reserved_bytes / (1024**3),
        pct,
        result.total_bytes / (1024**3),
        result.budget_bytes / (1024**3),
        result.fitted,
        result.alloc_retries,
        result.peak_allocated_bytes / (1024**3),
        result.reserved_after_warmup_bytes / (1024**3),
    )


def _log_chosen_batch(
    batch_size: int,
    peak_reserved_bytes: int,
    total_bytes: int,
    elapsed_s: float,
    *,
    cached: bool,
) -> None:
    """Log the batch training will use, including its measured peak percent."""
    pct = 100.0 * peak_reserved_bytes / total_bytes if total_bytes else 0.0
    cache_note = " | cache hit" if cached else ""
    logger.info(
        "[autotune] ===== done in %.2fs | chosen batch size=%s | "
        "peak %.1f%% of %.3f GB%s =====",
        elapsed_s,
        batch_size,
        pct,
        total_bytes / (1024**3),
        cache_note,
    )


class ProbeSession:
    """One subprocess that builds the model once and runs every probe.

    A CUDA OOM stays inside the child and comes back as ``fitted=False``.
    The child exiting, or reporting any exception that is not an OOM, raises
    in the parent instead of being treated as "batch too big".
    """

    def __init__(
        self,
        model_factory: Callable[[], NeuracoreModel],
        device: torch.device,
        train_dataset: Dataset,
        train_dataloader_kwargs: dict[str, Any],
        num_iterations: int,
    ):
        """Initialize a probe session that has not spawned its worker yet."""
        self._model_factory = model_factory
        self._device = device
        self._train_dataset = train_dataset
        self._train_dataloader_kwargs = train_dataloader_kwargs
        self._num_iterations = num_iterations
        self._ctx = multiprocessing.get_context("spawn")
        self._command_queue: Any = None
        self._result_queue: Any = None
        self._proc: Any = None
        self._closed = False

    def start(self) -> None:
        """Spawn the probe worker."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        self._command_queue = self._ctx.Queue()
        self._result_queue = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_probe_session_worker,
            args=(
                self._command_queue,
                self._result_queue,
                self._model_factory,
                self._train_dataset,
                self._train_dataloader_kwargs,
                self._num_iterations,
                str(self._device),
            ),
        )
        self._proc.start()

    def probe(self, batch_size: int) -> BatchProbeResult:
        """Run one batch size in the already-started worker."""
        if self._proc is None:
            raise RuntimeError("Probe session is not started")
        logger.info("Probing batch size: %s", batch_size)
        start_time = time.perf_counter()
        self._command_queue.put(("probe", batch_size))
        status, payload = self._wait_for_result(batch_size)
        if status == _WORKER_RESULT_FAILURE:
            raise RuntimeError(
                f"Unexpected failure while probing batch size {batch_size}: {payload}"
            )
        if status != _WORKER_RESULT_SUCCESS:
            raise RuntimeError(
                f"Unexpected probe status {status!r} for batch size {batch_size}"
            )
        result: BatchProbeResult = payload
        logger.info(
            "Probing batch size %s took %.2fs (%s)",
            batch_size,
            time.perf_counter() - start_time,
            "fit" if result.fitted else "OOM",
        )
        return result

    def close(self) -> None:
        """Stop the worker. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        try:
            if proc is not None:
                if proc.is_alive():
                    try:
                        self._command_queue.put(("stop",))
                    except (OSError, ValueError, RuntimeError):
                        logger.debug(
                            "Failed to signal the probe worker to stop",
                            exc_info=True,
                        )
                proc.join(timeout=_SUBPROCESS_TERMINATE_TIMEOUT_S)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=_SUBPROCESS_TERMINATE_TIMEOUT_S)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
        finally:
            for q in (self._command_queue, self._result_queue):
                if q is None:
                    continue
                try:
                    q.close()
                    q.join_thread()
                except (OSError, ValueError, RuntimeError):
                    logger.debug("Failed to close a probe queue", exc_info=True)

    def _wait_for_result(self, batch_size: int) -> tuple[str, Any]:
        while True:
            try:
                return self._result_queue.get(timeout=_PROBE_POLL_TIMEOUT_S)
            except queue_module.Empty:
                proc = self._proc
                if proc is not None and not proc.is_alive():
                    raise RuntimeError(
                        "Batch size probe worker crashed "
                        f"(exit {proc.exitcode}) while probing batch size "
                        f"{batch_size}."
                    ) from None


def _probe_session_worker(
    command_queue: Any,
    result_queue: Any,
    model_factory: Callable[[], NeuracoreModel],
    train_dataset: Dataset,
    train_dataloader_kwargs: dict[str, Any],
    num_iterations: int,
    device_str: str,
) -> None:
    """Subprocess entrypoint. Builds the model once, then serves probes."""
    logging.basicConfig(level=logging.INFO, handlers=build_stream_handlers())
    worker_logger = logging.getLogger(__name__)
    try:
        device = torch.device(device_str)
        model = model_factory().to(device)
        optimizers: list[torch.optim.Optimizer] | None = None
    except BaseException as exc:
        worker_logger.exception("Unhandled exception while building the probe model")
        try:
            result_queue.put((_WORKER_RESULT_FAILURE, repr(exc)))
        except (OSError, ValueError, RuntimeError):
            worker_logger.debug(
                "Failed to report the probe-model failure", exc_info=True
            )
        return

    while True:
        command = command_queue.get()
        if command[0] == "stop":
            return
        batch_size = int(command[1])
        try:
            optimizers = _rebuild_probe_optimizers(model, optimizers, device)
            result = _probe_batch_size(
                model=model,
                train_dataset=train_dataset,
                train_dataloader_kwargs=train_dataloader_kwargs,
                num_iterations=num_iterations,
                batch_size=batch_size,
                device=device,
                optimizers=optimizers,
            )
            result_queue.put((_WORKER_RESULT_SUCCESS, result))
        except BaseException as exc:
            worker_logger.exception(
                "Unhandled exception while probing batch size %s",
                batch_size,
            )
            try:
                result_queue.put((_WORKER_RESULT_FAILURE, repr(exc)))
            except (OSError, ValueError, RuntimeError):
                worker_logger.debug("Failed to report the probe failure", exc_info=True)
            return


def _rebuild_probe_optimizers(
    model: NeuracoreModel,
    optimizers: list[torch.optim.Optimizer] | None,
    device: torch.device,
) -> list[torch.optim.Optimizer]:
    """Drop previous optimizer state so this probe builds it at the new batch.

    Adam allocates its state on the first ``step()``. Reusing that state from
    an earlier, smaller probe would measure a layout that validation and
    training never have. Building a new optimizer allocates no GPU memory
    until that first step, which warmup then runs at the probed batch size.
    """
    model.zero_grad(set_to_none=True)
    if optimizers is not None:
        for optimizer in optimizers:
            optimizer.state.clear()
        del optimizers
    gc.collect()
    if torch.cuda.is_available() and "cuda" in device.type:
        torch.cuda.empty_cache()
    return model.configure_optimizers()


def _probe_batch_size(
    model: NeuracoreModel,
    train_dataset: Dataset,
    train_dataloader_kwargs: dict[str, Any],
    num_iterations: int,
    batch_size: int,
    device: torch.device,
    optimizers: list[torch.optim.Optimizer] | None = None,
    forward_batch: Callable[..., BatchedTrainingOutputs] | None = None,
) -> BatchProbeResult:
    """Run one probe and measure steady-state reserved memory.

    ``fitted`` is False for CUDA OOM, RAM OOM, allocator retries after warmup,
    or a peak above the shared budget. Any other exception propagates.
    """
    train_loader = None
    try:
        # RAM only. The GPU decision is the shared budget, not a second cap.
        memory_monitor = MemoryMonitor(max_ram_utilization=0.8, gpu_id=None)
        if optimizers is None:
            optimizers = _rebuild_probe_optimizers(model, None, device)

        train_loader = DataLoader(
            train_dataset,
            **{
                **train_dataloader_kwargs,
                "batch_size": batch_size,
                "shuffle": False,
                "drop_last": False,
                "num_workers": 0,
                "persistent_workers": False,
                "pin_memory": False,
                "prefetch_factor": None,
            },
        )

        if torch.cuda.is_available():
            torch.cuda.reset_accumulated_memory_stats(device)

        if _NUM_WARMUP_ITERATIONS > 0:
            _train_probe(
                model,
                train_loader,
                optimizers,
                memory_monitor,
                _NUM_WARMUP_ITERATIONS,
                device,
                forward_batch=forward_batch,
            )

        retries_after_warmup = 0
        reserved_after_warmup_bytes = 0
        if torch.cuda.is_available():
            retries_after_warmup = int(
                torch.cuda.memory_stats(device).get("num_alloc_retries", 0)
            )
            reserved_after_warmup_bytes = int(torch.cuda.memory_reserved(device))
            # reset_peak_memory_stats starts the peak from the memory reserved
            # now, not from zero. Warmup's one-off blocks (first-step
            # workspaces, algorithm search) are still cached at this point, so
            # without releasing them the measured peak is warmup's high-water
            # mark. That mark is higher in a fresh process than in a reused
            # worker, which is how the same batch measured differently.
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        _train_probe(
            model,
            train_loader,
            optimizers,
            memory_monitor,
            num_iterations,
            device,
            forward_batch=forward_batch,
        )

        if not torch.cuda.is_available():
            return BatchProbeResult(fitted=False)

        alloc_retries = (
            int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))
            - retries_after_warmup
        )
        peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device))
        peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
        budget_bytes, total_bytes, outside_bytes = _memory_budget_bytes(device)
        fitted = alloc_retries == 0 and peak_reserved_bytes <= budget_bytes
        logger.info(
            "Batch size %s %s (peak reserved: %.2f GB / %.2f GB, budget: %.2f GB, "
            "peak allocated: %.2f GB, reserved after warmup: %.2f GB, retries=%s)",
            batch_size,
            "succeeded" if fitted else "exceeded the memory target",
            peak_reserved_bytes / (1024**3),
            total_bytes / (1024**3),
            budget_bytes / (1024**3),
            peak_allocated_bytes / (1024**3),
            reserved_after_warmup_bytes / (1024**3),
            alloc_retries,
        )
        return BatchProbeResult(
            fitted=fitted,
            peak_reserved_bytes=peak_reserved_bytes,
            total_bytes=total_bytes,
            outside_bytes=outside_bytes,
            budget_bytes=budget_bytes,
            alloc_retries=alloc_retries,
            peak_allocated_bytes=peak_allocated_bytes,
            reserved_after_warmup_bytes=reserved_after_warmup_bytes,
        )

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if (
            isinstance(e, torch.cuda.OutOfMemoryError)
            or "out of memory" in str(e).lower()
        ):
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            logger.error("Batch size %s failed due to OOM error", batch_size)
            return BatchProbeResult(fitted=False)

        logger.exception("RuntimeError while probing batch size %s", batch_size)
        raise

    except OutOfMemoryError as e:
        logger.error("Batch size %s failed due to RAM OOM error: %s", batch_size, e)
        return BatchProbeResult(fitted=False)

    except ValueError as e:
        if "more than 1 value per channel" in str(e):
            raise ValueError(
                f"Batch size {batch_size} is incompatible with BatchNorm layers "
                "(they require more than 1 sample per channel in training mode). "
                "Set min_batch_size >= 2 in your training config."
            ) from e
        raise

    finally:
        del train_loader
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize(device)
            except (torch.cuda.OutOfMemoryError, RuntimeError):
                logger.debug(
                    "CUDA synchronize failed during probe cleanup", exc_info=True
                )
            torch.cuda.empty_cache()
        gc.collect()


def _train_probe(
    model: NeuracoreModel,
    data_loader: DataLoader,
    optimizers: list[torch.optim.Optimizer],
    memory_monitor: MemoryMonitor,
    num_iterations: int,
    device: torch.device,
    forward_batch: Callable[..., BatchedTrainingOutputs] | None = None,
) -> None:
    """Run a short training loop for memory profiling."""
    step = forward_batch or model.training_step
    model.train()

    for optimizer in optimizers:
        optimizer.zero_grad()

    i = 0
    while i < num_iterations:
        for batch in data_loader:
            memory_monitor.check_memory(log=True)
            batch = batch.to(device)
            outputs: BatchedTrainingOutputs = step(batch)
            loss = sum(outputs.losses.values()).mean()
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()
            memory_monitor.check_memory(log=True)
            for optimizer in optimizers:
                optimizer.zero_grad()
            del batch, outputs, loss
            i += 1
            if i >= num_iterations:
                break


class BatchSizeValidator:
    """Probe batch sizes on one GPU.

    With ``open()``, every probe reuses one worker and one model. Without it,
    each call is a one-shot session.
    """

    def __init__(
        self,
        model_factory: Callable[[], NeuracoreModel],
        device: torch.device,
        train_dataset: Dataset,
        train_dataloader_kwargs: dict[str, Any],
        num_iterations: int = 2,
    ):
        """Initialize a batch-size validator."""
        self.device = device
        if not torch.cuda.is_available() or "cuda" not in self.device.type:
            raise ValueError("Batch size testing is only supported on GPUs.")
        self.model_factory = model_factory
        self.train_dataset = train_dataset
        self.train_dataloader_kwargs = train_dataloader_kwargs
        self.num_iterations = num_iterations
        self._session: ProbeSession | None = None
        self._keep_session = False

    def open(self) -> None:
        """Reuse one probe worker for later ``probe_batch_size`` calls."""
        self._keep_session = True

    def close(self) -> None:
        """Stop a reused probe worker."""
        self._keep_session = False
        if self._session is not None:
            self._session.close()
            self._session = None

    def probe_batch_size(self, batch_size: int) -> BatchProbeResult:
        """Probe ``batch_size`` and return its measured memory."""
        if self._keep_session:
            if self._session is None:
                self._session = self._start_session()
            return self._session.probe(batch_size)
        session = self._start_session()
        try:
            return session.probe(batch_size)
        finally:
            session.close()

    def test_batch_size(self, batch_size: int) -> bool:
        """Return True if ``batch_size`` satisfies the shared fit rule."""
        return _fits_within_budget(self.probe_batch_size(batch_size))

    def _start_session(self) -> ProbeSession:
        session = ProbeSession(
            model_factory=self.model_factory,
            device=self.device,
            train_dataset=self.train_dataset,
            train_dataloader_kwargs=self.train_dataloader_kwargs,
            num_iterations=self.num_iterations,
        )
        session.start()
        return session


class BatchSizeAutotuner:
    """Find the largest per-GPU batch that fills the shared memory target."""

    def __init__(
        self,
        model_factory: Callable[[], NeuracoreModel],
        device: torch.device,
        train_dataset: Dataset,
        train_dataloader_kwargs: dict[str, Any] | None = None,
        min_batch_size: int = 2,
        max_batch_size: int = 512,
        num_iterations: int = 2,
    ):
        """Initialize the batch size auto-tuner."""
        assert num_iterations >= 2, "At least two consecutive batches must be loaded"
        self.train_dataset = train_dataset
        self.train_dataloader_kwargs = train_dataloader_kwargs or {}
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.num_iterations = num_iterations
        self.device = device
        self.chosen_peak_reserved_bytes = 0
        self.chosen_total_bytes = 0

        if not torch.cuda.is_available() or "cuda" not in self.device.type:
            raise ValueError("Autotuning batch size is only supported on GPUs.")
        if min_batch_size > max_batch_size:
            raise ValueError(
                f"min_batch_size ({min_batch_size}) must be "
                f"<= max_batch_size ({max_batch_size})"
            )
        if len(train_dataset) < min_batch_size:
            raise ValueError(
                f"Dataset size ({len(train_dataset)}) is smaller "
                f"than min_batch_size ({min_batch_size})"
            )

        self.validator = BatchSizeValidator(
            model_factory=model_factory,
            device=self.device,
            train_dataset=self.train_dataset,
            train_dataloader_kwargs=self.train_dataloader_kwargs,
            num_iterations=self.num_iterations,
        )

    def estimate_optimal_batch_size(self) -> int:
        """Return the largest batch whose probe fits the shared memory target.

        Probes 8 and 16 (or the two smallest legal sizes), predicts the batch
        that fills the budget, confirms it, and bisects if the confirmation
        does not fit.

        Raises:
            OutOfMemoryError: Even ``min_batch_size`` does not fit.
        """
        self.validator.open()
        try:
            return self._estimate()
        finally:
            self.validator.close()

    def _remember(self, batch_size: int, result: BatchProbeResult) -> None:
        self.chosen_peak_reserved_bytes = result.peak_reserved_bytes
        self.chosen_total_bytes = result.total_bytes
        logger.info(
            "[autotune:estimate] selected batch %s (peak %.1f%%)",
            batch_size,
            (
                100.0 * result.peak_reserved_bytes / result.total_bytes
                if result.total_bytes
                else 0.0
            ),
        )

    def _probe(self, batch_size: int) -> BatchProbeResult:
        result = self.validator.probe_batch_size(batch_size)
        _log_probe(batch_size, result)
        return result

    def _estimate(self) -> int:
        low, high = _calibration_pair(self.min_batch_size, self.max_batch_size)
        logger.info(
            "[autotune:estimate] calibration=%s range=[%s, %s] target=%.0f%%",
            (low, high),
            self.min_batch_size,
            self.max_batch_size,
            100.0 * MEMORY_TARGET,
        )
        if high is None:
            result = self._probe(low)
            if not result.fitted:
                raise OutOfMemoryError(
                    f"Batch size {low} does not fit.",
                    device=str(self.device),
                )
            self._remember(low, result)
            return low

        low_result = self._probe(low)
        if not low_result.fitted:
            return self._shrink_below(low)

        high_result = self._probe(high)
        if not high_result.fitted:
            chosen, chosen_result = self._bisect(low, low_result, high)
            self._remember(chosen, chosen_result)
            return chosen

        try:
            predicted = _predict_batch_size(
                low,
                low_result.peak_reserved_bytes,
                high,
                high_result.peak_reserved_bytes,
                high_result.budget_bytes,
                self.min_batch_size,
                self.max_batch_size,
            )
        except _BatchSizeEstimationError as exc:
            logger.warning(
                "[autotune:estimate] unusable slope (%s); searching upward from %s",
                exc,
                high,
            )
            return self._search_upward(high, high_result)

        if predicted <= high:
            self._remember(high, high_result)
            return high

        predicted_result = self._probe(predicted)
        if predicted_result.fitted:
            self._remember(predicted, predicted_result)
            return predicted
        chosen, chosen_result = self._bisect(high, high_result, predicted)
        self._remember(chosen, chosen_result)
        return chosen

    def _shrink_below(self, failed: int) -> int:
        """Bisect from ``min_batch_size`` up to a calibration size that did not fit."""
        if failed <= self.min_batch_size:
            raise OutOfMemoryError(
                f"Smallest batch size {self.min_batch_size} does not fit.",
                device=str(self.device),
            )
        min_result = self._probe(self.min_batch_size)
        if not min_result.fitted:
            raise OutOfMemoryError(
                f"Smallest batch size {self.min_batch_size} does not fit.",
                device=str(self.device),
            )
        if self.min_batch_size + 1 >= failed:
            self._remember(self.min_batch_size, min_result)
            return self.min_batch_size
        chosen, chosen_result = self._bisect(self.min_batch_size, min_result, failed)
        self._remember(chosen, chosen_result)
        return chosen

    def _search_upward(self, known_fit: int, known_result: BatchProbeResult) -> int:
        """Probe ``max_batch_size`` and bisect if a flat slope cannot predict it."""
        if known_fit >= self.max_batch_size:
            self._remember(known_fit, known_result)
            return known_fit
        max_result = self._probe(self.max_batch_size)
        if max_result.fitted:
            self._remember(self.max_batch_size, max_result)
            return self.max_batch_size
        chosen, chosen_result = self._bisect(
            known_fit, known_result, self.max_batch_size
        )
        self._remember(chosen, chosen_result)
        return chosen

    def _bisect(
        self,
        lo_fit: int,
        lo_result: BatchProbeResult,
        hi_fail: int,
    ) -> tuple[int, BatchProbeResult]:
        best_size = lo_fit
        best_result = lo_result

        def fits(batch_size: int) -> bool:
            nonlocal best_size, best_result
            result = self._probe(batch_size)
            if result.fitted:
                best_size = batch_size
                best_result = result
                return True
            return False

        chosen = _bisect_sizes(lo_fit, hi_fail, fits)
        if chosen != best_size:
            # ``lo_fit`` itself was the largest fit and was never re-probed.
            return lo_fit, lo_result
        return best_size, best_result


def _init_ddp_probe_group(rank: int, world_size: int) -> None:
    """Start a NCCL group on the probe port, not training's port."""
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = _DDP_PROBE_PORT
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def _destroy_ddp_probe_group() -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


def _ddp_probe_entry(
    rank: int,
    world_size: int,
    result_queue: Any,
    model_factory: Callable[[], NeuracoreModel],
    train_dataset: Dataset,
    train_dataloader_kwargs: dict[str, Any],
    candidate: int,
    min_batch_size: int,
    search: bool,
    num_iterations: int,
) -> None:
    """Rank entry for the multi-GPU confirming probe.

    Every rank runs the same sizes. An OOM flag is combined with
    ``all_reduce(MAX)`` so the ranks agree before bisecting.
    """
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from neuracore.ml.trainers.distributed_trainer import NestedModule

    logging.basicConfig(level=logging.INFO, handlers=build_stream_handlers())
    _init_ddp_probe_group(rank, world_size)
    device = torch.device("cuda", rank)
    try:
        model = model_factory().to(device)
        optimizers: list[torch.optim.Optimizer] | None = None
        wrapped = DDP(
            NestedModule(model).to(device),
            device_ids=[rank],
            find_unused_parameters=False,
        )

        def fits(batch_size: int) -> tuple[bool, int, int]:
            nonlocal optimizers
            local_bad = 0
            local_crash = 0
            peak = 0
            total = 0
            try:
                optimizers = _rebuild_probe_optimizers(model, optimizers, device)
                result = _probe_batch_size(
                    model=model,
                    train_dataset=train_dataset,
                    train_dataloader_kwargs=train_dataloader_kwargs,
                    num_iterations=num_iterations,
                    batch_size=batch_size,
                    device=device,
                    optimizers=optimizers,
                    forward_batch=wrapped,
                )
                peak = result.peak_reserved_bytes
                total = result.total_bytes
                if not result.fitted:
                    local_bad = 1
            except (torch.cuda.OutOfMemoryError, OutOfMemoryError):
                local_bad = 1
                torch.cuda.empty_cache()
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    local_bad = 1
                    torch.cuda.empty_cache()
                else:
                    local_crash = 1
            except Exception:
                logger.exception("DDP batch probe crashed at batch size %s", batch_size)
                local_crash = 1

            bad_t = torch.tensor([local_bad], device=device, dtype=torch.int32)
            crash_t = torch.tensor([local_crash], device=device, dtype=torch.int32)
            peak_t = torch.tensor([peak], device=device, dtype=torch.int64)
            dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
            dist.all_reduce(crash_t, op=dist.ReduceOp.MAX)
            dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
            if int(crash_t.item()):
                raise RuntimeError(
                    f"DDP batch probe crashed at batch size {batch_size}"
                )
            return int(bad_t.item()) == 0, int(peak_t.item()), total

        outcome = _ddp_agree_on_batch(
            candidate=candidate,
            min_batch_size=min_batch_size,
            search=search,
            fits=fits,
        )
        if rank == 0:
            result_queue.put(outcome)
    finally:
        _destroy_ddp_probe_group()


def _ddp_agree_on_batch(
    candidate: int,
    min_batch_size: int,
    search: bool,
    fits: Callable[[int], tuple[bool, int, int]],
) -> tuple[str, int, int, int]:
    """Confirm ``candidate`` and, when ``search`` is set, bisect on failure.

    Returns ``(kind, batch_size, peak, total)`` where ``kind`` is ``ok``,
    ``reject``, or ``oom``.
    """
    ok, peak, total = fits(candidate)
    if ok:
        return ("ok", candidate, peak, total)
    if not search:
        return ("reject", 0, 0, 0)
    min_ok, min_peak, min_total = fits(min_batch_size)
    if not min_ok:
        return (
            "oom",
            min_batch_size,
            0,
            0,
        )
    best_peak = min_peak
    best_total = min_total

    def size_fits(batch_size: int) -> bool:
        nonlocal best_peak, best_total
        size_ok, size_peak, size_total = fits(batch_size)
        if size_ok:
            best_peak = size_peak
            best_total = size_total
        return size_ok

    chosen = _bisect_sizes(min_batch_size, candidate, size_fits)
    if chosen == min_batch_size:
        return ("ok", min_batch_size, min_peak, min_total)
    return ("ok", chosen, best_peak, best_total)


def _resolve_batch_size_under_ddp(
    model_factory: Callable[[], NeuracoreModel],
    train_dataset: Dataset,
    train_dataloader_kwargs: dict[str, Any],
    candidate: int,
    min_batch_size: int,
    world_size: int,
    search: bool,
    num_iterations: int = 2,
) -> tuple[int | None, int, int]:
    """Run the DDP probe on every GPU and return ``(batch, peak, total)``.

    ``batch`` is None when ``search`` is False and the candidate does not fit.
    """
    if world_size < 2:
        raise ValueError("DDP batch probing requires world_size >= 2")
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    torch_mp.spawn(
        _ddp_probe_entry,
        args=(
            world_size,
            result_queue,
            model_factory,
            train_dataset,
            train_dataloader_kwargs,
            candidate,
            min_batch_size,
            search,
            num_iterations,
        ),
        nprocs=world_size,
        join=True,
    )
    kind, batch_size, peak, total = result_queue.get()
    try:
        result_queue.close()
        result_queue.join_thread()
    except (OSError, ValueError, RuntimeError):
        logger.debug("Failed to close the DDP result queue", exc_info=True)
    if kind == "oom":
        raise OutOfMemoryError(
            f"Smallest batch size {min_batch_size} does not fit under DDP.",
            device="cuda",
        )
    if kind == "reject":
        return None, 0, 0
    if kind != "ok":
        raise RuntimeError(f"Unexpected DDP probe result {kind!r}")
    return int(batch_size), int(peak), int(total)


def _gpu_cache_identity(device: torch.device) -> tuple[str, int] | None:
    """Return ``(gpu name, total bytes)``, or None when that cannot be read."""
    try:
        props = torch.cuda.get_device_properties(device)
        return str(props.name), int(props.total_memory)
    except (RuntimeError, ValueError, AttributeError, AssertionError):
        logger.warning("Skipping batch-size cache: GPU identity is unavailable")
        return None


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _config_fragment(cfg: DictConfig, key: str) -> Any:
    node = cfg.get(key)
    if node is None:
        return None
    try:
        return _json_ready(OmegaConf.to_container(node, resolve=True))
    except (OmegaConfBaseException, ValueError, TypeError):
        return _json_ready(node)


def _cache_key(
    cfg: DictConfig,
    device: torch.device,
    world_size: int,
    min_batch_size: int,
    max_batch_size: int,
) -> str | None:
    identity = _gpu_cache_identity(device)
    if identity is None:
        return None
    gpu_name, total_bytes = identity
    payload = {
        "gpu_name": gpu_name,
        "gpu_total_bytes": total_bytes,
        "world_size": world_size,
        "min_batch_size": min_batch_size,
        "max_batch_size": max_batch_size,
        "input_observation_horizon": cfg.get("input_observation_horizon"),
        "input_observation_stride": cfg.get("input_observation_stride"),
        "output_prediction_horizon": cfg.get("output_prediction_horizon"),
        "frequency": cfg.get("frequency"),
        "algorithm": _config_fragment(cfg, "algorithm"),
        "algorithm_params": _config_fragment(cfg, "algorithm_params"),
        "algorithm_id": cfg.get("algorithm_id"),
        "train_preprocessing": _config_fragment(cfg, "train_preprocessing"),
        "inference_preprocessing": _config_fragment(cfg, "inference_preprocessing"),
        "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_path(key: str) -> Path:
    return BATCH_SIZE_CACHE_DIR / f"{key}.json"


def _load_cached_batch_size(key: str | None) -> tuple[int, int, int] | None:
    if key is None:
        return None
    path = _cache_path(key)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
        batch_size = int(payload["batch_size"])
        peak = int(payload["peak_reserved_bytes"])
        total = int(payload["total_bytes"])
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("Ignoring unreadable batch-size cache at %s", path)
        return None
    if batch_size < 1 or total <= 0:
        return None
    logger.info("Using cached batch size %s from %s", batch_size, path)
    return batch_size, peak, total


def _store_cached_batch_size(
    key: str | None,
    batch_size: int,
    peak_reserved_bytes: int,
    total_bytes: int,
) -> None:
    if (
        key is None
        or not isinstance(batch_size, int)
        or not isinstance(peak_reserved_bytes, int)
        or not isinstance(total_bytes, int)
        or total_bytes <= 0
        or batch_size < 1
    ):
        return
    path = _cache_path(key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                "batch_size": batch_size,
                "peak_reserved_bytes": peak_reserved_bytes,
                "total_bytes": total_bytes,
            })
        )
    except OSError:
        logger.warning("Could not write batch-size cache at %s", path)


def find_optimal_batch_size(
    cfg: DictConfig,
    model_factory: Callable[[], NeuracoreModel],
    dataset: PytorchSynchronizedDataset,
    device: torch.device,
    world_size: int = 1,
) -> int:
    """Tune the per-GPU batch size and cache it for this GPU, model, and config."""
    train_dataset, _ = _split_train_val_dataset(cfg, dataset)
    max_batch_size = (
        cfg.max_batch_size if "max_batch_size" in cfg else len(train_dataset)
    )
    if max_batch_size > len(train_dataset):
        logger.info(
            "max_batch_size (%d) exceeds train dataset size (%d); clamping to %d",
            max_batch_size,
            len(train_dataset),
            len(train_dataset),
        )
        max_batch_size = len(train_dataset)

    min_batch_size = cfg.min_batch_size if "min_batch_size" in cfg else 2
    if min_batch_size > len(train_dataset):
        logger.info(
            "min_batch_size (%d) exceeds train dataset size (%d); clamping to %d",
            min_batch_size,
            len(train_dataset),
            len(train_dataset),
        )
        min_batch_size = len(train_dataset)

    num_train_workers = min(cfg.num_train_workers, cpu_count())
    dataloader_kwargs = {
        "collate_fn": dataset.collate_fn,
        "num_workers": num_train_workers,
        "persistent_workers": num_train_workers > 0,
        "pin_memory": True,
    }

    device_desc = str(device)
    if "cuda" in device.type and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(device)
            device_desc = f"{props.name} ({props.total_memory / (1024**3):.1f} GB)"
        except (RuntimeError, AssertionError):
            pass

    logger.info(
        "[autotune] ===== starting batch-size autotune =====\n"
        "  device:        %s\n"
        "  world size:    %s\n"
        "  train dataset: %s samples\n"
        "  batch range:   [%s, %s]\n"
        "  dataloader workers: train=%s",
        device_desc,
        world_size,
        len(train_dataset),
        min_batch_size,
        max_batch_size,
        num_train_workers,
    )

    cache_key = _cache_key(cfg, device, world_size, min_batch_size, max_batch_size)
    cached = _load_cached_batch_size(cache_key)
    if cached is not None:
        batch_size, peak, total = cached
        _log_chosen_batch(batch_size, peak, total, 0.0, cached=True)
        return batch_size

    start_time = time.perf_counter()
    autotuner = BatchSizeAutotuner(
        model_factory=model_factory,
        device=device,
        train_dataset=train_dataset,
        train_dataloader_kwargs=dataloader_kwargs,
        min_batch_size=min_batch_size,
        max_batch_size=max_batch_size,
    )
    optimal_batch_size = autotuner.estimate_optimal_batch_size()
    peak = autotuner.chosen_peak_reserved_bytes
    total = autotuner.chosen_total_bytes
    if not isinstance(peak, int):
        peak = 0
    if not isinstance(total, int):
        total = 0

    if world_size > 1:
        resolved, peak, total = _resolve_batch_size_under_ddp(
            model_factory=model_factory,
            train_dataset=train_dataset,
            train_dataloader_kwargs={"collate_fn": dataset.collate_fn},
            candidate=optimal_batch_size,
            min_batch_size=min_batch_size,
            world_size=world_size,
            search=True,
        )
        if resolved is None:
            raise OutOfMemoryError(
                f"Batch size {optimal_batch_size} does not fit under DDP.",
                device=str(device),
            )
        optimal_batch_size = resolved

    elapsed = time.perf_counter() - start_time
    _store_cached_batch_size(cache_key, optimal_batch_size, peak, total)
    _log_chosen_batch(optimal_batch_size, peak, total, elapsed, cached=False)
    return optimal_batch_size


def is_valid_batch_size(
    cfg: DictConfig,
    model_factory: Callable[[], NeuracoreModel],
    dataset: PytorchSynchronizedDataset,
    batch_size: int,
    device: torch.device,
    world_size: int = 1,
) -> bool:
    """Return True when ``batch_size`` fits the same target the autotuner uses.

    Multi-GPU jobs also require the batch to survive the DDP probe. A crash
    in the probe raises; it does not count as a rejection.
    """
    train_dataset, _ = _split_train_val_dataset(cfg, dataset)

    if batch_size > len(train_dataset):
        batch_size = len(train_dataset)
        logger.info(
            "Batch size %s exceeds train dataset size %s; clamping to train "
            "dataset size",
            batch_size,
            len(train_dataset),
        )

    num_train_workers = min(cfg.num_train_workers, cpu_count())
    logger.info(
        "Validating batch_size: %s, num_train_workers: %s, world_size: %s",
        batch_size,
        num_train_workers,
        world_size,
    )
    validator = BatchSizeValidator(
        model_factory=model_factory,
        device=device,
        train_dataset=train_dataset,
        train_dataloader_kwargs={
            "collate_fn": dataset.collate_fn,
            "num_workers": num_train_workers,
            "persistent_workers": num_train_workers > 0,
            "pin_memory": True,
        },
    )
    result = validator.probe_batch_size(batch_size)
    if not _fits_within_budget(result):
        return False
    if world_size > 1:
        resolved, _, _ = _resolve_batch_size_under_ddp(
            model_factory=model_factory,
            train_dataset=train_dataset,
            train_dataloader_kwargs={"collate_fn": dataset.collate_fn},
            candidate=batch_size,
            min_batch_size=batch_size,
            world_size=world_size,
            search=False,
        )
        return resolved == batch_size
    return True


def _split_train_val_dataset(
    cfg: DictConfig,
    dataset: PytorchSynchronizedDataset,
) -> tuple[Dataset, Dataset]:
    """Split dataset into deterministic train and validation subsets.

    Args:
        cfg: Training config providing ``validation_split``, ``seed``, and
            ``inference_preprocessing``.
        dataset: Full synchronized dataset with train preprocessing.

    Returns:
        ``(train_dataset, val_dataset)`` subsets from
        ``split_train_val_datasets``.
    """
    (
        inference_input_preprocessing_config,
        inference_output_preprocessing_config,
    ) = resolve_input_output_preprocessing(
        cfg.get("inference_preprocessing"),
        role_name="inference_preprocessing",
    )
    train_dataset, val_dataset, _ = split_train_val_datasets(
        dataset,
        validation_split=cfg.validation_split,
        seed=cfg.seed,
        inference_input_preprocessing_config=inference_input_preprocessing_config,
        inference_output_preprocessing_config=inference_output_preprocessing_config,
    )
    return train_dataset, val_dataset
