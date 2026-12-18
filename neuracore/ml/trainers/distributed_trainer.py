"""Distributed Trainer."""

import logging
import os
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import cast

import torch
import torch.distributed as dist
import torch.nn as nn
from neuracore_types import TrainingJobStatus, TrainingProgress
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm

from neuracore.core.const import DEFAULT_CACHE_DIR
from neuracore.ml import BatchedTrainingOutputs, NeuracoreModel
from neuracore.ml.core.ml_types import BatchedTrainingSamples
from neuracore.ml.datasets.pytorch_neuracore_dataset import PytorchNeuracoreDataset
from neuracore.ml.logging.system_metrics import (
    SYSTEM_METRIC_PREFIX,
    SystemMetricsCollector,
)
from neuracore.ml.logging.training_logger import TrainingLogger
from neuracore.ml.preprocessing.base import PreprocessingConfiguration
from neuracore.ml.trainers.metric_accumulator import MetricAccumulator
from neuracore.ml.utils.device_utils import get_default_device
from neuracore.ml.utils.memory_monitor import MemoryMonitor, OutOfMemoryError
from neuracore.ml.utils.preprocessing import apply_device_preprocessing
from neuracore.ml.utils.step_timer import StepTimer
from neuracore.ml.utils.training_storage_handler import TrainingStorageHandler
from neuracore.ml.utils.validation_rollouts import (
    rollout_root_dir,
    save_validation_rollouts,
    write_rollout_manifest,
)

logger = logging.getLogger(__name__)

# Only update the training metadata every N steps to avoid excessive API calls
UPDATE_TRAINING_METADATA_EVERY = 20

# Checking RAM and VRAM headroom reads /proc/meminfo and the CUDA allocator,
# which is far more often than a slow-moving quantity needs. Matches the
# interval the dataset uses for the same check.
CHECK_MEMORY_INTERVAL = 100

# Smooth epoch-duration estimates so remaining-time ETA does not thrash when a
# single epoch is unusually fast or slow. Higher = more weight on the latest
# sample.
SECONDS_PER_EPOCH_EMA_ALPHA = 0.3


class NestedModule(nn.Module):
    """A special case to allow NeuracoreModel to be used in DDP."""

    def __init__(self, neuracore_model: NeuracoreModel):
        """Initialize the nested module.

        Args:
            neuracore_model: The NeuracoreModel instance to wrap
        """
        super().__init__()
        self.neuracore_model = neuracore_model

    def forward(self, batch: BatchedTrainingSamples) -> BatchedTrainingOutputs:
        """Forward pass for the nested module.

        Metrics are detached. DDP finds the parameters a step used by searching
        back from every tensor this returns, so a metric that still carried a
        graph could mark a parameter as used when no gradient reaches it from
        the loss. Metrics are only logged, so they never need a gradient.

        Args:
            batch: A batch of training samples
        """
        outputs = self.neuracore_model.training_step(batch)
        return replace(
            outputs,
            metrics={
                name: value.detach() if isinstance(value, torch.Tensor) else value
                for name, value in outputs.metrics.items()
            },
        )


class DistributedTrainer:
    """Trainer for distributed multi-GPU training with TensorBoard logging."""

    def __init__(
        self,
        model: NeuracoreModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        training_logger: TrainingLogger,
        storage_handler: TrainingStorageHandler,
        output_dir: Path,
        num_epochs: int,
        validation_rollout_frequency: int,
        rollout_dataset: Subset | None = None,
        log_freq: int = 50,
        system_log_freq: int = 0,
        train_device_preprocessing: (
            tuple[PreprocessingConfiguration, PreprocessingConfiguration] | None
        ) = None,
        inference_device_preprocessing: (
            tuple[PreprocessingConfiguration, PreprocessingConfiguration] | None
        ) = None,
        save_freq: int = 1,
        save_checkpoints: bool = True,
        keep_last_n_checkpoints: int = 5,
        checkpoint_saving_frequency: int = 5,
        clip_grad_norm: float | None = None,
        rank: int = 0,
        world_size: int = 1,
        device: torch.device | None = None,
        find_unused_parameters: bool = False,
    ):
        """Initialize the distributed trainer.

        Args:
            model: The model to train
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            training_logger: Logger for training metrics (TensorBoard, etc.)
            storage_handler: Handler for model storage
            output_dir: Directory for output files
            num_epochs: Number of epochs to train
            validation_rollout_frequency: How often to save validation rollouts
                (in epochs). 0 disables them.
            rollout_dataset: Validation episodes to run during rollout
                validation. None disables rollouts.
            log_freq: Frequency to log metrics (in steps)
            system_log_freq: Frequency to log host and accelerator utilisation
                (in steps). 0 disables it. Sampled far less often than the
                model metrics because each sample costs syscalls and an NVML
                query, and utilisation moves slowly.
            train_device_preprocessing: ``(input, output)`` device-side
                preprocessing applied to training batches once they reach the
                device. The dataset applies the worker-side half; this is the
                rest.
            inference_device_preprocessing: The same, for validation batches,
                which use the inference pipeline rather than the training one.
            save_freq: Frequency to save checkpoints (in epochs)
            save_checkpoints: Whether to save checkpoints
            keep_last_n_checkpoints: Number of recent checkpoints to keep,
            checkpoint_saving_frequency: Retain a checkpoint when its
                epoch is divisible by this value.
            clip_grad_norm: Maximum norm for gradient clipping
            rank: Rank of this process
            world_size: Total number of processes/GPUs
            device: Optional device to use for training
            find_unused_parameters: Whether multi-GPU training searches the
                autograd graph on every step for parameters that got no
                gradient. Needed when the model has trainable parameters the
                loss does not reach, otherwise DDP fails; slower, so off by
                default. Ignored on a single GPU.

        """
        if keep_last_n_checkpoints <= 0:
            raise ValueError(
                "keep_last_n_checkpoints must be greater than 0, "
                f"got {keep_last_n_checkpoints}."
            )
        if checkpoint_saving_frequency <= 0:
            raise ValueError("checkpoint_saving_frequency must be greater than 0")

        self.device = device or get_default_device(gpu_index=rank)

        logger.info(f"Process {rank} using device: {self.device}")

        torch.set_float32_matmul_precision("high")

        # Set up the model for distributed training
        self.model = model.to(self.device)

        if torch.cuda.is_available() and world_size > 1:
            self.model = NestedModule(self.model).to(self.device)
            if find_unused_parameters:
                logger.info(
                    "Searching for unused parameters on every step "
                    "(find_unused_parameters=True). Training is slower."
                )
            self.model = DDP(
                self.model,
                device_ids=[rank],
                find_unused_parameters=find_unused_parameters,
            )

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.training_logger = training_logger
        self.storage_handler = storage_handler
        self.output_dir = output_dir
        self.num_epochs = num_epochs
        self.log_freq = log_freq
        self.system_log_freq = system_log_freq
        self._pbar_enabled = rank == 0 and not storage_handler.log_to_cloud
        self._histograms_enabled = rank == 0 and training_logger.supports_histograms
        # Only rank 0 logs, matching _log_scalars, so only rank 0 samples.
        self._system_metrics = (
            SystemMetricsCollector(self.device, disk_path=DEFAULT_CACHE_DIR)
            if system_log_freq > 0 and rank == 0
            else None
        )
        empty = (PreprocessingConfiguration(), PreprocessingConfiguration())
        self.train_device_preprocessing = train_device_preprocessing or empty
        self.inference_device_preprocessing = inference_device_preprocessing or empty
        self.save_freq = save_freq
        self.save_checkpoints = save_checkpoints
        self.keep_last_n_checkpoints = keep_last_n_checkpoints
        self.checkpoint_saving_frequency = checkpoint_saving_frequency
        self.clip_grad_norm = clip_grad_norm
        self.rank = rank
        self.world_size = world_size
        if validation_rollout_frequency < 0:
            raise ValueError(
                "Validation rollout frequency must be 0 or more, "
                f"got {validation_rollout_frequency}."
            )
        self.validation_rollout_frequency = validation_rollout_frequency
        self.rollout_dataset = rollout_dataset
        self._input_points_saved = False
        self._run_rollout_validation = self._can_run_rollout_validation()
        self.global_train_step = 0
        self.global_val_step = 0
        self._seconds_per_epoch_ema: float | None = None
        self._seconds_per_checkpoint_ema: float | None = None

        num_training_steps = self.num_epochs * len(self.train_loader)
        self.optimizers = model.configure_optimizers()
        self.schedulers = model.configure_schedulers(
            self.optimizers,
            num_training_steps,
        )
        # Create checkpoint directory
        if rank == 0:
            self.checkpoint_dir = output_dir / "checkpoints"
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """Run one epoch of training.

        Args:
            epoch: Current epoch number

        Returns:
            A dictionary of averaged metrics for the epoch
        """
        self.model.train()
        accumulator = MetricAccumulator()

        memory_monitor = MemoryMonitor(
            max_ram_utilization=0.8,
            max_gpu_utilization=0.95,
            gpu_id=self.device.index if self.device.type == "cuda" else None,
        )

        # Progress bar only on rank 0
        pbar = tqdm(
            self.train_loader,
            desc=f"Training Epoch {epoch}",
            disable=not self._pbar_enabled,
        )

        for optimizer in self.optimizers:
            optimizer.zero_grad()

        data_wait_s = compute_s = 0.0
        batch_requested_at = time.monotonic()
        for batch_idx, batch in enumerate(pbar):
            batch_received_at = time.monotonic()
            data_wait_s += batch_received_at - batch_requested_at
            if batch_idx == 0:
                # Includes starting the DataLoader workers.
                logger.info(
                    "[timing] rank%s/epoch%s/train_loop: first_batch_wait=%.2fs",
                    self.rank,
                    epoch,
                    batch_received_at - batch_requested_at,
                )
            # A pause here counts as neither data wait nor compute time.
            self.training_logger.wait_until_training_may_continue()
            compute_started_at = time.monotonic()
            if batch_idx % CHECK_MEMORY_INTERVAL == 0:
                memory_monitor.check_memory()

            # Move tensors to device and format batch
            batch = batch.to(self.device)
            apply_device_preprocessing(batch, *self.train_device_preprocessing)

            # Forward pass
            if self.world_size > 1:
                batch_output = self.model(batch)
            else:
                batch_output = cast(NeuracoreModel, self.model).training_step(batch)
            loss = (
                torch.stack(list(batch_output.losses.values()), dim=0).sum(dim=0).mean()
            )

            # Backward pass
            loss.backward()

            # Clip gradients if configured
            if self.clip_grad_norm:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)

            for optimizer in self.optimizers:
                optimizer.step()

            if self.schedulers:
                for scheduler in self.schedulers:
                    scheduler.step()

            is_log_step = self.log_freq > 0 and (
                self.global_train_step % self.log_freq == 0
            )
            if is_log_step:
                self._log_scalars(
                    batch_output.losses,
                    self.global_train_step,
                    prefix="train/step/loss",
                )
                self._log_scalars(
                    batch_output.metrics,
                    self.global_train_step,
                    prefix="train/step/metrics",
                )
                self._log_gradients(self.global_train_step)
                self._log_weights(self.global_train_step)

            if (
                self._system_metrics is not None
                and self.global_train_step % self.system_log_freq == 0
            ):
                self._log_scalars(
                    self._system_metrics.collect(),
                    self.global_train_step,
                    prefix=SYSTEM_METRIC_PREFIX,
                )
            if self._pbar_enabled and is_log_step:
                pbar.set_postfix(
                    {"loss": f"{loss.item():.4f}", "step": self.global_train_step}
                )
            accumulator.update(batch_output)
            self.global_train_step += 1
            if (
                self.rank == 0
                and self.global_train_step % UPDATE_TRAINING_METADATA_EVERY == 0
            ):
                self.storage_handler.update_training_progress(
                    TrainingProgress(epoch=epoch, step=self.global_train_step)
                )

            # Free-up GPU during validation or before next forward pass
            for optimizer in self.optimizers:
                optimizer.zero_grad()

            del batch, batch_output, loss
            batch_requested_at = time.monotonic()
            compute_s += batch_requested_at - compute_started_at

        # No CUDA sync, so async GPU work can land in the next batch's data wait.
        logger.info(
            "[timing] rank%s/epoch%s/train_loop: data_wait=%.2fs compute=%.2fs "
            "batches=%s",
            self.rank,
            epoch,
            data_wait_s,
            compute_s,
            len(self.train_loader),
        )

        avg_epoch_losses, avg_epoch_metrics = accumulator.averages()
        self._log_scalars(avg_epoch_losses, epoch, prefix="train/epoch/loss")
        self._log_scalars(avg_epoch_metrics, epoch, prefix="train/epoch/metrics")
        return avg_epoch_losses

    def validate(self, epoch: int) -> dict[str, float]:
        """Run validation.

        Args:
            epoch: Current epoch number

        Returns:
            A dictionary of averaged validation metrics
        """
        self.model.train()  # Keep in train mode to get losses
        accumulator = MetricAccumulator()

        pbar = tqdm(
            self.val_loader,
            desc=f"Validation Epoch {epoch}",
            disable=not self._pbar_enabled,
        )

        for batch_idx, batch in enumerate(pbar):
            self.training_logger.wait_until_training_may_continue()
            batch = batch.to(self.device)
            apply_device_preprocessing(batch, *self.inference_device_preprocessing)

            # Forward pass
            if self.world_size > 1:
                batch_output = self.model(batch)
            else:
                batch_output = cast(NeuracoreModel, self.model).training_step(batch)

            if self.log_freq > 0 and self.global_val_step % self.log_freq == 0:
                self._log_scalars(
                    batch_output.losses, self.global_val_step, prefix="val/step/loss"
                )
                self._log_scalars(
                    batch_output.metrics,
                    self.global_val_step,
                    prefix="val/step/metrics",
                )
            accumulator.update(batch_output)
            self.global_val_step += 1

        avg_losses, avg_metrics = accumulator.averages()
        self._log_scalars(avg_losses, epoch, prefix="val/epoch/loss")
        self._log_scalars(avg_metrics, epoch, prefix="val/epoch/metrics")
        return avg_losses

    def _can_run_rollout_validation(self) -> bool:
        """Return whether rank, rollout frequency and num_epochs allow rollouts."""
        if (
            self.rank != 0
            or self.rollout_dataset is None
            or self.validation_rollout_frequency == 0
        ):
            return False
        if self.validation_rollout_frequency > self.num_epochs:
            logger.warning(
                "Validation rollout frequency is %s but only %s epoch(s) will "
                "run, so no rollouts will be saved.",
                self.validation_rollout_frequency,
                self.num_epochs,
            )
            return False
        return True

    def _save_rollout_validation_manifest(self) -> None:
        """Queue writing and uploading the manifest of the selected rollout points."""
        rollout_dataset = cast(Subset, self.rollout_dataset)
        validation_dataset = cast(PytorchNeuracoreDataset, rollout_dataset.dataset)
        points = [
            validation_dataset.get_sample_identity(i) for i in rollout_dataset.indices
        ]
        root_dir = rollout_root_dir(self.output_dir)
        self.storage_handler.submit_rollout_save(
            partial(write_rollout_manifest, root_dir, points)
        )
        self.storage_handler.submit_rollout_save(
            partial(self.storage_handler.upload_rollout_manifest, root_dir)
        )

    def _save_validation_rollouts(self, epoch: int) -> None:
        """Save rollouts for the selected validation points if epoch is due."""
        try:
            save_validation_rollouts(
                model=cast(NeuracoreModel, self.get_model_without_ddp()),
                rollout_dataset=cast(Subset, self.rollout_dataset),
                batch_size=self.val_loader.batch_size,
                device=self.device,
                inference_device_preprocessing=self.inference_device_preprocessing,
                output_dir=self.output_dir,
                epoch=epoch,
                storage_handler=self.storage_handler,
                save_input_points=not self._input_points_saved,
            )
            self._input_points_saved = True
        except Exception:
            logger.error(
                "Failed to save validation rollouts for epoch %s. "
                "Training will continue.",
                epoch,
                exc_info=True,
            )

    def train(self, start_epoch: int = 0) -> None:
        """Run the training loop.

        Args:
            start_epoch: Epoch to start from (for resuming training)
        """
        if self.rank == 0:
            self.storage_handler.update_training_progress(
                TrainingProgress(
                    epoch=start_epoch,
                    step=self.global_train_step,
                    status=TrainingJobStatus.TRAINING,
                )
            )

        self._seconds_per_epoch_ema = None
        self._seconds_per_checkpoint_ema = None
        # A resumed run saves the input points again. Same seed, same points.
        self._input_points_saved = False

        run_timer = StepTimer(f"rank{self.rank}/train")
        stop_error: BaseException | None = None
        try:
            start_epoch = max(start_epoch, 1)
            if self._run_rollout_validation:
                try:
                    self._save_rollout_validation_manifest()
                except Exception:
                    logger.error(
                        "Failed to set up validation rollouts. Rollouts are "
                        "disabled and training will continue.",
                        exc_info=True,
                    )
                    self._run_rollout_validation = False
            run_timer.lap("rollout_setup")

            for epoch in range(start_epoch, self.num_epochs + 1):
                epoch_timer = StepTimer(f"rank{self.rank}/epoch{epoch}")
                # Set epoch for distributed sampler to
                # ensure different shuffling each epoch
                if isinstance(self.train_loader.sampler, DistributedSampler):
                    self.train_loader.sampler.set_epoch(epoch)

                if self.rank == 0 and epoch == start_epoch:
                    logger.info(
                        "Epoch %s/%s started. Uncached samples will be prepared "
                        "and cached as training runs.",
                        epoch,
                        self.num_epochs,
                    )

                epoch_t0 = time.perf_counter()
                train_loss_metrics = self.train_epoch(epoch)
                train_elapsed = time.perf_counter() - epoch_t0
                epoch_timer.lap("train")

                # Save checkpoint and artifacts periodically (only from rank 0)
                checkpoint_saved = False
                if self.rank == 0 and epoch % self.save_freq == 0:
                    save_t0 = time.perf_counter()
                    self.save_checkpoint(epoch, train_loss_metrics)
                    checkpoint_saved = True

                    # Save model artifacts
                    self.storage_handler.save_model_artifacts(
                        model=self.get_model_without_ddp(),
                        output_dir=self.output_dir,
                    )
                    self._seconds_per_checkpoint_ema = self._update_ema(
                        self._seconds_per_checkpoint_ema,
                        time.perf_counter() - save_t0,
                        SECONDS_PER_EPOCH_EMA_ALPHA,
                    )
                    epoch_timer.lap("checkpoint_and_artifacts")

                validate_t0 = time.perf_counter()
                with torch.no_grad():
                    self.validate(epoch)
                    epoch_timer.lap("validate")
                    if (
                        self._run_rollout_validation
                        and epoch % self.validation_rollout_frequency == 0
                    ):
                        self._save_validation_rollouts(epoch)
                        epoch_timer.lap("rollouts")

                train_val_seconds = train_elapsed + (time.perf_counter() - validate_t0)

                # Save metadata. Skip duration on the first epoch of this
                # process — it includes cache warmup. Report an EMA of
                # train+validate plus amortized checkpoint overhead so ETA
                # stays stable across save and non-save epochs.
                if self.rank == 0:
                    seconds_per_epoch = None
                    if epoch > start_epoch:
                        seconds_per_epoch = self._record_seconds_per_epoch(
                            train_val_seconds
                        )
                    self.storage_handler.update_training_progress(
                        TrainingProgress(
                            epoch=epoch,
                            completed_epochs=epoch if checkpoint_saved else None,
                            step=self.global_train_step,
                            seconds_per_epoch=seconds_per_epoch,
                        )
                    )
                    # Flush logger to ensure data is written
                    if hasattr(self.training_logger, "flush"):
                        self.training_logger.flush()
                epoch_timer.lap("progress_update")
                epoch_timer.total()

        except OutOfMemoryError as error:
            stop_error = error
            logger.error(
                "Batch size %s is too large. "
                "Try reducing batch size or using a more powerful machine.",
                self.train_loader.batch_size,
            )
            raise
        except Exception as error:
            stop_error = error
            logger.error("Error during training.", exc_info=True)
            raise
        except BaseException as error:
            stop_error = error
            raise
        finally:
            run_timer.lap("epochs")
            if self.rank == 0:
                # Checkpoint/artifact uploads run in the background (see
                # TrainingStorageHandler); block here until they've all
                # landed so the process can't exit — and the training
                # VM/container be torn down — while the final checkpoint is
                # still mid-upload.
                self.storage_handler.wait_for_rollout_saves()
                run_timer.lap("wait_rollout_saves")
                self.storage_handler.wait_for_pending_uploads()
                run_timer.lap("wait_pending_uploads")
                # Progress updates are also sent off-thread, so flush the last
                # one rather than letting it die with the worker.
                self.storage_handler.wait_for_pending_progress_updates()
                run_timer.lap("wait_progress_updates")
                self.training_logger.end_training(stop_error)

    @staticmethod
    def _update_ema(current: float | None, value: float, alpha: float) -> float:
        """Return an exponential moving average of ``value``.

        Args:
            current: Previous EMA, or None when this is the first sample.
            value: Latest observation.
            alpha: Weight given to ``value`` in ``[0, 1]``.

        Returns:
            Updated EMA.
        """
        if current is None:
            return value
        return alpha * value + (1.0 - alpha) * current

    def _record_seconds_per_epoch(self, train_val_seconds: float) -> float:
        """Update and return the smoothed per-epoch duration used for ETA.

        Adds amortized checkpoint/artifact save time so save-freq epochs do not
        spike the estimate and non-save epochs still budget for upcoming saves.

        Args:
            train_val_seconds: Wall-clock train + validate seconds for this epoch.

        Returns:
            EMA of effective seconds per epoch.
        """
        amortized_checkpoint = 0.0
        if self._seconds_per_checkpoint_ema is not None:
            amortized_checkpoint = self._seconds_per_checkpoint_ema / self.save_freq

        self._seconds_per_epoch_ema = self._update_ema(
            self._seconds_per_epoch_ema,
            train_val_seconds + amortized_checkpoint,
            SECONDS_PER_EPOCH_EMA_ALPHA,
        )
        return self._seconds_per_epoch_ema

    def get_model_without_ddp(self) -> nn.Module:
        """Get the model without DDP wrapper.

        Returns:
            The underlying model if wrapped in DDP, or the model itself otherwise.
        """
        if isinstance(self.model, DDP):
            return self.model.module.neuracore_model
        return self.model

    def save_checkpoint(self, epoch: int, metrics: dict) -> None:
        """Save checkpoint with metadata.

        Args:
            epoch: Current epoch number
            metrics: Metrics to save in the checkpoint
        """
        if not self.save_checkpoints or self.rank != 0:
            return
        logger.info(f"Saving checkpoint for epoch {epoch}…")

        # Get the model state dict (different for DDP vs non-DDP models)
        model_state = self.get_model_without_ddp().state_dict()

        checkpoint = {
            "epoch": epoch,
            "model_state": model_state,
            "optimizer_states": [opt.state_dict() for opt in self.optimizers],
            "scheduler_states": (
                [sch.state_dict() for sch in self.schedulers] if self.schedulers else []
            ),
            "metrics": metrics,
            "global_train_step": self.global_train_step,
            "global_val_step": self.global_val_step,
        }

        checkpoint_path = self.checkpoint_dir / f"checkpoint_{epoch}.pt"
        self.storage_handler.save_checkpoint(checkpoint, checkpoint_path)
        checkpoint_epoch_to_remove = epoch - self.keep_last_n_checkpoints
        if (
            checkpoint_epoch_to_remove > 0
            and checkpoint_epoch_to_remove % self.checkpoint_saving_frequency != 0
        ):
            checkpoint_to_remove = (
                self.checkpoint_dir / f"checkpoint_{checkpoint_epoch_to_remove}.pt"
            )
            self.storage_handler.delete_checkpoint(checkpoint_to_remove)

        logger.info("Checkpoint saved.")

    def _any_rank_failed(self, local_failed: bool) -> bool:
        """Return whether any rank reported a failure.

        Every rank must enter this collective, so a failure on one rank
        cannot leave the others running.

        Args:
            local_failed: Whether this rank failed.

        Returns:
            True if any rank failed.
        """
        flag = torch.tensor([int(local_failed)], dtype=torch.int32, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def load_checkpoint(self, path: str) -> dict:
        """Load checkpoint and restore training state.

        Rank 0 downloads the shared local file first. Every rank then waits
        so no rank ``torch.load``s a file another rank is still writing.

        Args:
            path: Path to the checkpoint file

        Returns:
            A dictionary containing the checkpoint data
        """
        download_error: Exception | None = None
        if self.rank == 0:
            try:
                self.storage_handler.download_checkpoint(path)
            except Exception as exc:
                download_error = exc
        if self.world_size > 1:
            some_rank_failed_to_download = self._any_rank_failed(
                download_error is not None
            )
            if some_rank_failed_to_download and download_error is None:
                raise RuntimeError(
                    "Another rank failed to download the resume checkpoint "
                    f"{path!r}."
                )
        if download_error is not None:
            raise download_error

        checkpoint = self.storage_handler.load_checkpoint(path)

        # Handle model loading (different for DDP vs non-DDP models)
        self.get_model_without_ddp().load_state_dict(checkpoint["model_state"])
        for optimizer, opt_state in zip(
            self.optimizers, checkpoint["optimizer_states"]
        ):
            optimizer.load_state_dict(opt_state)
        if self.schedulers and checkpoint.get("scheduler_states"):
            for scheduler, sch_state in zip(
                self.schedulers, checkpoint["scheduler_states"]
            ):
                scheduler.load_state_dict(sch_state)
        # Restore step counters
        self.global_train_step = checkpoint.get("global_train_step", 0)
        self.global_val_step = checkpoint.get("global_val_step", 0)

        return checkpoint

    def _log_gradients(self, step: int) -> None:
        """Log gradient histograms for model parameters.

        Args:
            step: Training step.
        """
        if not self._histograms_enabled:
            return
        model = self.get_model_without_ddp()
        self.training_logger.log_histogram(
            "gradients",
            {
                name: param.grad
                for name, param in model.named_parameters()
                if param.grad is not None
            },
            step,
        )

    def _log_weights(self, step: int) -> None:
        """Log weight histograms for model parameters.

        Args:
            step: Training step.
        """
        if not self._histograms_enabled:
            return
        model = self.get_model_without_ddp()
        self.training_logger.log_histogram(
            "weights", dict(model.named_parameters()), step
        )

    def _log_scalars(
        self, scalars: dict[str, float], step: int, prefix: str = "train/"
    ) -> None:
        """Log batch outputs to TensorBoard.

        Args:
            scalars: Dictionary of scalar values to log
            step: Training step
            prefix: Prefix for the log names (e.g., "train/step" or "val/batch")
        """
        if self.rank != 0:
            return
        for scalar_name, scalar_value in scalars.items():
            scalar_value = (
                scalar_value.item()
                if isinstance(scalar_value, torch.Tensor)
                else scalar_value
            )
            self.training_logger.log_scalar(
                f"{prefix}/{scalar_name}", scalar_value, step
            )


def setup_distributed(rank: int, world_size: int) -> None:
    """Initialize the distributed process group.

    Args:
        rank: Rank of this process
        world_size: Total number of processes
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    # Set device for this process
    torch.cuda.set_device(rank)

    # Initialize process group
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    logger.info(f"Initialized process group for rank {rank}/{world_size}")


def cleanup_distributed() -> None:
    """Clean up the distributed process group."""
    dist.destroy_process_group()
    logger.info("Destroyed process group")
