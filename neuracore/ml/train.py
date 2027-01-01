"""Hydra-based training script for Neuracore models."""

import copy
import gc
import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import hydra
import psutil
import torch
import torch.multiprocessing as mp
from neuracore_types import (
    CrossEmbodimentDescription,
    CrossEmbodimentUnion,
    DataType,
    LocalTrainingJobRequest,
    ModelInitDescription,
    SynchronizationDetails,
    TrainingJobStatus,
    TrainingPhaseProgress,
    TrainingProgress,
)
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, DistributedSampler

import neuracore as nc
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import DEFAULT_RECORDING_CACHE_DIR
from neuracore.core.data.dataset import Dataset
from neuracore.core.utils.embodiment_description_utils import (
    extract_data_types,
    merge_cross_embodiment_description,
)
from neuracore.ml import NeuracoreModel
from neuracore.ml.datasets.done_tail import (
    DoneTailDataset,
    add_done_to_cross_embodiment_description,
    should_synthesize_done,
)
from neuracore.ml.datasets.pytorch_synchronized_dataset import (
    PytorchSynchronizedDataset,
)
from neuracore.ml.logging.cloud_log_streamer import CloudLogStreamer
from neuracore.ml.logging.cloud_training_logger import CloudTrainingLogger
from neuracore.ml.logging.json_line_formatter import JsonLineLogFormatter
from neuracore.ml.logging.local_training_run_client import LocalTrainingRunClient
from neuracore.ml.logging.local_training_run_logger import (
    LocalTrainingRunLogger,
    LocalTrainingRunReporter,
)
from neuracore.ml.logging.stream_handlers import build_stream_handlers
from neuracore.ml.logging.training_logger import TrainingLogger
from neuracore.ml.preprocessing.base import PreprocessingConfiguration
from neuracore.ml.trainers.batch_autotuner import (
    find_optimal_batch_size,
    is_valid_batch_size,
)
from neuracore.ml.trainers.distributed_trainer import (
    DistributedTrainer,
    cleanup_distributed,
    setup_distributed,
)
from neuracore.ml.utils.algorithm_loader import (
    AlgorithmLoader,
    install_packaged_algorithm_requirements,
)
from neuracore.ml.utils.algorithm_storage_handler import AlgorithmStorageHandler
from neuracore.ml.utils.dataset_utils import split_train_val_datasets
from neuracore.ml.utils.device_utils import cpu_count, get_default_device
from neuracore.ml.utils.preprocessing import resolve_input_output_preprocessing
from neuracore.ml.utils.run_time_estimator import estimate_remaining_seconds
from neuracore.ml.utils.step_timer import StepTimer
from neuracore.ml.utils.training_config import (
    hydra_algorithm_name,
    resolve_to_complete_config,
    resolve_user_input_config,
    validate_complete_config,
)
from neuracore.ml.utils.training_storage_handler import TrainingStorageHandler

# Environment setup
os.environ["PJRT_DEVICE"] = "GPU"

# Configure logging
logger = logging.getLogger(__name__)

MAX_AUTOTUNE_SAMPLE_CANDIDATES = 1000
DEFAULT_OPEN_FILE_LIMIT = 10240


def _raise_open_file_limit() -> None:
    """Raise the soft open file limit to the hard limit.

    Use DEFAULT_OPEN_FILE_LIMIT as the target when the hard limit is unlimited.
    """
    if resource is None:
        return

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = DEFAULT_OPEN_FILE_LIMIT if hard == resource.RLIM_INFINITY else hard
    if soft >= target:
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError):
        logger.warning(
            "Could not raise the open file limit from %d to %d", soft, target
        )


def _resolve_recording_cache_dir(cfg: DictConfig) -> Path:
    """Resolve recording cache directory for synchronized dataset downloads."""
    configured_dir = cfg.get("recording_cache_dir")
    if configured_dir is None:
        return DEFAULT_RECORDING_CACHE_DIR
    return Path(str(configured_dir)).expanduser()


def _serialize_cross_embodiment_description(
    cross_embodiment_description: CrossEmbodimentDescription,
) -> dict[str, dict[str, dict[int, str]]]:
    """Convert a cross-embodiment description to data type name keys."""
    serializable: dict[str, dict[str, dict[int, str]]] = {}
    for robot_id, data_types in cross_embodiment_description.items():
        serializable[robot_id] = {}
        for data_type, indexed_names in data_types.items():
            key = data_type.name if hasattr(data_type, "name") else str(data_type)
            serializable[robot_id][key] = {
                index: indexed_names[index] for index in sorted(indexed_names)
            }
    return serializable


def _serialize_cross_embodiment_union(
    cross_embodiment_union: CrossEmbodimentUnion,
) -> dict[str, dict[str, list[str]]]:
    """Convert a cross-embodiment union to JSON-serializable form."""
    serializable: dict[str, dict[str, list[str]]] = {}
    for robot_id, data_types in cross_embodiment_union.items():
        serializable[robot_id] = {}
        for data_type, names in data_types.items():
            key = data_type.name if hasattr(data_type, "name") else str(data_type)
            serializable[robot_id][key] = list(names)
    return serializable


def _log_sample_cache_sizes(dataset: PytorchSynchronizedDataset) -> None:
    """Log the number and sizes of the files in the sample cache."""
    try:
        sample_cache = dataset._sample_cache
        if sample_cache is None:
            return
        sizes = [p.stat().st_size for p in sample_cache.directory.rglob("*.pt")]
    except Exception:
        logger.debug("Could not read sample cache sizes", exc_info=True)
        return
    if sizes:
        logger.info(
            f"[sample-size] train sample cache: {len(sizes)} files, "
            f"min {min(sizes)} bytes, max {max(sizes)} bytes, "
            f"total {sum(sizes)} bytes"
        )


def _count_cameras(union: CrossEmbodimentUnion, data_type: DataType) -> int:
    """Number of distinct cameras of one type that the run uses."""
    return len({name for robot in union.values() for name in robot.get(data_type, [])})


def _log_estimated_finish(
    cfg: DictConfig, dataset: Dataset, union: CrossEmbodimentUnion
) -> None:
    """Log when a cloud run is expected to finish, if its algorithm has a fit."""
    if dataset.total_duration_seconds is None or "algorithm" not in cfg:
        return
    remaining = estimate_remaining_seconds(
        algorithm=cfg.algorithm._target_.rsplit(".", 1)[-1],
        num_gpus=max(torch.cuda.device_count(), 1),
        epochs=cfg.epochs,
        frequency_hz=cfg.frequency,
        num_recordings=len(dataset),
        dataset_duration_s=dataset.total_duration_seconds,
        rgb_cameras=_count_cameras(union, DataType.RGB_IMAGES),
        depth_cameras=_count_cameras(union, DataType.DEPTH_IMAGES),
        observation_horizon=cfg.input_observation_horizon,
        batch_size=None if isinstance(cfg.batch_size, str) else int(cfg.batch_size),
    )
    if remaining is None:
        return
    finish = datetime.fromtimestamp(time.time() + remaining, tz=timezone.utc)
    logger.info(
        "[timing] main/estimated_finish: %s (%.0fs from now)",
        finish.strftime("%Y-%m-%dT%H:%M:%SZ"),
        remaining,
    )


def _save_local_training_metadata(
    cfg: DictConfig,
    algorithm_name: str,
    input_cross_embodiment_description: CrossEmbodimentDescription,
    output_cross_embodiment_description: CrossEmbodimentDescription,
    cross_embodiment_union: CrossEmbodimentUnion,
) -> None:
    """Persist basic training run metadata locally for local runs."""
    training_id = getattr(cfg, "training_id", None)
    if training_id is not None:
        # Cloud run metadata is stored remotely; skip local save.
        return

    output_dir = Path(getattr(cfg, "local_output_dir", "."))
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = output_dir.name

    metadata = {
        "id": run_id,
        "name": run_id,
        "status": "RUNNING",
        "algorithm": algorithm_name,
        "algorithm_id": getattr(cfg, "algorithm_id", None),
        "dataset_id": getattr(cfg, "dataset_id", None),
        "dataset_name": getattr(cfg, "dataset_name", None),
        "launch_time": time.time(),
        "local_output_dir": str(output_dir),
        "org_id": getattr(cfg, "org_id", None),
        "input_cross_embodiment_description": _serialize_cross_embodiment_description(
            input_cross_embodiment_description
        ),
        "output_cross_embodiment_description": _serialize_cross_embodiment_description(
            output_cross_embodiment_description
        ),
        "frequency": cfg.frequency,
        "input_observation_horizon": cfg.input_observation_horizon,
        "input_observation_stride": cfg.input_observation_stride,
        "output_prediction_horizon": cfg.output_prediction_horizon,
        # Align with cloud run schema for inspect output
        "epoch": -1,
        "step": -1,
        "gpu_type": None,
        "num_gpus": None,
        "synchronization_details": {
            "frequency": cfg.frequency,
            "allow_duplicates": getattr(cfg, "allow_duplicates", True),
            "max_delay_s": (
                sys.float_info.max
                if getattr(cfg, "max_delay_s", None) is None
                else getattr(cfg, "max_delay_s")
            ),
            "trim_start_end": getattr(cfg, "trim_start_end", True),
            "trim_no_movement_at_start_threshold": getattr(
                cfg, "trim_no_movement_at_start_threshold", None
            ),
            "cross_embodiment_union": _serialize_cross_embodiment_union(
                cross_embodiment_union
            ),
        },
    }

    metadata_path = output_dir / "training_run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))


def setup_logging(output_dir: str, rank: int = 0) -> None:
    """Setup logging configuration."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if rank == 0:
        file_handler = logging.FileHandler(output_path / "train.log")
    else:
        file_handler = logging.FileHandler(output_path / f"train-rank{rank}.log")
    file_handler.setFormatter(JsonLineLogFormatter())

    handlers: list[logging.Handler] = [file_handler, *build_stream_handlers()]
    logging.basicConfig(
        level=logging.INFO,
        handlers=handlers,
        force=True,
    )
    logging.getLogger("neuracore").setLevel(logging.DEBUG)


def get_model_and_algorithm_config(
    cfg: DictConfig,
    model_init_description: ModelInitDescription,
) -> tuple[NeuracoreModel, dict[str, Any]]:
    """Get model and algorithm configuration."""
    algorithm_config = _algorithm_config(cfg)
    if "algorithm" in cfg:
        model = hydra.utils.instantiate(
            cfg.algorithm,
            model_init_description=model_init_description,
            **algorithm_config,
        )
    elif cfg.algorithm_id is not None:
        extract_dir = Path(cfg.local_output_dir) / "algorithm"
        model_class = AlgorithmLoader(extract_dir).load_model()
        model = model_class(
            model_init_description=model_init_description,
            **algorithm_config,
        )
    else:
        raise ValueError(
            "Either 'algorithm' or 'algorithm_id' "
            "must be provided in the configuration"
        )

    if algorithm_config:
        logger.info("Using custom algorithm parameters")
        logger.info(f"Algorithm parameters: {algorithm_config}")

    return model, algorithm_config


def _algorithm_config(cfg: DictConfig) -> dict[str, Any]:
    """Return the parameters the model is made with."""
    algorithm_params: dict[str, Any] = (
        OmegaConf.to_container(cfg.algorithm_params, resolve=True)
        if cfg.get("algorithm_params") is not None
        else {}
    )
    if "algorithm" not in cfg:
        return algorithm_params
    algorithm_config = OmegaConf.to_container(cfg.algorithm, resolve=True)
    algorithm_config.pop("_target_", None)
    algorithm_config.update(algorithm_params)
    return algorithm_config


def _create_model_for_batch_validation(
    cfg: DictConfig, model_init_description: ModelInitDescription
) -> NeuracoreModel:
    """Create a model instance for batch size validation (called inside subprocess)."""
    model, _ = get_model_and_algorithm_config(cfg, model_init_description)
    return model


def assert_valid_batch_size(
    batch_size: int,
    cfg: DictConfig,
    dataset: PytorchSynchronizedDataset,
    input_cross_embodiment_description: CrossEmbodimentDescription,
    output_cross_embodiment_description: CrossEmbodimentDescription,
    device: torch.device | None = None,
) -> None:
    """Assert that a user-selected batch size fits in GPU memory.

    The check is skipped on CPU (or when CUDA is unavailable). The user-selected
    batch size is trusted in that case.

    Raises:
        ValueError: If ``batch_size`` does not fit in GPU memory.
    """
    if not torch.cuda.is_available() or (
        device is not None and "cuda" not in device.type
    ):
        logger.warning("Skipping batch size memory check: GPU not available.")
        return

    if device is None:
        device = get_default_device()

    logger.info(f"Validating batch size {batch_size} on {device}...")

    # Avoid altering the original dataset
    assert_dataset = copy.deepcopy(dataset)

    dataset_statistics_by_role = assert_dataset.dataset_statistics
    model_init_description = ModelInitDescription(
        input_dataset_statistics=dataset_statistics_by_role["input"],
        output_dataset_statistics=dataset_statistics_by_role["output"],
        input_data_types=extract_data_types(input_cross_embodiment_description),
        output_data_types=extract_data_types(output_cross_embodiment_description),
        input_observation_horizon=cfg.input_observation_horizon,
        input_observation_stride=cfg.input_observation_stride,
        output_prediction_horizon=cfg.output_prediction_horizon,
        frequency=cfg.frequency,
    )
    model_factory = partial(
        _create_model_for_batch_validation, cfg, model_init_description
    )

    try:
        valid = is_valid_batch_size(
            cfg=cfg,
            model_factory=model_factory,
            dataset=assert_dataset,
            batch_size=batch_size,
            device=device,
        )
    except Exception:
        logger.error("Batch size validation failed", exc_info=True)
        raise
    finally:
        del assert_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    if not valid:
        raise ValueError(
            f"Batch size {batch_size} is not valid: it does not fit in "
            "memory for the current algorithm, dataset, and GPU type. "
            "Try a smaller batch size, or use batch_size='auto' to automatically "
            "find the largest batch size that fits."
        )

    logger.info(f"Batch size {batch_size} is valid.")


def determine_optimal_batch_size(
    cfg: DictConfig,
    dataset: PytorchSynchronizedDataset,
    input_cross_embodiment_description: CrossEmbodimentDescription,
    output_cross_embodiment_description: CrossEmbodimentDescription,
    device: torch.device | None = None,
) -> int:
    """Run batch size autotuning on a single GPU and return the result."""
    if not torch.cuda.is_available() or (
        device is not None and "cuda" not in device.type
    ):
        raise ValueError("Autotuning is only supported on GPUs.")

    if device is None:
        device = get_default_device()

    logger.info(f"Starting batch size autotuning on {device}...")

    # Avoid altering the original dataset
    autotuning_dataset = copy.deepcopy(dataset)

    dataset_statistics_by_role = autotuning_dataset.dataset_statistics
    model_init_description = ModelInitDescription(
        input_dataset_statistics=dataset_statistics_by_role["input"],
        output_dataset_statistics=dataset_statistics_by_role["output"],
        input_data_types=extract_data_types(input_cross_embodiment_description),
        output_data_types=extract_data_types(output_cross_embodiment_description),
        input_observation_horizon=cfg.input_observation_horizon,
        input_observation_stride=cfg.input_observation_stride,
        output_prediction_horizon=cfg.output_prediction_horizon,
        frequency=cfg.frequency,
    )
    model_factory = partial(
        _create_model_for_batch_validation, cfg, model_init_description
    )

    try:
        optimal_batch_size = find_optimal_batch_size(
            cfg=cfg,
            model_factory=model_factory,
            dataset=autotuning_dataset,
            device=device,
        )
    except Exception:
        logger.error("Batch size autotuning failed", exc_info=True)
        raise
    finally:
        # Clean up
        del autotuning_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    logger.info(
        f"Autotuning complete. Optimal batch size per GPU: {optimal_batch_size}"
    )

    return optimal_batch_size


def _worker_context(num_workers: int) -> str | None:
    """Return the DataLoader worker start method, or None without workers.

    Forking a parent with live threads can leave a worker blocked forever on a
    lock it inherited held, which stalls the loader silently.
    """
    return "spawn" if num_workers > 0 else None


def _load_resume_checkpoint(
    trainer: DistributedTrainer,
    checkpoint_path: str,
    world_size: int,
) -> int:
    """Load a resume checkpoint and return the epoch to start from.

    Rank 0 downloads the shared local file inside ``load_checkpoint``. Every
    rank then waits so no rank ``torch.load``s a file another rank is still
    writing. A failed load aborts the run. With more than one rank, every
    rank enters the failure collective before any rank raises, so one
    failure cannot leave the others inside the training loop.

    Args:
        trainer: Trainer that loads the checkpoint.
        checkpoint_path: Filesystem path of the checkpoint to resume from.
        world_size: Number of processes in the training job.

    Returns:
        Epoch index to pass to training.

    Raises:
        RuntimeError: This rank or another rank failed to load the checkpoint,
            or the ranks could not agree on that status.
    """
    load_error: Exception | None = None
    start_epoch = 0
    try:
        checkpoint = trainer.load_checkpoint(checkpoint_path)
        start_epoch = checkpoint.get("epoch", 0) + 1
    except Exception as exc:
        load_error = exc

    if world_size > 1:
        try:
            any_rank_failed = trainer._any_rank_failed(load_error is not None)
        except Exception as collective_exc:
            if load_error is None:
                raise RuntimeError(
                    "Failed to synchronize resume-checkpoint status for "
                    f"{checkpoint_path!r}."
                ) from collective_exc
        else:
            if any_rank_failed and load_error is None:
                load_error = RuntimeError(
                    "Another rank failed to load the resume checkpoint "
                    f"{checkpoint_path!r}."
                )

    if load_error is not None:
        raise RuntimeError(
            f"Failed to load resume checkpoint {checkpoint_path!r}."
        ) from load_error
    return start_epoch


def run_training(
    rank: int,
    world_size: int,
    cfg: DictConfig,
    batch_size: int,
    input_cross_embodiment_description: CrossEmbodimentDescription,
    output_cross_embodiment_description: CrossEmbodimentDescription,
    inference_input_preprocessing_config: PreprocessingConfiguration,
    inference_output_preprocessing_config: PreprocessingConfiguration,
    train_input_preprocessing_config: PreprocessingConfiguration,
    train_output_preprocessing_config: PreprocessingConfiguration,
    dataset: PytorchSynchronizedDataset,
    device: torch.device | None = None,
    local_run_client: LocalTrainingRunClient | None = None,
    find_unused_parameters: bool = False,
) -> None:
    """Run the training process for a single GPU.

    Rank 0 reports the run through ``local_run_client`` when it is given, and
    ends the run when a step before training fails.
    """
    timer = StepTimer(f"rank{rank}/setup")
    # Setup logging (different file per process)
    setup_logging(cfg.local_output_dir, rank)
    logger = logging.getLogger(__name__)

    # Set random seed (different for each process to ensure different data sampling)
    torch.manual_seed(cfg.seed + rank)

    run_logger = (
        LocalTrainingRunLogger(
            Path(cfg.local_output_dir) / "tensorboard", local_run_client
        )
        if rank == 0 and local_run_client is not None
        else None
    )
    try:
        # Setup for distributed training
        if world_size > 1:
            nc.login()  # Ensure Neuracore is logged in on this process
            setup_distributed(rank, world_size)
        timer.lap("login_distributed_and_logging")

        logger.info(f"Using batch size: {batch_size}")

        # Merge data_types for synchronization
        merge_cross_embodiment_description(
            input_cross_embodiment_description, output_cross_embodiment_description
        )

        # Use random split with fixed seed for deterministic behavior.
        # Dataset already has train preprocessing; val is switched to inference.
        train_dataset, val_dataset, rollout_dataset = split_train_val_datasets(
            dataset,
            validation_split=cfg.validation_split,
            seed=cfg.seed,
            inference_input_preprocessing_config=inference_input_preprocessing_config,
            inference_output_preprocessing_config=inference_output_preprocessing_config,
            num_rollout_episodes=int(cfg.get("validation_rollout_episodes", 0)),
        )
        timer.lap("split_datasets")

        num_train_workers = min(cfg.num_train_workers, cpu_count())
        num_val_workers = min(cfg.num_val_workers, cpu_count())
        train_worker_context = _worker_context(num_train_workers)
        val_worker_context = _worker_context(num_val_workers)

        if world_size > 1:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=cfg.seed,
            )
            val_sampler = DistributedSampler(
                val_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                seed=cfg.seed,
            )

            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                sampler=train_sampler,
                num_workers=num_train_workers,
                pin_memory=True,
                persistent_workers=num_train_workers > 0,
                multiprocessing_context=train_worker_context,
                collate_fn=dataset.collate_fn,
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                sampler=val_sampler,
                num_workers=num_val_workers,
                pin_memory=True,
                persistent_workers=num_val_workers > 0,
                multiprocessing_context=val_worker_context,
                collate_fn=dataset.collate_fn,
            )
        else:
            # Regular data loaders for single GPU training
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_train_workers,
                pin_memory=True,
                persistent_workers=num_train_workers > 0,
                multiprocessing_context=train_worker_context,
                collate_fn=dataset.collate_fn,
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_val_workers,
                pin_memory=True,
                persistent_workers=num_val_workers > 0,
                multiprocessing_context=val_worker_context,
                collate_fn=dataset.collate_fn,
            )

        # Log data loader information
        logger.info(
            f"Created data loaders with {len(train_loader.dataset)} training samples "
            f"and {len(val_loader.dataset)} validation samples"
        )
        timer.lap("dataloaders")

        # Model doesn't need to know about ids or names, just data types
        input_data_types = extract_data_types(input_cross_embodiment_description)
        output_data_types = extract_data_types(output_cross_embodiment_description)
        dataset_statistics_by_role = dataset.dataset_statistics
        model_init_description = ModelInitDescription(
            input_dataset_statistics=dataset_statistics_by_role["input"],
            output_dataset_statistics=dataset_statistics_by_role["output"],
            input_data_types=input_data_types,
            output_data_types=output_data_types,
            input_observation_horizon=cfg.input_observation_horizon,
            input_observation_stride=cfg.input_observation_stride,
            output_prediction_horizon=cfg.output_prediction_horizon,
            frequency=cfg.frequency,
        )

        model, algorithm_config = get_model_and_algorithm_config(
            cfg, model_init_description
        )
        timer.lap("build_model")

        training_id = getattr(cfg, "training_id", None)
        training_storage_handler = TrainingStorageHandler(
            local_dir=cfg.local_output_dir,
            training_job_id=training_id,
            algorithm_config=algorithm_config,
            input_cross_embodiment_description=input_cross_embodiment_description,
            output_cross_embodiment_description=output_cross_embodiment_description,
            input_preprocessing_config=inference_input_preprocessing_config,
            output_preprocessing_config=inference_output_preprocessing_config,
        )

        logger.info(
            f"Created model with "
            f"{sum(p.numel() for p in model.parameters()):,} parameters"
        )

        training_logger: TrainingLogger
        if training_id is None:
            from neuracore.ml.logging.tensorboard_training_logger import (
                TensorboardTrainingLogger,
            )

            training_logger = (
                TensorboardTrainingLogger(
                    log_dir=Path(cfg.local_output_dir) / "tensorboard"
                )
                if run_logger is None
                else run_logger
            )
        else:
            training_logger = CloudTrainingLogger(
                training_id=training_id,
            )

        trainer = DistributedTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            training_logger=training_logger,
            storage_handler=training_storage_handler,
            output_dir=Path(cfg.local_output_dir),
            num_epochs=cfg.epochs,
            log_freq=cfg.logging_frequency,
            system_log_freq=cfg.get("system_logging_frequency", 200),
            train_device_preprocessing=(
                train_input_preprocessing_config.split_by_stage()[1],
                train_output_preprocessing_config.split_by_stage()[1],
            ),
            inference_device_preprocessing=(
                inference_input_preprocessing_config.split_by_stage()[1],
                inference_output_preprocessing_config.split_by_stage()[1],
            ),
            keep_last_n_checkpoints=cfg.keep_last_n_checkpoints,
            checkpoint_saving_frequency=cfg.checkpoint_saving_frequency,
            clip_grad_norm=algorithm_config.get("clip_grad_norm", None),
            rank=rank,
            world_size=world_size,
            device=device,
            find_unused_parameters=find_unused_parameters,
            validation_rollout_frequency=int(
                cfg.get("validation_rollout_frequency", 0)
            ),
            rollout_dataset=rollout_dataset,
        )
        timer.lap("build_trainer")

        # A failed resume load aborts the run. Continuing would train and save
        # artifacts from unrestored state.
        start_epoch = 0
        if cfg.resume_checkpoint_path is not None:
            start_epoch = _load_resume_checkpoint(
                trainer,
                cfg.resume_checkpoint_path,
                world_size,
            )
            logger.info(f"Resumed from checkpoint at epoch {start_epoch}")
            timer.lap("load_checkpoint")

        # Start training
        try:
            logger.info(f"Training started (target {cfg.epochs} epochs).")
            trainer.train(start_epoch=start_epoch)
            timer.lap("train")
            logger.info("Training completed successfully!")
        except Exception:
            logger.error("Training failed.", exc_info=True)
            raise

    except BaseException as error:
        if run_logger is not None:
            run_logger.end_training(error)
        raise
    finally:
        # Clean up distributed process group
        if world_size > 1 and torch.distributed.is_initialized():
            cleanup_distributed()
            timer.lap("cleanup_distributed")
        timer.total()

        logger.info(f"Process {rank} completed")


def _synchronization_details(
    cfg: DictConfig, cross_embodiment_union: CrossEmbodimentUnion
) -> SynchronizationDetails:
    """Return how the dataset is synchronized for the run."""
    return SynchronizationDetails(
        frequency=cfg.frequency,
        cross_embodiment_union=cross_embodiment_union,
        max_delay_s=(
            sys.float_info.max
            if getattr(cfg, "max_delay_s", None) is None
            else cfg.max_delay_s
        ),
        allow_duplicates=cfg.allow_duplicates,
        trim_start_end=cfg.trim_start_end,
        trim_no_movement_at_start_threshold=getattr(
            cfg, "trim_no_movement_at_start_threshold", None
        ),
    )


def _register_local_run(
    cfg: DictConfig,
    synchronization_details: SynchronizationDetails,
    input_cross_embodiment_description: CrossEmbodimentDescription,
    output_cross_embodiment_description: CrossEmbodimentDescription,
) -> LocalTrainingRunReporter | None:
    """Register a local run with Neuracore and start its heartbeat.

    An error that stops the run interrupts the main thread.

    Returns:
        The reporter of the registered run, or None when Neuracore does not
        record local runs.
    """
    client = LocalTrainingRunClient(get_current_org())
    algorithm_id = cfg.get("algorithm_id") or client.find_algorithm_id(
        hydra_algorithm_name(cfg.algorithm)
    )
    registered = client.register(
        LocalTrainingJobRequest(
            dataset_id=cfg.dataset_id,
            name=cfg._resolved_training_name,
            algorithm_id=algorithm_id,
            # A local run uploads no rollouts, so the web app shows them as off.
            algorithm_config={
                **_algorithm_config(cfg),
                "epochs": cfg.epochs,
                "validation_rollout_points": 0,
            },
            synchronization_details=synchronization_details,
            input_cross_embodiment_description=input_cross_embodiment_description,
            output_cross_embodiment_description=output_cross_embodiment_description,
        )
    )
    if not registered:
        return None
    reporter = LocalTrainingRunReporter(client)
    reporter.interrupt_main_thread_on_stop()
    return reporter


def _try_report_error_to_cloud(cfg: DictConfig, error_msg: str) -> None:
    """Best-effort attempt to report a training error to the cloud.

    This function is deliberately exception-safe: it will never raise, so it
    cannot mask the original error that triggered the call.

    Args:
        cfg: Hydra configuration (may be only partially resolved).
        error_msg: Formatted traceback / error message to persist.
    """
    try:
        nc.login()
        org_id = getattr(cfg, "org_id", None)
        if org_id is not None:
            nc.set_organization(org_id)
        local_output_dir = getattr(cfg, "local_output_dir", None)
        training_id = getattr(cfg, "training_id", None)
        storage_handler = TrainingStorageHandler(
            local_dir=str(local_output_dir) if local_output_dir else "./output",
            training_job_id=training_id,
        )
        storage_handler.report_training_error(error_msg)
        logger.info("Successfully reported training error to cloud.")
    except Exception:
        logger.error("Failed to report training error to cloud.", exc_info=True)


def _main(cfg: DictConfig) -> None:
    """Inner implementation of main.

    Separated so the outer wrapper can catch
    any exception and report it to the cloud before re-raising.

    Args:
        cfg: Fully resolved Hydra configuration.
    """
    timer = StepTimer("main")
    # Wall clock, so it includes interpreter start, imports and Hydra setup.
    process_started_at = psutil.Process().create_time()
    process_start_to_main_s = time.time() - process_started_at
    _raise_open_file_limit()

    if "algorithm" in cfg:
        install_packaged_algorithm_requirements(cfg.algorithm._target_)

    # Merge Config with the base config from the algorithm
    cfg = resolve_user_input_config(cfg)

    setup_logging(cfg.local_output_dir)
    logger.info(
        "[timing] main/process_start_to_main: %.2fs (process started at epoch %.3f)",
        process_start_to_main_s,
        process_started_at,
    )
    # One lap: anything logged before setup_logging would miss train.log.
    timer.lap("install_requirements_and_resolve_config")
    log_streamer: CloudLogStreamer | None = None
    local_run: LocalTrainingRunReporter | None = None

    try:
        # Checks all parameters are valid inputs
        validate_complete_config(cfg)

        # Login before constructing cloud storage so org/auth state is available.
        nc.login()
        if cfg.org_id is not None:
            nc.set_organization(cfg.org_id)

        training_id = cfg.get("training_id")
        # If a training ID is provided,
        # We assume it is a Cloud Training Run
        setup_storage_handler: TrainingStorageHandler | None = None
        if training_id is not None:
            setup_storage_handler = TrainingStorageHandler(
                local_dir=cfg.local_output_dir,
                training_job_id=training_id,
            )
            log_streamer = CloudLogStreamer(
                storage_handler=setup_storage_handler,
                output_dir=Path(cfg.local_output_dir),
            )
            log_streamer.start()
        timer.lap("login_and_setup")

        if cfg.dataset_name is not None:
            dataset = nc.get_dataset(name=cfg.dataset_name)
        else:
            dataset = nc.get_dataset(id=cfg.dataset_id)
        timer.lap("get_dataset")

        cfg = resolve_to_complete_config(cfg, dataset=dataset)
        logger.info("Training configuration:")
        # This log is uploaded, so the config must not read secrets via oc.env.
        logged_cfg = OmegaConf.masked_copy(cfg, [k for k in cfg if k != "hydra"])
        logger.info(OmegaConf.to_yaml(logged_cfg, resolve=True))
        logger.info(f"Training run directory: {cfg.local_output_dir}")

        dataset.cache_dir = _resolve_recording_cache_dir(cfg)
        dataset.cache_dir.mkdir(parents=True, exist_ok=True)

        input_cross_embodiment_description = cfg.input_cross_embodiment_description
        output_cross_embodiment_description = cfg.output_cross_embodiment_description
        # =========================================================
        # From here onwards we only deal with robot IDs, not names
        # =========================================================
        batch_size = cfg.batch_size

        # Validate that the provided parameters are consistent and sufficient

        # Prepare data types for synchronization. A synthesized done flag is not
        # in the dataset, so it is left out of synchronization and added after.
        done_tail_s = cfg.get("synthesize_done_tail_s")
        synthesize_done = should_synthesize_done(done_tail_s, dataset)
        cross_embodiment_union: CrossEmbodimentUnion = (
            merge_cross_embodiment_description(
                input_cross_embodiment_description, output_cross_embodiment_description
            )
        )
        if synthesize_done:
            output_cross_embodiment_description = (
                add_done_to_cross_embodiment_description(
                    output_cross_embodiment_description
                )
            )

        # Save local metadata so CLI can inspect local runs without cloud access
        _save_local_training_metadata(
            cfg,
            algorithm_name=cfg.algorithm_name,
            input_cross_embodiment_description=input_cross_embodiment_description,
            output_cross_embodiment_description=output_cross_embodiment_description,
            cross_embodiment_union=cross_embodiment_union,
        )
        timer.lap("resolve_full_config")
        if training_id is not None:
            _log_estimated_finish(cfg, dataset, cross_embodiment_union)

        backend_sync_lapped = False
        sync_at_pod_start_logged = False

        synchronization_details = _synchronization_details(cfg, cross_embodiment_union)
        if setup_storage_handler is None:
            local_run = _register_local_run(
                cfg,
                synchronization_details,
                input_cross_embodiment_description,
                output_cross_embodiment_description,
            )

        def _report_phase(status: TrainingJobStatus) -> None:
            if setup_storage_handler is not None:
                setup_storage_handler.update_training_progress(
                    TrainingProgress(status=status)
                )
            if local_run is not None:
                local_run.report_phase(status)

        def _report_sync_progress(done: int, total: int) -> None:
            nonlocal backend_sync_lapped, sync_at_pod_start_logged
            if not sync_at_pod_start_logged:
                # Recordings the backend synced before this pod started.
                sync_at_pod_start_logged = True
                logger.debug(
                    "[cache] main/sync_at_pod_start: done=%s total=%s", done, total
                )
            if done >= total and not backend_sync_lapped:
                # Separates waiting for the backend sync from the prefetch after it.
                backend_sync_lapped = True
                timer.lap("wait_for_backend_sync")
            if setup_storage_handler is None:
                return
            if done < total:
                setup_storage_handler.update_training_progress(
                    TrainingProgress(
                        status=TrainingJobStatus.SYNCING_DATA,
                        phase_progress=TrainingPhaseProgress(
                            num_completed_items=done,
                            num_total_items=total,
                        ),
                    )
                )

        def _report_download_progress(done: int, total: int) -> None:
            if setup_storage_handler is None:
                return
            setup_storage_handler.update_training_progress(
                TrainingProgress(
                    status=TrainingJobStatus.FETCHING_DATA,
                    phase_progress=TrainingPhaseProgress(
                        num_completed_items=done,
                        num_total_items=total,
                    ),
                )
            )

        synchronized_dataset = dataset.synchronize(
            frequency=synchronization_details.frequency,
            cross_embodiment_union=synchronization_details.cross_embodiment_union,
            prefetch_videos=True,
            max_prefetch_decode_workers=cfg.max_prefetch_decode_workers,
            num_concurrent_prefetch_requests=cfg.num_concurrent_prefetch_requests,
            max_delay_s=synchronization_details.max_delay_s,
            allow_duplicates=synchronization_details.allow_duplicates,
            trim_start_end=synchronization_details.trim_start_end,
            trim_no_movement_at_start_threshold=(
                synchronization_details.trim_no_movement_at_start_threshold
            ),
            synchronization_progress_reporter=_report_sync_progress,
            download_progress_reporter=_report_download_progress,
        )

        if setup_storage_handler is not None:
            setup_storage_handler.wait_for_pending_progress_updates()
        timer.lap("prefetch_recordings")

        if synthesize_done:
            synchronized_dataset = DoneTailDataset(synchronized_dataset, done_tail_s)
            logger.info(
                "Synthesizing the done flag: each episode ends with %d done "
                "frame(s) (%.3gs).",
                synchronized_dataset.tail_length,
                done_tail_s,
            )

        # Check if distributed training is enabled and multiple GPUs are available
        world_size = torch.cuda.device_count()

        # Built-in algorithms keep DDP's faster default, which skips the
        # per-step search for unused parameters. Custom algorithms use what
        # validation recorded about them.
        find_unused_parameters = False
        if cfg.algorithm_id is not None:
            # Download the algorithm so that it can be processed later
            logger.info(f"Downloading algorithm from cloud with ID: {cfg.algorithm_id}")
            storage_handler = AlgorithmStorageHandler(algorithm_id=cfg.algorithm_id)
            extract_dir = Path(cfg.local_output_dir) / "algorithm"
            storage_handler.download_algorithm(extract_dir=extract_dir)
            logger.info(f"Algorithm extracted to {extract_dir}")
            timer.lap("download_algorithm")
            find_unused_parameters = storage_handler.has_unused_parameters()
            if find_unused_parameters and world_size > 1:
                logger.warning(
                    "Multi-GPU training will search for unused parameters on "
                    "every step because validation found trainable parameters "
                    "that receive no gradient. This is slower. To avoid it, "
                    "freeze or remove them and re-upload the algorithm."
                )

        device = None
        if cfg.device is not None:
            device = torch.device(cfg.device)
        else:
            device = get_default_device()

        (
            train_input_preprocessing_config,
            train_output_preprocessing_config,
        ) = resolve_input_output_preprocessing(
            cfg.get("train_preprocessing"),
            role_name="train_preprocessing",
        )
        (
            inference_input_preprocessing_config,
            inference_output_preprocessing_config,
        ) = resolve_input_output_preprocessing(
            cfg.get("inference_preprocessing"),
            role_name="inference_preprocessing",
        )
        timer.lap("resolve_preprocessing")

        # Create a pytorch synchronized dataset
        # NOTE: we are creating it here, and not in training to access the first sample
        # for batch size autotuning, if used. Construction also loads/calculates
        # dataset statistics.
        _report_phase(TrainingJobStatus.CALCULATING_STATISTICS)
        pytorch_dataset = PytorchSynchronizedDataset(
            synchronized_dataset=synchronized_dataset,
            input_cross_embodiment_description=input_cross_embodiment_description,
            output_cross_embodiment_description=output_cross_embodiment_description,
            input_observation_horizon=cfg.input_observation_horizon,
            input_observation_stride=cfg.input_observation_stride,
            output_prediction_horizon=cfg.output_prediction_horizon,
            input_preprocessing_config=train_input_preprocessing_config,
            output_preprocessing_config=train_output_preprocessing_config,
            sample_cache=cfg.get("dataset_sample_cache", True),
        )
        timer.lap("build_dataset_and_stats")

        # Handle batch size configuration
        if isinstance(batch_size, str) and batch_size.lower() == "auto":
            _report_phase(TrainingJobStatus.TUNING_BATCH_SIZE)
            logger.info("Finding the largest batch size that fits in GPU memory…")
            # Find the largest batch size that fits in RAM and GPU memory
            optimal_batch_size = determine_optimal_batch_size(
                cfg=cfg,
                dataset=pytorch_dataset,
                input_cross_embodiment_description=input_cross_embodiment_description,
                output_cross_embodiment_description=output_cross_embodiment_description,
                device=device,
            )

            batch_size = optimal_batch_size
        else:
            # Check if the specified batch size fits in RAM and GPU memory
            assert_valid_batch_size(
                batch_size=int(batch_size),
                cfg=cfg,
                dataset=pytorch_dataset,
                input_cross_embodiment_description=input_cross_embodiment_description,
                output_cross_embodiment_description=output_cross_embodiment_description,
                device=device,
            )

            batch_size = int(batch_size)
        timer.lap("batch_size_selection")

        logger.info(f"Using batch size {batch_size} per GPU.")
        _report_phase(TrainingJobStatus.TRAINING)
        if setup_storage_handler is not None:
            setup_storage_handler.wait_for_pending_progress_updates()
        local_run_client = None if local_run is None else local_run.hand_over()
        timer.lap("status_update")

        if world_size > 1:
            # Use multiprocessing to launch multiple processes
            mp.spawn(
                run_training,
                args=(
                    world_size,
                    cfg,
                    batch_size,
                    input_cross_embodiment_description,
                    output_cross_embodiment_description,
                    inference_input_preprocessing_config,
                    inference_output_preprocessing_config,
                    train_input_preprocessing_config,
                    train_output_preprocessing_config,
                    pytorch_dataset,
                    device,
                    local_run_client,
                    find_unused_parameters,
                ),
                nprocs=world_size,
                join=True,
            )
        else:
            # Single GPU or CPU training
            run_training(
                0,
                1,
                cfg,
                batch_size,
                input_cross_embodiment_description,
                output_cross_embodiment_description,
                inference_input_preprocessing_config,
                inference_output_preprocessing_config,
                train_input_preprocessing_config,
                train_output_preprocessing_config,
                pytorch_dataset,
                device,
                local_run_client=local_run_client,
                find_unused_parameters=find_unused_parameters,
            )
        timer.lap("run_training")
        _log_sample_cache_sizes(pytorch_dataset)
    except BaseException as error:
        if local_run is not None:
            local_run.end_before_training(error)
        raise
    finally:
        # Logged before closing the streamer, so the cloud log includes it.
        timer.total()
        if log_streamer is not None:
            log_streamer.close()
            timer.lap("log_streamer_close")


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main function to run the training script."""
    # Read training_id early — before any code that might raise — so it is
    # available for error reporting even if cfg resolution fails later.
    training_id = getattr(cfg, "training_id", None)

    try:
        _main(cfg)
    except Exception:
        error_msg = traceback.format_exc()
        logger.error("Training script failed:\n%s", error_msg)
        if training_id is not None:
            _try_report_error_to_cloud(cfg, error_msg)
        raise


if __name__ == "__main__":
    main()
