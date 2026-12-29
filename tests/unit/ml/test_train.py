"""Tests for train.py training script.

This module provides comprehensive testing for the training script functionality
including logging setup, model configuration, data type conversion, batch size
autotuning, and training execution.
"""

import asyncio
import gc
import inspect
import json
import logging
import os
import signal
import tempfile
import time
from functools import partial
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from neuracore_types import (
    BatchedJointData,
    BatchedNCData,
    CrossEmbodimentUnion,
    DataItemStats,
    DataType,
    GPUType,
    JointDataStats,
    ModelInitDescription,
    TrainingJobStatus,
)
from omegaconf import DictConfig, OmegaConf

from neuracore.core.const import DEFAULT_RECORDING_CACHE_DIR
from neuracore.core.exceptions import (
    ComputeLicenseError,
    LocalTrainingRunUnreachableError,
    ServerUnreachableError,
    TrainingRunError,
)
from neuracore.core.utils.embodiment_description_utils import extract_data_types
from neuracore.ml import BatchedTrainingOutputs, NeuracoreModel
from neuracore.ml.datasets.pytorch_synchronized_dataset import (
    PytorchSynchronizedDataset,
)
from neuracore.ml.logging.local_training_run_logger import LocalTrainingRunReporter
from neuracore.ml.train import (
    DEFAULT_OPEN_FILE_LIMIT,
    _main,
    _raise_open_file_limit,
    _resolve_recording_cache_dir,
    _serialize_cross_embodiment_description,
    assert_valid_batch_size,
    determine_optimal_batch_size,
    get_model_and_algorithm_config,
    main,
    run_training,
    setup_logging,
)
from neuracore.ml.trainers.batch_autotuner import find_optimal_batch_size
from neuracore.ml.utils.preprocessing import (
    resolve_input_output_preprocessing,
    resolve_preprocessing_config,
)
from neuracore.ml.utils.training_config import (
    _RESOLVED_TRAINING_RUN_NAMES,
    _resolve_algorithm_name_and_supported_data_types,
    _resolve_algorithm_name_config,
    _resolve_cross_embodiment_description,
    _resolve_training_run_name,
    resolve_to_complete_config,
    resolve_user_input_config,
)

# Read before a test replaces the classes that the annotations name.
RUN_TRAINING_SIGNATURE = inspect.signature(run_training)

SKIP_TEST = (
    os.environ.get("CI", "false").lower() == "true" or not torch.cuda.is_available()
)

INPUT_CROSS_EMBODIMENT_SPEC = {
    "robot-id-1": {
        "JOINT_POSITIONS": {
            0: "joint_1",
            1: "joint_2",
        },
        "JOINT_VELOCITIES": {
            0: "joint_1_vel",
            1: "joint_2_vel",
        },
    },
    "robot-id-2": {
        "JOINT_POSITIONS": {
            0: "joint_a",
            1: "joint_b",
        },
        "JOINT_VELOCITIES": {
            0: "joint_a_vel",
            1: "joint_b_vel",
        },
    },
}

OUTPUT_CROSS_EMBODIMENT_SPEC = {
    "robot-id-1": {
        "JOINT_TARGET_POSITIONS": {
            0: "joint_1",
            1: "joint_2",
        },
    },
    "robot-id-2": {
        "JOINT_TARGET_POSITIONS": {
            0: "joint_a",
            1: "joint_b",
        },
    },
}

MINIMAL_ROLE_PREPROCESSING_CFG = {
    "input": {
        "RGB_IMAGES": [{
            "_target_": "neuracore.ml.preprocessing.methods.resize_pad.ResizePad",
            "size": [224, 224],
        }]
    },
    "output": {
        "RGB_IMAGES": [{
            "_target_": "neuracore.ml.preprocessing.methods.resize_pad.ResizePad",
            "size": [224, 224],
        }]
    },
}


class TestResolvePreprocessingConfig:
    def test_resolves_input_preprocessing_config(self):
        cfg = OmegaConf.create({
            "RGB_IMAGES": [{
                "_target_": ("neuracore.ml.preprocessing.methods.resize_pad.ResizePad"),
                "size": [224, 224],
            }],
            "DEPTH_IMAGES": [{
                "_target_": ("neuracore.ml.preprocessing.methods.resize_pad.ResizePad"),
                "size": [200, 300],
            }],
        })

        resolved = resolve_preprocessing_config(cfg)

        assert set(resolved.keys()) == {DataType.RGB_IMAGES, DataType.DEPTH_IMAGES}
        assert len(resolved[DataType.RGB_IMAGES]) == 1
        assert len(resolved[DataType.DEPTH_IMAGES]) == 1
        assert resolved[DataType.RGB_IMAGES][0].__class__.__name__ == "ResizePad"
        assert resolved[DataType.DEPTH_IMAGES][0].__class__.__name__ == "ResizePad"
        assert tuple(resolved[DataType.RGB_IMAGES][0].size) == (224, 224)
        assert tuple(resolved[DataType.DEPTH_IMAGES][0].size) == (200, 300)

    def test_resolves_output_preprocessing_config(self):
        cfg = OmegaConf.create({
            "RGB_IMAGES": [{
                "_target_": ("neuracore.ml.preprocessing.methods.resize_pad.ResizePad"),
                "size": [160, 200],
            }]
        })

        resolved = resolve_preprocessing_config(cfg)

        assert set(resolved.keys()) == {DataType.RGB_IMAGES}
        assert resolved[DataType.RGB_IMAGES][0].__class__.__name__ == "ResizePad"
        assert tuple(resolved[DataType.RGB_IMAGES][0].size) == (160, 200)

    def test_resolves_input_output_preprocessing_roles(self):
        role = OmegaConf.create(MINIMAL_ROLE_PREPROCESSING_CFG)
        input_cfg, output_cfg = resolve_input_output_preprocessing(
            role, role_name="train_preprocessing"
        )
        assert DataType.RGB_IMAGES in input_cfg
        assert DataType.RGB_IMAGES in output_cfg


class MainTestSetup:
    def __init__(self, monkeypatch, cuda_device_count=1):
        self.monkeypatch = monkeypatch
        self.cuda_device_count = cuda_device_count

        self.mock_dataset = Mock()
        self.mock_dataset.id = "test-dataset-id"
        self.mock_dataset.name = "test-dataset-name"
        # Provide realistic robot metadata for code paths that resolve robot keys.
        # Many tests use cross-embodiment specs.
        self.mock_dataset.robot_ids = ["robot-id-1", "robot-id-2"]
        self.mock_synchronized_dataset = Mock()
        self.mock_pytorch_dataset = Mock(spec=PytorchSynchronizedDataset)
        self.mock_pytorch_dataset.cross_embodiment_description = Mock()
        self.mock_pytorch_dataset.__len__ = Mock(return_value=100)
        self.mock_pytorch_dataset.load_sample = Mock(return_value=Mock())
        self.mock_pytorch_dataset.__getitem__ = Mock(
            side_effect=lambda idx: self.mock_pytorch_dataset.load_sample(idx)
        )

        self.mock_login = Mock()
        self.mock_set_organization = Mock()
        self.mock_get_dataset = Mock(return_value=self.mock_dataset)
        self.mock_dataset.synchronize = Mock(
            return_value=self.mock_synchronized_dataset
        )
        self.mock_pytorch_dataset_class = Mock(return_value=self.mock_pytorch_dataset)
        self.mock_resolve_input_output_preprocessing = Mock(return_value=({}, {}))
        self.mock_run_training = Mock()
        self.mock_cuda_device_count = Mock(return_value=self.cuda_device_count)
        self.mock_storage_handler = Mock()
        self.mock_storage_handler.download_algorithm = Mock()
        self.mock_storage_handler.algorithm_metadata = {"unused_parameter_names": []}
        self.mock_storage_handler.has_unused_parameters = Mock(return_value=False)
        self.mock_storage_handler_class = Mock(return_value=self.mock_storage_handler)
        self.mock_training_storage_handler = Mock()
        self.mock_training_storage_handler_class = Mock(
            return_value=self.mock_training_storage_handler
        )
        self.mock_cloud_log_streamer = Mock()
        self.mock_cloud_log_streamer_class = Mock(
            return_value=self.mock_cloud_log_streamer
        )
        self.mock_get_algorithms = Mock(
            return_value=[{"id": "test-algorithm-id", "name": "test-algorithm"}]
        )
        self.mock_get_algorithm = Mock(
            return_value={
                "id": "test-algorithm-id",
                "name": "test-algorithm",
                "supported_input_data_types": [DataType.JOINT_POSITIONS],
                "supported_output_data_types": [DataType.JOINT_TARGET_POSITIONS],
            }
        )
        self.mock_get_algorithm_name = Mock(return_value="test-algorithm")
        self.mock_validate_training_params = Mock()
        self.mock_local_run_client_class = Mock()
        self.mock_local_run_client = self.mock_local_run_client_class.return_value
        self.mock_local_run_client.register.return_value = False
        self.mock_local_run_client.find_algorithm_id.return_value = "test-algorithm-id"

    def setup_mocks(
        self,
        include_set_organization=False,
        include_get_default_device=False,
        include_determine_optimal_batch_size=False,
        include_mp_spawn=False,
    ):
        """Apply all monkeypatch.setattr calls for common mocks."""
        self.monkeypatch.setattr("neuracore.ml.train.logger.info", Mock())
        self.monkeypatch.setattr("neuracore.login", self.mock_login)
        self.monkeypatch.setattr("neuracore.get_dataset", self.mock_get_dataset)
        self.monkeypatch.setattr(
            "neuracore.ml.utils.training_config._get_algorithms",
            self.mock_get_algorithms,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.utils.training_config.get_algorithm",
            self.mock_get_algorithm,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.utils.training_config.get_algorithm_name",
            self.mock_get_algorithm_name,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.utils.training_config.validate_training_params",
            self.mock_validate_training_params,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.resolve_input_output_preprocessing",
            self.mock_resolve_input_output_preprocessing,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.PytorchSynchronizedDataset",
            self.mock_pytorch_dataset_class,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.run_training", self.mock_run_training
        )
        self.mock_assert_valid_batch_size = Mock()
        self.monkeypatch.setattr(
            "neuracore.ml.train.assert_valid_batch_size",
            self.mock_assert_valid_batch_size,
        )
        self.monkeypatch.setattr("torch.cuda.device_count", self.mock_cuda_device_count)
        self.monkeypatch.setattr(
            "neuracore.ml.train.AlgorithmStorageHandler",
            self.mock_storage_handler_class,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.TrainingStorageHandler",
            self.mock_training_storage_handler_class,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.CloudLogStreamer",
            self.mock_cloud_log_streamer_class,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.utils.training_config.convert_cross_embodiment_description_names_to_ids",
            Mock(side_effect=lambda x: x),
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.get_current_org", Mock(return_value="org1")
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.LocalTrainingRunClient",
            self.mock_local_run_client_class,
        )

        if include_set_organization:
            self.monkeypatch.setattr(
                "neuracore.set_organization", self.mock_set_organization
            )

        if include_get_default_device:
            self.mock_get_default_device = Mock(return_value=torch.device("cuda:0"))
            self.monkeypatch.setattr(
                "neuracore.ml.train.get_default_device", self.mock_get_default_device
            )

        if include_determine_optimal_batch_size:
            self.mock_determine_optimal_batch_size = Mock()
            self.monkeypatch.setattr(
                "neuracore.ml.train.determine_optimal_batch_size",
                self.mock_determine_optimal_batch_size,
            )

        if include_mp_spawn:
            self.mock_mp_spawn = Mock()
            self.monkeypatch.setattr("torch.multiprocessing.spawn", self.mock_mp_spawn)


class LocalValidationAlgorithm:
    @staticmethod
    def get_supported_input_data_types() -> set[DataType]:
        return {DataType.JOINT_POSITIONS}

    @staticmethod
    def get_supported_output_data_types() -> set[DataType]:
        return {DataType.JOINT_TARGET_POSITIONS}


class RunTrainingTestSetup:
    def __init__(
        self,
        monkeypatch,
        model_init_description,
        mock_model_class,
        world_size=1,
        rank=0,
        batch_size=8,
        checkpoint_epoch=None,
        use_cloud_logger=False,
    ):
        self.monkeypatch = monkeypatch
        self.world_size = world_size
        self.rank = rank
        self.batch_size = batch_size

        # Create mock model and config
        self.mock_model = mock_model_class(model_init_description)
        self.mock_get_model_config = Mock(return_value=(self.mock_model, {}))

        # Create distributed training mocks
        self.mock_setup = Mock()
        self.mock_cleanup = Mock()

        # Create trainer mocks
        self.mock_trainer = Mock()
        if checkpoint_epoch is not None:
            self.mock_trainer.load_checkpoint.return_value = {"epoch": checkpoint_epoch}
        self.mock_trainer.train = Mock()
        self.mock_trainer._any_rank_failed.return_value = False
        self.mock_trainer_class = Mock(return_value=self.mock_trainer)

        # Create storage and logging mocks
        self.mock_storage_handler = Mock()
        if use_cloud_logger:
            self.mock_cloud_logger = Mock()
            self.mock_tensorboard_logger = None
        else:
            self.mock_tensorboard_logger = Mock()
            self.mock_cloud_logger = None
        self.mock_login = Mock()
        self.mock_local_run_logger = Mock()

    def setup_mocks(self):
        """Apply all monkeypatch.setattr calls for run_training mocks."""
        self.monkeypatch.setattr(
            "neuracore.ml.train.setup_distributed", self.mock_setup
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.cleanup_distributed", self.mock_cleanup
        )
        self.monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
        self.monkeypatch.setattr(
            "neuracore.ml.train.DistributedTrainer", self.mock_trainer_class
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.get_model_and_algorithm_config",
            self.mock_get_model_config,
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.TrainingStorageHandler", self.mock_storage_handler
        )
        self.monkeypatch.setattr("neuracore.login", self.mock_login)
        self.monkeypatch.setattr(
            "neuracore.ml.train.LocalTrainingRunLogger", self.mock_local_run_logger
        )

        if self.mock_cloud_logger is not None:
            self.monkeypatch.setattr(
                "neuracore.ml.train.CloudTrainingLogger", self.mock_cloud_logger
            )
        else:
            self.monkeypatch.setattr(
                "neuracore.ml.logging.tensorboard_training_logger.TensorboardTrainingLogger",
                self.mock_tensorboard_logger,
            )

        # These tests mock the dataset; they are not covering the episode split.
        mock_train_dataset = Mock(unsafe=True)
        mock_train_dataset.__len__ = Mock(return_value=80)
        mock_val_dataset = Mock(unsafe=True)
        mock_val_dataset.__len__ = Mock(return_value=20)
        self.mock_split_train_val = Mock(
            return_value=(mock_train_dataset, mock_val_dataset, None)
        )
        self.monkeypatch.setattr(
            "neuracore.ml.train.split_train_val_datasets",
            self.mock_split_train_val,
        )

    def call_run_training(self, cfg, dataset, local_run_client=None):
        """Call run_training with the configured parameters."""
        inference_input, inference_output = resolve_input_output_preprocessing(
            cfg.inference_preprocessing, role_name="inference_preprocessing"
        )
        train_input, train_output = resolve_input_output_preprocessing(
            cfg.get("train_preprocessing", cfg.inference_preprocessing),
            role_name="train_preprocessing",
        )
        return run_training(
            self.rank,
            self.world_size,
            cfg,
            self.batch_size,
            cfg.input_cross_embodiment_description,
            cfg.output_cross_embodiment_description,
            inference_input,
            inference_output,
            train_input,
            train_output,
            dataset,
            local_run_client=local_run_client,
        )


@pytest.fixture
def temp_output_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def model_init_description() -> ModelInitDescription:
    joint_data_item_stats = JointDataStats(
        value=DataItemStats(
            mean=np.array([
                0.0,
            ]),
            std=np.array([
                1.0,
            ]),
            count=np.array([100]),
            min=np.array([
                -3.0,
            ]),
            max=np.array([3.0]),
        )
    )
    return ModelInitDescription(
        input_data_types={DataType.JOINT_POSITIONS, DataType.JOINT_VELOCITIES},
        output_data_types={DataType.JOINT_TARGET_POSITIONS},
        input_dataset_statistics={
            DataType.JOINT_POSITIONS: [joint_data_item_stats] * 2,
            DataType.JOINT_VELOCITIES: [joint_data_item_stats] * 2,
            DataType.JOINT_TARGET_POSITIONS: [joint_data_item_stats] * 2,
        },
        output_dataset_statistics={
            DataType.JOINT_POSITIONS: [joint_data_item_stats] * 2,
            DataType.JOINT_VELOCITIES: [joint_data_item_stats] * 2,
            DataType.JOINT_TARGET_POSITIONS: [joint_data_item_stats] * 2,
        },
        output_prediction_horizon=5,
    )


@pytest.fixture
def mock_model_class() -> NeuracoreModel:
    class MockModel(NeuracoreModel):
        @staticmethod
        def get_supported_gpus() -> frozenset[GPUType]:
            return frozenset({GPUType.NVIDIA_TESLA_V100})

        def __init__(self, model_init_description, **kwargs):
            super().__init__(model_init_description)
            self.kwargs = kwargs
            # Add a dummy parameter so optimizer can be created
            self.dummy_param = torch.nn.Parameter(torch.zeros(1))

        def forward(self, batch) -> dict[DataType, list[BatchedNCData]]:
            batched_joint_data = BatchedJointData(
                value=torch.zeros((len(batch), 5, 1), dtype=torch.float32)
            )
            return {
                DataType.JOINT_TARGET_POSITIONS: [batched_joint_data for _ in range(2)]
            }

        def training_step(self, batch):
            return BatchedTrainingOutputs(
                losses={"loss": torch.tensor(0.5)},
                metrics={},
            )

        def configure_optimizers(self) -> list[torch.optim.Optimizer]:
            return [torch.optim.Adam(self.parameters())]

        @staticmethod
        def get_supported_input_data_types() -> list[DataType]:
            return [DataType.JOINT_POSITIONS, DataType.JOINT_VELOCITIES]

        @staticmethod
        def get_supported_output_data_types() -> list[DataType]:
            return [DataType.JOINT_TARGET_POSITIONS]

    return MockModel


@pytest.fixture
def mock_cfg_batch_size(temp_output_dir):
    return OmegaConf.create({
        "algorithm_id": "test-algorithm-id",
        "local_output_dir": str(temp_output_dir),
        "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
        "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
        "input_observation_horizon": 1,
        "input_observation_stride": 1,
        "output_prediction_horizon": 5,
        "frequency": 10,
        "max_batch_size": 32,
        "min_batch_size": 2,
        "max_prefetch_decode_workers": 4,
        "max_delay_s": 0.5,
        "allow_duplicates": True,
        "trim_start_end": True,
        "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
    })


@pytest.fixture
def mock_cfg_training(temp_output_dir) -> DictConfig:
    return OmegaConf.create({
        "algorithm_id": "test-algorithm-id",
        "local_output_dir": str(temp_output_dir),
        "seed": 42,
        "validation_split": 0.2,
        "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
        "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
        "input_observation_horizon": 1,
        "input_observation_stride": 1,
        "output_prediction_horizon": 5,
        "frequency": 10,
        "num_train_workers": 0,
        "num_val_workers": 0,
        "epochs": 1,
        "logging_frequency": 10,
        "keep_last_n_checkpoints": 3,
        "checkpoint_saving_frequency": 5,
        "training_id": None,
        "resume_checkpoint_path": None,
        "max_prefetch_decode_workers": 4,
        "max_delay_s": 0.5,
        "allow_duplicates": True,
        "trim_start_end": True,
        "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
    })


@pytest.fixture
def mock_preprocessing_configs_batch_size(
    mock_cfg_batch_size: DictConfig,
) -> tuple[dict[DataType, list], dict[DataType, list]]:
    """Resolve preprocessing once for batch-size tests."""
    return resolve_input_output_preprocessing(
        mock_cfg_batch_size.inference_preprocessing,
        role_name="inference_preprocessing",
    )


@pytest.fixture
def mock_dataset(
    model_init_description: ModelInitDescription,
) -> PytorchSynchronizedDataset:
    dataset = Mock(spec=PytorchSynchronizedDataset)
    dataset.dataset_statistics = {
        "input": model_init_description.input_dataset_statistics,
        "output": model_init_description.output_dataset_statistics,
    }
    dataset.__len__ = Mock(return_value=100)
    dataset.collate_fn = lambda x: x
    return dataset


class TestSetupLogging:
    """Tests for setup_logging function."""

    @pytest.mark.parametrize("rank,should_create_log_file", [(0, True), (1, False)])
    def test_setup_logging(self, temp_output_dir, rank, should_create_log_file):
        setup_logging(str(temp_output_dir), rank=rank)

        log_file = temp_output_dir / "train.log"
        if should_create_log_file:
            assert log_file.exists()
        else:
            assert not log_file.exists()

        logger = logging.getLogger(__name__)
        assert logger.level <= logging.INFO

    def test_setup_logging_creates_directory(self, temp_output_dir):
        new_dir = temp_output_dir / "new_dir"
        setup_logging(str(new_dir), rank=0)

        assert new_dir.exists()
        assert (new_dir / "train.log").exists()

    @pytest.fixture
    def isolated_root_logger(self):
        root = logging.getLogger()
        original_handlers = root.handlers[:]
        original_level = root.level
        original_neuracore_level = logging.getLogger("neuracore").level
        # Detach rather than close, since setup_logging(force=True) closes
        # every handler still attached to the root logger.
        root.handlers.clear()
        yield root
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = original_handlers
        root.setLevel(original_level)
        logging.getLogger("neuracore").setLevel(original_neuracore_level)

    def test_output_routed_by_level(
        self, temp_output_dir, isolated_root_logger, capsys
    ):
        setup_logging(str(temp_output_dir), rank=0)
        logger = logging.getLogger("neuracore.test")

        logger.debug("debug message")
        logger.info("info message")
        logger.warning("warning message")
        logger.error("error message")
        logger.critical("critical message")
        try:
            raise ValueError("boom")
        except ValueError:
            logger.exception("training failed")

        captured = capsys.readouterr()
        assert captured.out.splitlines() == [
            "DEBUG:neuracore.test:debug message",
            "INFO:neuracore.test:info message",
        ]
        err_lines = captured.err.splitlines()
        assert err_lines[:4] == [
            "WARNING:neuracore.test:warning message",
            "ERROR:neuracore.test:error message",
            "CRITICAL:neuracore.test:critical message",
            "ERROR:neuracore.test:training failed",
        ]
        assert err_lines[4] == "Traceback (most recent call last):"
        assert err_lines[-1] == "ValueError: boom"


class TestTrainingConfigMerge:
    """Tests for native Hydra user config composition."""

    def test_training_run_name_fails_when_name_exists_and_auto_increment_false(
        self, monkeypatch, tmp_path
    ):
        """Strict mode rejects a user-provided name that already has a run dir."""
        _RESOLVED_TRAINING_RUN_NAMES.clear()
        training_name = "duplicate-run"
        runs_dir = tmp_path / ".neuracore" / "training" / "runs"
        (runs_dir / training_name).mkdir(parents=True)
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.DEFAULT_CACHE_DIR",
            tmp_path / ".neuracore" / "training",
        )

        with pytest.raises(
            FileExistsError, match=r"A training named .* already exists"
        ):
            _resolve_training_run_name(
                training_name, training_name_auto_increment=False
            )

    def test_training_run_name_uses_suffix_when_auto_increment_true(
        self, monkeypatch, tmp_path
    ):
        """Auto-increment skips existing suffixes and returns the first free name."""
        _RESOLVED_TRAINING_RUN_NAMES.clear()
        training_name = "duplicate-run"
        runs_dir = tmp_path / ".neuracore" / "training" / "runs"
        (runs_dir / training_name).mkdir(parents=True)
        (runs_dir / f"{training_name}_1").mkdir()
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.DEFAULT_CACHE_DIR",
            tmp_path / ".neuracore" / "training",
        )

        assert (
            _resolve_training_run_name(training_name, training_name_auto_increment=True)
            == f"{training_name}_2"
        )

    def test_training_run_name_reuses_first_resolution_after_hydra_creates_dir(
        self, monkeypatch, tmp_path
    ):
        """Second config resolution must reuse the directory Hydra already created."""
        _RESOLVED_TRAINING_RUN_NAMES.clear()
        training_name = "duplicate-run"
        runs_dir = tmp_path / ".neuracore" / "training" / "runs"
        (runs_dir / training_name).mkdir(parents=True)
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.DEFAULT_CACHE_DIR",
            tmp_path / ".neuracore" / "training",
        )

        resolved_name = _resolve_training_run_name(
            training_name, training_name_auto_increment=True
        )
        # Simulate Hydra creating hydra.run.dir before the training main runs.
        (runs_dir / resolved_name).mkdir()

        assert (
            _resolve_training_run_name(training_name, training_name_auto_increment=True)
            == resolved_name
        )

    def test_training_run_name_generates_random_name_when_missing(self, monkeypatch):
        """Missing names use names_generator and normalize underscores to hyphens."""
        _RESOLVED_TRAINING_RUN_NAMES.clear()
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.generate_name",
            Mock(return_value="random_run"),
        )

        assert _resolve_training_run_name(None) == "random-run"

    def test_main_passes_cfg_through_to_hydra_composed_config(self, monkeypatch):
        captured_configs: list[DictConfig] = []

        def capture_main(cfg):
            captured_configs.append(cfg)

        monkeypatch.setattr("sys.argv", ["python", "-m", "neuracore.ml.train"])
        monkeypatch.setattr("neuracore.ml.train._main", capture_main)

        cfg = OmegaConf.create({
            "epochs": 3,
            "dataset_id": "dataset-id",
            "input_data_types": ["JOINT_VELOCITIES"],
            "algorithm_params": {"learning_rate": 0.001},
        })
        main(cfg)

        assert len(captured_configs) == 1
        assert captured_configs[0].epochs == 3
        assert captured_configs[0].dataset_id == "dataset-id"
        assert "seed" not in captured_configs[0]

    @pytest.mark.parametrize(
        "cfg",
        [
            {"algorithm_name": "CNNMLP", "epochs": 3},
            {"algorithm": None, "algorithm_name": "CNNMLP", "epochs": 3},
        ],
    )
    def test_resolves_algorithm_name_string_to_packaged_config(self, cfg):
        cfg = OmegaConf.create(cfg)

        resolved_cfg = _resolve_algorithm_name_config(cfg)

        assert resolved_cfg.algorithm._target_.endswith(".CNNMLP")
        assert resolved_cfg.epochs == 3
        assert resolved_cfg.algorithm.hidden_dim == 512
        assert resolved_cfg.algorithm_name == "CNNMLP"

    def test_algorithm_string_is_rejected(self):
        cfg = OmegaConf.create({"algorithm": "CNNMLP"})

        with pytest.raises(ValueError, match="'algorithm' as a string"):
            _resolve_algorithm_name_config(cfg)

    def test_invalid_algorithm_name_string_has_clear_error(self):
        cfg = OmegaConf.create({"algorithm_name": "MissingAlgorithm"})

        with pytest.raises(ValueError, match="Unknown algorithm 'MissingAlgorithm'"):
            _resolve_algorithm_name_config(cfg)

    def test_algorithm_name_and_algorithm_id_are_rejected_together(self):
        cfg = OmegaConf.create({
            "algorithm_name": "CNNMLP",
            "algorithm_id": "custom-algorithm-id",
        })

        with pytest.raises(
            ValueError, match="Both 'algorithm_name' and 'algorithm_id'"
        ):
            _resolve_algorithm_name_config(cfg)

    def test_complete_config_uses_training_name_for_output_dir(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("HOME", str(tmp_path))

        cfg = resolve_user_input_config(
            OmegaConf.create({
                "training_name": "named-training",
                "algorithm_id": "test-algorithm-id",
                "dataset_id": "test-dataset-id",
            })
        )

        assert cfg.local_output_dir == str(
            tmp_path / ".neuracore" / "training" / "runs" / "named-training"
        )

    def test_generated_run_name_stays_the_same_in_a_spawned_process(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.generate_name",
            Mock(side_effect=["first_name", "second_name"]),
        )
        _RESOLVED_TRAINING_RUN_NAMES.clear()
        cfg = resolve_user_input_config(
            OmegaConf.create({
                "algorithm_id": "test-algorithm-id",
                "dataset_id": "test-dataset-id",
            })
        )

        # A spawned process starts with no resolved names.
        _RESOLVED_TRAINING_RUN_NAMES.clear()

        assert cfg._resolved_training_name == "first-name"
        assert Path(cfg.local_output_dir).name == "first-name"

    def test_complete_config_populates_dataset_id_from_dataset_name(self, monkeypatch):
        dataset = Mock(id="resolved-dataset-id")
        mock_get_dataset = Mock(return_value=dataset)
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.nc.get_dataset", mock_get_dataset
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.get_algorithm",
            Mock(
                return_value={
                    "id": "test-algorithm-id",
                    "name": "TestAlgorithm",
                    "supported_input_data_types": [DataType.JOINT_POSITIONS],
                    "supported_output_data_types": [DataType.JOINT_TARGET_POSITIONS],
                }
            ),
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.get_algorithm_name",
            Mock(return_value="TestAlgorithm"),
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.validate_training_params",
            Mock(),
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.convert_cross_embodiment_description_names_to_ids",
            Mock(side_effect=lambda x: x),
        )

        cfg = resolve_to_complete_config(
            OmegaConf.create({
                "algorithm_id": "test-algorithm-id",
                "dataset_name": "test-dataset",
                "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
                "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            })
        )

        assert cfg.dataset_id == "resolved-dataset-id"
        mock_get_dataset.assert_called_once_with(name="test-dataset")

    def test_complete_config_populates_cross_embodiment_from_data_types(
        self, monkeypatch
    ):
        dataset = Mock(id="dataset-id")
        dataset.name = "test-dataset"
        dataset.robot_ids = ["robot-id-1"]
        dataset.get_full_embodiment_description.return_value = {
            DataType.JOINT_POSITIONS: {0: "joint_1", 1: "joint_2"},
            DataType.RGB_IMAGES: {0: "front"},
            DataType.JOINT_TARGET_POSITIONS: {0: "target_1"},
        }
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.get_algorithm",
            Mock(
                return_value={
                    "id": "test-algorithm-id",
                    "name": "TestAlgorithm",
                    "supported_input_data_types": [DataType.JOINT_POSITIONS],
                    "supported_output_data_types": [DataType.JOINT_TARGET_POSITIONS],
                }
            ),
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.get_algorithm_name",
            Mock(return_value="TestAlgorithm"),
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.validate_training_params",
            Mock(),
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.convert_cross_embodiment_description_names_to_ids",
            Mock(side_effect=lambda x: x),
        )

        cfg = resolve_to_complete_config(
            OmegaConf.create({
                "algorithm_id": "test-algorithm-id",
                "dataset_id": "dataset-id",
                "input_data_types": ["JOINT_POSITIONS", "RGB_IMAGES"],
                "output_data_types": ["JOINT_TARGET_POSITIONS"],
            }),
            dataset=dataset,
        )

        assert OmegaConf.to_container(cfg.input_cross_embodiment_description) == {
            "robot-id-1": {
                "JOINT_POSITIONS": {0: "joint_1", 1: "joint_2"},
                "RGB_IMAGES": {0: "front"},
            }
        }
        assert OmegaConf.to_container(cfg.output_cross_embodiment_description) == {
            "robot-id-1": {
                "JOINT_TARGET_POSITIONS": {0: "target_1"},
            }
        }


class TestRaiseOpenFileLimit:
    @pytest.fixture
    def resource_module(self):
        return pytest.importorskip("resource")

    @pytest.fixture
    def mock_setrlimit(self, resource_module):
        with patch.object(resource_module, "setrlimit") as mock:
            yield mock

    def test_raises_the_soft_limit_to_the_hard_limit(
        self, resource_module, mock_setrlimit
    ):
        """Raise the soft open file limit to the hard limit."""
        with patch.object(resource_module, "getrlimit", return_value=(1024, 65536)):
            _raise_open_file_limit()

        mock_setrlimit.assert_called_once_with(
            resource_module.RLIMIT_NOFILE, (65536, 65536)
        )

    def test_raises_the_soft_limit_to_the_default_when_the_hard_limit_is_unlimited(
        self, resource_module, mock_setrlimit
    ):
        """Raise the soft limit to the default when the hard limit is unlimited."""
        with patch.object(
            resource_module,
            "getrlimit",
            return_value=(256, resource_module.RLIM_INFINITY),
        ):
            _raise_open_file_limit()

        mock_setrlimit.assert_called_once_with(
            resource_module.RLIMIT_NOFILE,
            (DEFAULT_OPEN_FILE_LIMIT, resource_module.RLIM_INFINITY),
        )

    def test_keeps_going_when_the_limit_cannot_be_raised(
        self, resource_module, mock_setrlimit, caplog
    ):
        """Log a warning when the limit change is refused."""
        mock_setrlimit.side_effect = ValueError
        with (
            patch.object(resource_module, "getrlimit", return_value=(1024, 65536)),
            caplog.at_level(logging.WARNING, logger="neuracore.ml.train"),
        ):
            _raise_open_file_limit()

        assert "Could not raise the open file limit from 1024 to 65536" in caplog.text


class TestResolveRecordingCacheDir:
    def test_resolve_recording_cache_dir_uses_default_when_unset(self):
        cfg = OmegaConf.create({})
        assert _resolve_recording_cache_dir(cfg) == DEFAULT_RECORDING_CACHE_DIR

    def test_resolve_recording_cache_dir_uses_custom_path(self, tmp_path):
        custom_dir = tmp_path / "recordings"
        cfg = OmegaConf.create({"recording_cache_dir": str(custom_dir)})
        assert _resolve_recording_cache_dir(cfg) == custom_dir


class TestSerializeCrossEmbodimentDescription:
    def test_preserves_indexed_name_mappings(self):
        result = _serialize_cross_embodiment_description({
            "robot-id-1": {
                DataType.JOINT_POSITIONS: {
                    1: "joint_2",
                    0: "joint_1",
                },
            },
        })

        assert result == {
            "robot-id-1": {
                "JOINT_POSITIONS": {
                    0: "joint_1",
                    1: "joint_2",
                },
            },
        }


class TestResolveCrossEmbodimentDescription:
    def test_uses_explicit_cross_embodiment_description_when_provided(self):
        cfg = OmegaConf.create({
            "robot-1": {
                "JOINT_POSITIONS": {
                    0: "joint_1",
                },
            },
        })
        dataset = Mock()

        result = _resolve_cross_embodiment_description(
            cross_embodiment_description_cfg=cfg,
            data_types_cfg=["RGB_IMAGES"],
            dataset=dataset,
            field_name="input_cross_embodiment_description",
        )

        assert result == {
            "robot-1": {
                DataType.JOINT_POSITIONS: {
                    0: "joint_1",
                },
            },
        }
        dataset.get_full_embodiment_description.assert_not_called()

    def test_empty_cross_embodiment_description_falls_back_to_data_types(self):
        dataset = Mock()
        dataset.robot_ids = ["robot-1", "robot-2"]
        dataset.get_full_embodiment_description.side_effect = [
            {
                DataType.JOINT_POSITIONS: {
                    0: "joint_1",
                    1: "joint_2",
                },
                DataType.RGB_IMAGES: {
                    0: "front",
                },
            },
            {
                DataType.JOINT_POSITIONS: {
                    0: "joint_a",
                },
                DataType.RGB_IMAGES: {
                    0: "wrist",
                },
            },
        ]

        result = _resolve_cross_embodiment_description(
            cross_embodiment_description_cfg=OmegaConf.create({}),
            data_types_cfg=["JOINT_POSITIONS", "RGB_IMAGES"],
            dataset=dataset,
            field_name="input_cross_embodiment_description",
        )

        assert result == {
            "robot-1": {
                DataType.JOINT_POSITIONS: {
                    0: "joint_1",
                    1: "joint_2",
                },
                DataType.RGB_IMAGES: {
                    0: "front",
                },
            },
            "robot-2": {
                DataType.JOINT_POSITIONS: {
                    0: "joint_a",
                },
                DataType.RGB_IMAGES: {
                    0: "wrist",
                },
            },
        }


class TestMainInstallsAlgorithmRequirements:
    """Tests for installing algorithm dependencies at training start."""

    def test_main_installs_requirements_before_resolving_config(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            "neuracore.ml.train.install_packaged_algorithm_requirements",
            lambda target: calls.append(("install", target)),
        )

        def stop_after_recording(cfg):
            calls.append(("resolve", None))
            raise RuntimeError("stop")

        monkeypatch.setattr(
            "neuracore.ml.train.resolve_user_input_config", stop_after_recording
        )
        cfg = OmegaConf.create({"algorithm": {"_target_": "pkg.algo.Algo"}})

        with pytest.raises(RuntimeError, match="stop"):
            _main(cfg)

        assert calls == [("install", "pkg.algo.Algo"), ("resolve", None)]


class TestGetModelAndAlgorithmConfig:
    """Tests for get_model_and_algorithm_config function."""

    def test_get_model_and_algorithm_config_with_algorithm_config_dict(
        self, model_init_description, mock_model_class, monkeypatch
    ):
        cfg = OmegaConf.create({
            "algorithm": {
                "_target_": "tests.unit.ml.test_train.mock_model_class",
            },
        })

        mock_instantiate = Mock(return_value=mock_model_class(model_init_description))
        monkeypatch.setattr(
            "neuracore.ml.train.hydra.utils.instantiate", mock_instantiate
        )

        model, algorithm_config = get_model_and_algorithm_config(
            cfg, model_init_description
        )

        assert isinstance(model, NeuracoreModel)
        assert isinstance(algorithm_config, dict)
        mock_instantiate.assert_called_once()

    def test_get_model_and_algorithm_config_with_algorithm_id_and_params(
        self, model_init_description, mock_model_class, temp_output_dir, monkeypatch
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "local_output_dir": str(temp_output_dir),
            "algorithm_params": {"param1": "value1"},
        })

        mock_loader = Mock()
        mock_loader.load_model.return_value = mock_model_class
        mock_loader_class = Mock(return_value=mock_loader)
        monkeypatch.setattr("neuracore.ml.train.AlgorithmLoader", mock_loader_class)

        model, algorithm_config = get_model_and_algorithm_config(
            cfg, model_init_description
        )

        assert isinstance(model, NeuracoreModel)
        assert algorithm_config == {"param1": "value1"}
        mock_loader.load_model.assert_called_once()

    def test_get_model_and_algorithm_config_with_algorithm_id_no_params(
        self, model_init_description, mock_model_class, temp_output_dir, monkeypatch
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "local_output_dir": str(temp_output_dir),
            "algorithm_params": None,
        })

        mock_loader = Mock()
        mock_loader.load_model.return_value = mock_model_class
        mock_loader_class = Mock(return_value=mock_loader)
        monkeypatch.setattr("neuracore.ml.train.AlgorithmLoader", mock_loader_class)

        model, algorithm_config = get_model_and_algorithm_config(
            cfg, model_init_description
        )

        assert isinstance(model, NeuracoreModel)
        assert algorithm_config == {}

    def test_get_model_and_algorithm_config_raises_error_when_no_algorithm_or_id(
        self, model_init_description
    ):
        cfg = OmegaConf.create({
            "algorithm_id": None,
        })

        with pytest.raises(ValueError, match="Either 'algorithm' or 'algorithm_id'"):
            get_model_and_algorithm_config(cfg, model_init_description)

    def test_get_model_and_algorithm_config_prefers_algorithm_when_both_provided(
        self, model_init_description, mock_model_class, monkeypatch
    ):
        cfg = OmegaConf.create({
            "algorithm": {"_target_": "tests.unit.ml.test_train.mock_model_class"},
            "algorithm_id": "test-id",
        })

        mock_instantiate = Mock(return_value=mock_model_class(model_init_description))
        monkeypatch.setattr(
            "neuracore.ml.train.hydra.utils.instantiate", mock_instantiate
        )

        model, algorithm_config = get_model_and_algorithm_config(
            cfg, model_init_description
        )

        assert isinstance(model, NeuracoreModel)
        mock_instantiate.assert_called_once()

    def test_get_model_with_algorithm_config_removes_target(
        self, model_init_description, mock_model_class, monkeypatch
    ):
        cfg = OmegaConf.create({
            "algorithm": {
                "_target_": "tests.unit.ml.test_train.mock_model_class",
                "param1": "value1",
                "param2": "value2",
            },
        })

        mock_instantiate = Mock(return_value=mock_model_class(model_init_description))
        monkeypatch.setattr(
            "neuracore.ml.train.hydra.utils.instantiate", mock_instantiate
        )

        model, algorithm_config = get_model_and_algorithm_config(
            cfg, model_init_description
        )

        assert isinstance(model, NeuracoreModel)
        assert "_target_" not in algorithm_config
        assert algorithm_config == {"param1": "value1", "param2": "value2"}

    def test_merges_algorithm_params_for_packaged_algorithm(
        self, model_init_description, mock_model_class, monkeypatch
    ):
        cfg = OmegaConf.create({
            "algorithm": {
                "_target_": "tests.unit.ml.test_train.mock_model_class",
                "param1": "default",
                "param2": "value2",
            },
            "algorithm_params": {"param1": "override", "param3": "value3"},
        })

        mock_instantiate = Mock(return_value=mock_model_class(model_init_description))
        monkeypatch.setattr(
            "neuracore.ml.train.hydra.utils.instantiate", mock_instantiate
        )

        model, algorithm_config = get_model_and_algorithm_config(
            cfg, model_init_description
        )

        assert isinstance(model, NeuracoreModel)
        assert algorithm_config == {
            "param1": "override",
            "param2": "value2",
            "param3": "value3",
        }
        mock_instantiate.assert_called_once_with(
            cfg.algorithm,
            model_init_description=model_init_description,
            param1="override",
            param2="value2",
            param3="value3",
        )
        mock_instantiate.assert_called_once()


class TestDetermineOptimalBatchSize:
    """Tests for determine_optimal_batch_size function."""

    @pytest.mark.skipif(SKIP_TEST, reason="Skipping test in CI environment")
    def test_determine_optimal_batch_size_on_gpu_returns_optimal_size(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_get_device = Mock(return_value=torch.device("cuda:0"))
        mock_find_optimal = Mock(return_value=16)
        mock_get_model_config = Mock(
            return_value=(mock_model_class(model_init_description), {})
        )

        monkeypatch.setattr("neuracore.ml.train.get_default_device", mock_get_device)
        monkeypatch.setattr(
            "neuracore.ml.train.find_optimal_batch_size", mock_find_optimal
        )
        monkeypatch.setattr(
            "neuracore.ml.train.get_model_and_algorithm_config", mock_get_model_config
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)

        result = determine_optimal_batch_size(
            mock_cfg_batch_size,
            mock_dataset,
            mock_cfg_batch_size.input_cross_embodiment_description,
            mock_cfg_batch_size.output_cross_embodiment_description,
        )

        assert result == 16
        mock_find_optimal.assert_called_once()
        # kwargs = mock_find_optimal.call_args.kwargs
        # assert set(kwargs.keys()) == {"cfg", "model", "dataset", "device"}

    def test_determine_optimal_batch_size_raises_error_when_no_gpu(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        monkeypatch,
    ):
        mock_get_device = Mock(return_value=torch.device("cpu"))
        monkeypatch.setattr("neuracore.ml.train.get_default_device", mock_get_device)
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)

        with pytest.raises(ValueError, match="Autotuning is only supported on GPUs"):
            determine_optimal_batch_size(
                mock_cfg_batch_size,
                mock_dataset,
                mock_cfg_batch_size.input_cross_embodiment_description,
                mock_cfg_batch_size.output_cross_embodiment_description,
            )

    @pytest.mark.skipif(SKIP_TEST, reason="Skipping test in CI environment")
    def test_determine_optimal_batch_size_with_explicit_device(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_find_optimal = Mock(return_value=8)
        mock_get_model_config = Mock(
            return_value=(mock_model_class(model_init_description), {})
        )

        monkeypatch.setattr(
            "neuracore.ml.train.find_optimal_batch_size", mock_find_optimal
        )
        monkeypatch.setattr(
            "neuracore.ml.train.get_model_and_algorithm_config", mock_get_model_config
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)

        device = torch.device("cuda:0")
        result = determine_optimal_batch_size(
            mock_cfg_batch_size,
            mock_dataset,
            mock_cfg_batch_size.input_cross_embodiment_description,
            mock_cfg_batch_size.output_cross_embodiment_description,
            device=device,
        )

        assert result == 8
        mock_find_optimal.assert_called_once()
        assert mock_find_optimal.call_args.kwargs["device"] is device

    @pytest.mark.skipif(SKIP_TEST, reason="Skipping test in CI environment")
    def test_determine_optimal_batch_size_calls_gc_and_cuda_cleanup(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_get_device = Mock(return_value=torch.device("cuda:0"))
        mock_find_optimal = Mock(return_value=16)
        mock_get_model_config = Mock(
            return_value=(mock_model_class(model_init_description), {})
        )

        cleanup_called = {"gc_collect": False, "cuda_empty_cache": False}

        original_gc_collect = gc.collect
        original_cuda_empty_cache = torch.cuda.empty_cache

        def mock_gc_collect():
            cleanup_called["gc_collect"] = True
            return original_gc_collect()

        def mock_cuda_empty_cache():
            cleanup_called["cuda_empty_cache"] = True
            return original_cuda_empty_cache()

        monkeypatch.setattr("neuracore.ml.train.get_default_device", mock_get_device)
        monkeypatch.setattr(
            "neuracore.ml.train.find_optimal_batch_size", mock_find_optimal
        )
        monkeypatch.setattr(
            "neuracore.ml.train.get_model_and_algorithm_config", mock_get_model_config
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("gc.collect", mock_gc_collect)
        monkeypatch.setattr("torch.cuda.empty_cache", mock_cuda_empty_cache)

        result = determine_optimal_batch_size(
            mock_cfg_batch_size,
            mock_dataset,
            mock_cfg_batch_size.input_cross_embodiment_description,
            mock_cfg_batch_size.output_cross_embodiment_description,
        )

        assert result == 16
        assert cleanup_called["gc_collect"]
        assert cleanup_called["cuda_empty_cache"]

    @pytest.mark.skipif(SKIP_TEST, reason="Skipping test in CI environment")
    def test_determine_optimal_batch_size_uses_default_device_when_none_provided(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_get_device = Mock(return_value=torch.device("cuda:0"))
        mock_find_optimal = Mock(return_value=16)
        mock_get_model_config = Mock(
            return_value=(mock_model_class(model_init_description), {})
        )

        monkeypatch.setattr("neuracore.ml.train.get_default_device", mock_get_device)
        monkeypatch.setattr(
            "neuracore.ml.train.find_optimal_batch_size", mock_find_optimal
        )
        monkeypatch.setattr(
            "neuracore.ml.train.get_model_and_algorithm_config", mock_get_model_config
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)

        result = determine_optimal_batch_size(
            mock_cfg_batch_size,
            mock_dataset,
            mock_cfg_batch_size.input_cross_embodiment_description,
            mock_cfg_batch_size.output_cross_embodiment_description,
        )

        assert result == 16
        mock_get_device.assert_called_once()
        mock_find_optimal.assert_called_once()

    def test_determine_optimal_batch_size_raises_error_when_cpu_device_provided(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        monkeypatch,
    ):
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)

        device = torch.device("cpu")
        with pytest.raises(ValueError, match="Autotuning is only supported on GPUs"):
            determine_optimal_batch_size(
                mock_cfg_batch_size,
                mock_dataset,
                mock_cfg_batch_size.input_cross_embodiment_description,
                mock_cfg_batch_size.output_cross_embodiment_description,
                device=device,
            )


class TestAssertValidBatchSize:
    """Tests for assert_valid_batch_size function."""

    @pytest.mark.skipif(SKIP_TEST, reason="Skipping test in CI environment")
    def test_assert_valid_batch_size_returns_none_when_check_passes(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_get_device = Mock(return_value=torch.device("cuda:0"))
        mock_is_valid = Mock(return_value=True)
        mock_get_model_config = Mock(
            return_value=(mock_model_class(model_init_description), {})
        )

        monkeypatch.setattr("neuracore.ml.train.get_default_device", mock_get_device)
        monkeypatch.setattr("neuracore.ml.train.is_valid_batch_size", mock_is_valid)
        monkeypatch.setattr(
            "neuracore.ml.train.get_model_and_algorithm_config", mock_get_model_config
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)

        result = assert_valid_batch_size(
            batch_size=8,
            cfg=mock_cfg_batch_size,
            dataset=mock_dataset,
            input_cross_embodiment_description=(
                mock_cfg_batch_size.input_cross_embodiment_description
            ),
            output_cross_embodiment_description=(
                mock_cfg_batch_size.output_cross_embodiment_description
            ),
        )

        assert result is None
        mock_is_valid.assert_called_once()
        kwargs = mock_is_valid.call_args.kwargs
        assert kwargs["batch_size"] == 8
        assert kwargs["cfg"] is mock_cfg_batch_size

    @pytest.mark.skipif(SKIP_TEST, reason="Skipping test in CI environment")
    def test_assert_valid_batch_size_raises_when_check_fails(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_get_device = Mock(return_value=torch.device("cuda:0"))
        mock_is_valid = Mock(return_value=False)
        mock_get_model_config = Mock(
            return_value=(mock_model_class(model_init_description), {})
        )

        monkeypatch.setattr("neuracore.ml.train.get_default_device", mock_get_device)
        monkeypatch.setattr("neuracore.ml.train.is_valid_batch_size", mock_is_valid)
        monkeypatch.setattr(
            "neuracore.ml.train.get_model_and_algorithm_config", mock_get_model_config
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)

        with pytest.raises(ValueError, match="Batch size 64 is not valid"):
            assert_valid_batch_size(
                batch_size=64,
                cfg=mock_cfg_batch_size,
                dataset=mock_dataset,
                input_cross_embodiment_description=(
                    mock_cfg_batch_size.input_cross_embodiment_description
                ),
                output_cross_embodiment_description=(
                    mock_cfg_batch_size.output_cross_embodiment_description
                ),
            )

        mock_is_valid.assert_called_once()

    def test_assert_valid_batch_size_skips_check_on_cpu(
        self, mock_cfg_batch_size, mock_dataset, monkeypatch
    ):
        """On CPU the memory check must be skipped without raising."""
        mock_is_valid = Mock()
        monkeypatch.setattr("neuracore.ml.train.is_valid_batch_size", mock_is_valid)
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)

        result = assert_valid_batch_size(
            batch_size=8,
            cfg=mock_cfg_batch_size,
            dataset=mock_dataset,
            input_cross_embodiment_description=(
                mock_cfg_batch_size.input_cross_embodiment_description
            ),
            output_cross_embodiment_description=(
                mock_cfg_batch_size.output_cross_embodiment_description
            ),
        )

        assert result is None
        mock_is_valid.assert_not_called()

    def test_assert_valid_batch_size_skips_check_when_cpu_device_provided(
        self, mock_cfg_batch_size, mock_dataset, monkeypatch
    ):
        """Explicit CPU device should also skip the memory check."""
        mock_is_valid = Mock()
        monkeypatch.setattr("neuracore.ml.train.is_valid_batch_size", mock_is_valid)
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)

        result = assert_valid_batch_size(
            batch_size=8,
            cfg=mock_cfg_batch_size,
            dataset=mock_dataset,
            input_cross_embodiment_description=(
                mock_cfg_batch_size.input_cross_embodiment_description
            ),
            output_cross_embodiment_description=(
                mock_cfg_batch_size.output_cross_embodiment_description
            ),
            device=torch.device("cpu"),
        )

        assert result is None
        mock_is_valid.assert_not_called()

    @pytest.mark.skipif(SKIP_TEST, reason="Skipping test in CI environment")
    def test_assert_valid_batch_size_cleans_up_on_success_and_failure(
        self,
        mock_cfg_batch_size,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        """Cleanup must run both when validation succeeds and when it fails."""
        mock_get_device = Mock(return_value=torch.device("cuda:0"))
        mock_is_valid = Mock()
        mock_get_model_config = Mock(
            return_value=(mock_model_class(model_init_description), {})
        )

        cleanup_call_counts = {"gc_collect": 0, "cuda_empty_cache": 0}

        original_gc_collect = gc.collect
        original_cuda_empty_cache = torch.cuda.empty_cache

        def mock_gc_collect():
            cleanup_call_counts["gc_collect"] += 1
            return original_gc_collect()

        def mock_cuda_empty_cache():
            cleanup_call_counts["cuda_empty_cache"] += 1
            return original_cuda_empty_cache()

        monkeypatch.setattr("neuracore.ml.train.get_default_device", mock_get_device)
        monkeypatch.setattr("neuracore.ml.train.is_valid_batch_size", mock_is_valid)
        monkeypatch.setattr(
            "neuracore.ml.train.get_model_and_algorithm_config", mock_get_model_config
        )
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("gc.collect", mock_gc_collect)
        monkeypatch.setattr("torch.cuda.empty_cache", mock_cuda_empty_cache)

        # Success path: is_valid_batch_size returns True, no raise, cleanup.
        mock_is_valid.return_value = True
        assert_valid_batch_size(
            batch_size=8,
            cfg=mock_cfg_batch_size,
            dataset=mock_dataset,
            input_cross_embodiment_description=(
                mock_cfg_batch_size.input_cross_embodiment_description
            ),
            output_cross_embodiment_description=(
                mock_cfg_batch_size.output_cross_embodiment_description
            ),
        )

        assert cleanup_call_counts["gc_collect"] == 1
        assert cleanup_call_counts["cuda_empty_cache"] == 1

        # Failure path: is_valid_batch_size returns False, ValueError is raised,
        # cleanup must run a second time before the exception propagates.
        mock_is_valid.return_value = False
        with pytest.raises(ValueError, match="is not valid"):
            assert_valid_batch_size(
                batch_size=16,
                cfg=mock_cfg_batch_size,
                dataset=mock_dataset,
                input_cross_embodiment_description=(
                    mock_cfg_batch_size.input_cross_embodiment_description
                ),
                output_cross_embodiment_description=(
                    mock_cfg_batch_size.output_cross_embodiment_description
                ),
            )

        assert cleanup_call_counts["gc_collect"] == 2
        assert cleanup_call_counts["cuda_empty_cache"] == 2


class TestRunTraining:
    """Tests for run_training function."""

    def test_run_training_on_single_gpu_without_distributed_setup(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        setup.mock_trainer_class.assert_called_once()
        # Without resume_checkpoint_path, training starts at epoch 0
        setup.mock_trainer.train.assert_called_once_with(start_epoch=0)
        setup.mock_setup.assert_not_called()
        setup.mock_cleanup.assert_not_called()

    def test_run_training_uses_cloud_logger_when_training_id_provided(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.training_id = "test-training-id"
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            use_cloud_logger=True,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        setup.mock_cloud_logger.assert_called_once_with(training_id="test-training-id")
        setup.mock_trainer.train.assert_called_once()

    def test_run_training_reports_a_local_run_from_rank_zero(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch, model_init_description, mock_model_class
        )
        setup.setup_mocks()
        client = Mock()

        setup.call_run_training(mock_cfg_training, mock_dataset, client)

        setup.mock_local_run_logger.assert_called_once_with(
            Path(mock_cfg_training.local_output_dir) / "tensorboard", client
        )
        training_logger = setup.mock_trainer_class.call_args.kwargs["training_logger"]
        assert training_logger is setup.mock_local_run_logger.return_value

    def test_run_training_ends_the_run_when_a_step_before_training_fails(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch, model_init_description, mock_model_class
        )
        setup.setup_mocks()
        model_error = TypeError("unexpected keyword argument")
        setup.mock_get_model_config.side_effect = model_error

        with pytest.raises(TypeError):
            setup.call_run_training(mock_cfg_training, mock_dataset, Mock())

        run_logger = setup.mock_local_run_logger.return_value
        run_logger.end_training.assert_called_once_with(model_error)

    def test_run_training_trains_unreported_with_no_local_run(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch, model_init_description, mock_model_class
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        training_logger = setup.mock_trainer_class.call_args.kwargs["training_logger"]
        assert training_logger is setup.mock_tensorboard_logger.return_value
        setup.mock_trainer.train.assert_called_once()

    def test_run_training_reports_nothing_from_other_ranks(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=2,
            rank=1,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset, Mock())

        setup.mock_local_run_logger.assert_not_called()
        training_logger = setup.mock_trainer_class.call_args.kwargs["training_logger"]
        assert training_logger is setup.mock_tensorboard_logger.return_value

    def test_run_training_resumes_from_checkpoint_with_correct_epoch(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.resume_checkpoint_path = "/path/to/checkpoint.pth"
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            checkpoint_epoch=5,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        setup.mock_trainer.load_checkpoint.assert_called_once_with(
            "/path/to/checkpoint.pth"
        )
        setup.mock_trainer.train.assert_called_once_with(start_epoch=6)

    def test_run_training_resumes_on_every_rank_when_checkpoint_loads(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.resume_checkpoint_path = "/path/to/checkpoint.pth"
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=2,
            rank=0,
            checkpoint_epoch=5,
        )
        synced_failures: list[bool] = []

        def record_failure(local_failed: bool) -> bool:
            synced_failures.append(local_failed)
            return False

        setup.setup_mocks()
        setup.mock_trainer._any_rank_failed.side_effect = record_failure

        setup.call_run_training(mock_cfg_training, mock_dataset)

        assert synced_failures == [False]
        setup.mock_trainer.train.assert_called_once_with(start_epoch=6)
        setup.mock_cleanup.assert_called_once()

    def test_run_training_starts_at_epoch_one_when_checkpoint_has_no_epoch_key(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.resume_checkpoint_path = "/path/to/checkpoint.pth"
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.mock_trainer.load_checkpoint.return_value = {}  # No epoch key
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        setup.mock_trainer.train.assert_called_once_with(start_epoch=1)

    def test_run_training_aborts_when_checkpoint_load_fails(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.resume_checkpoint_path = "/path/to/checkpoint.pth"
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.mock_trainer.load_checkpoint.side_effect = FileNotFoundError(
            "Checkpoint not found"
        )
        setup.setup_mocks()

        with pytest.raises(RuntimeError, match="checkpoint.pth") as exc_info:
            setup.call_run_training(mock_cfg_training, mock_dataset)

        assert isinstance(exc_info.value.__cause__, FileNotFoundError)
        setup.mock_trainer.load_checkpoint.assert_called_once_with(
            "/path/to/checkpoint.pth"
        )
        setup.mock_trainer.train.assert_not_called()

    def test_run_training_aborts_all_ranks_when_checkpoint_load_fails(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.resume_checkpoint_path = "/path/to/checkpoint.pth"
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=2,
            rank=1,
        )
        setup.mock_trainer.load_checkpoint.side_effect = EOFError("Ran out of input")
        synced_failures: list[bool] = []

        def record_failure(local_failed: bool) -> bool:
            synced_failures.append(local_failed)
            return True

        setup.setup_mocks()
        setup.mock_trainer._any_rank_failed.side_effect = record_failure

        with pytest.raises(RuntimeError, match="checkpoint.pth") as exc_info:
            setup.call_run_training(mock_cfg_training, mock_dataset)

        assert isinstance(exc_info.value.__cause__, EOFError)
        assert synced_failures == [True]
        setup.mock_trainer.train.assert_not_called()
        setup.mock_cleanup.assert_called_once()

    def test_run_training_aborts_when_another_rank_fails_to_load_checkpoint(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.resume_checkpoint_path = "/path/to/checkpoint.pth"
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=2,
            rank=0,
            checkpoint_epoch=5,
        )

        def peer_failed(local_failed: bool) -> bool:
            assert local_failed is False
            return True

        setup.setup_mocks()
        setup.mock_trainer._any_rank_failed.side_effect = peer_failed

        with pytest.raises(RuntimeError, match="checkpoint.pth") as exc_info:
            setup.call_run_training(mock_cfg_training, mock_dataset)

        assert exc_info.value.__cause__ is not None
        assert "Another rank failed" in str(exc_info.value.__cause__)
        setup.mock_trainer.train.assert_not_called()
        setup.mock_cleanup.assert_called_once()

    def test_run_training_sets_up_distributed_training_when_world_size_greater_than_one(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=2,
            rank=1,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        setup.mock_setup.assert_called_once_with(setup.rank, setup.world_size)
        setup.mock_cleanup.assert_called_once()
        setup.mock_login.assert_called_once()

    def test_run_training_propagates_exception_single_gpu(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=1,  # Single GPU, so cleanup shouldn't be called
        )
        setup.mock_trainer.train.side_effect = RuntimeError("Training failed")
        setup.setup_mocks()

        with pytest.raises(RuntimeError, match="Training failed"):
            setup.call_run_training(mock_cfg_training, mock_dataset)

        setup.mock_cleanup.assert_not_called()

    def test_run_training_cleans_up_on_exception_in_distributed_mode(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=2,
            rank=1,
        )
        setup.mock_trainer.train.side_effect = RuntimeError("Training failed")
        setup.setup_mocks()

        with pytest.raises(RuntimeError, match="Training failed"):
            setup.call_run_training(mock_cfg_training, mock_dataset)

        setup.mock_cleanup.assert_called_once()

    def test_run_training_creates_data_loaders_with_specified_workers(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.num_train_workers = 4
        mock_cfg_training.num_val_workers = 2
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        setup.mock_trainer_class.assert_called_once()
        call_kwargs = setup.mock_trainer_class.call_args[1]
        train_loader = call_kwargs["train_loader"]
        val_loader = call_kwargs["val_loader"]

        # Verify DataLoaders have correct number of workers
        assert train_loader.num_workers == 4
        assert val_loader.num_workers == 2
        # Verify datasets are set
        assert train_loader.dataset is not None
        assert val_loader.dataset is not None
        setup.mock_trainer.train.assert_called_once()

    def test_run_training_creates_distributed_sampler_when_world_size_greater_than_one(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        from torch.utils.data import DistributedSampler

        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=2,
            rank=1,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        # Verify DistributedTrainer was called with DataLoaders
        assert setup.mock_trainer_class.called
        call_kwargs = setup.mock_trainer_class.call_args[1]
        train_loader = call_kwargs["train_loader"]
        val_loader = call_kwargs["val_loader"]

        # Verify DistributedSampler is used
        assert isinstance(train_loader.sampler, DistributedSampler)
        assert isinstance(val_loader.sampler, DistributedSampler)
        assert train_loader.sampler.rank == 1
        assert train_loader.sampler.num_replicas == 2
        assert train_loader.batch_size == setup.batch_size
        assert val_loader.batch_size == setup.batch_size

    def test_run_training_creates_regular_dataloader_when_world_size_is_one(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        from torch.utils.data import RandomSampler, SequentialSampler

        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=1,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        # Verify DistributedTrainer was called with DataLoaders
        assert setup.mock_trainer_class.called
        call_kwargs = setup.mock_trainer_class.call_args[1]
        train_loader = call_kwargs["train_loader"]
        val_loader = call_kwargs["val_loader"]

        # When shuffle=True, PyTorch uses RandomSampler internally
        # When shuffle=False, PyTorch uses SequentialSampler internally
        assert isinstance(train_loader.sampler, RandomSampler)
        assert isinstance(val_loader.sampler, SequentialSampler)
        assert train_loader.batch_size == setup.batch_size
        assert val_loader.batch_size == setup.batch_size

    @pytest.mark.parametrize("world_size", [1, 2])
    @pytest.mark.parametrize(
        ("num_train_workers", "num_val_workers", "train_method", "val_method"),
        [(2, 0, "spawn", None), (0, 2, None, "spawn")],
    )
    def test_run_training_dataloader_worker_start_method(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
        world_size,
        num_train_workers,
        num_val_workers,
        train_method,
        val_method,
    ):
        mock_cfg_training.num_train_workers = num_train_workers
        mock_cfg_training.num_val_workers = num_val_workers
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
            world_size=world_size,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        call_kwargs = setup.mock_trainer_class.call_args[1]
        for loader_key, expected in (
            ("train_loader", train_method),
            ("val_loader", val_method),
        ):
            context = call_kwargs[loader_key].multiprocessing_context
            assert (context.get_start_method() if context else None) == expected

    def test_run_training_creates_training_storage_handler_with_correct_params(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.training_id = "test-training-id"
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        # Verify TrainingStorageHandler was instantiated correctly
        setup.mock_storage_handler.assert_called_once()
        call_kwargs = setup.mock_storage_handler.call_args[1]
        assert call_kwargs["local_dir"] == mock_cfg_training.local_output_dir
        assert call_kwargs["training_job_id"] == "test-training-id"
        # Verify algorithm_config is passed (empty dict when no custom params)
        assert "algorithm_config" in call_kwargs
        assert isinstance(call_kwargs["algorithm_config"], dict)

    def test_run_training_logs_model_parameter_count(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        # Create a mock logger that will be returned by logging.getLogger
        mock_logger = Mock()
        mock_logger.info = Mock()

        # Mock logging.getLogger to return our mock logger
        # This is necessary because run_training creates its own logger instance
        original_get_logger = logging.getLogger

        def mock_get_logger(name=None):
            if name == "neuracore.ml.train":
                return mock_logger
            return original_get_logger(name)

        monkeypatch.setattr("logging.getLogger", mock_get_logger)

        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        # Verify logger.info was called with parameter count message
        info_calls = [str(call) for call in mock_logger.info.call_args_list]
        parameter_log_calls = [
            call for call in info_calls if "parameters" in str(call).lower()
        ]
        assert len(parameter_log_calls) > 0

    def test_run_training_uses_split_train_val_with_seed(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        mock_cfg_training.seed = 42
        mock_cfg_training.validation_split = 0.2
        mock_dataset.__len__ = Mock(return_value=100)

        # Create mock datasets for split_train_val_datasets to return
        # Use unsafe=True to allow setting __len__
        mock_train_dataset = Mock(unsafe=True)
        mock_train_dataset.__len__ = Mock(return_value=80)
        mock_val_dataset = Mock(unsafe=True)
        mock_val_dataset.__len__ = Mock(return_value=20)

        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.setup_mocks()

        def mock_split_side_effect(dataset, validation_split, seed, **kwargs):
            return (mock_train_dataset, mock_val_dataset, None)

        mock_split = Mock(side_effect=mock_split_side_effect)
        monkeypatch.setattr("neuracore.ml.train.split_train_val_datasets", mock_split)

        setup.call_run_training(mock_cfg_training, mock_dataset)

        assert mock_split.called
        call_kwargs = mock_split.call_args.kwargs
        assert call_kwargs["validation_split"] == mock_cfg_training.validation_split
        assert call_kwargs["seed"] == mock_cfg_training.seed

    def test_run_training_raises_when_train_or_val_split_is_empty(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.setup_mocks()

        mock_split = Mock(
            side_effect=ValueError(
                "Need at least 2 recordings to hold out a validation episode."
            )
        )
        monkeypatch.setattr("neuracore.ml.train.split_train_val_datasets", mock_split)

        with pytest.raises(ValueError, match="Need at least 2 recordings"):
            setup.call_run_training(mock_cfg_training, mock_dataset)

        mock_split.assert_called_once()
        setup.mock_trainer_class.assert_not_called()

    def test_autotune_and_training_use_same_dataloader_worker_counts(
        self,
        mock_cfg_training,
        mock_dataset,
        model_init_description,
        mock_model_class,
        monkeypatch,
    ):
        """Autotuning and run_training both use min(cfg.*_workers, cpu_count())."""
        train_workers_cfg = 5
        val_workers_cfg = 3
        mock_cfg_training.num_train_workers = train_workers_cfg
        mock_cfg_training.num_val_workers = val_workers_cfg

        def fixed_cpu_count() -> int:
            return 100

        monkeypatch.setattr("neuracore.ml.train.cpu_count", fixed_cpu_count)
        monkeypatch.setattr(
            "neuracore.ml.trainers.batch_autotuner.cpu_count",
            fixed_cpu_count,
        )

        mock_sync_ds = Mock(spec=PytorchSynchronizedDataset)
        mock_sync_ds.__len__ = Mock(return_value=100)
        mock_sync_ds.collate_fn = lambda x: x

        device = torch.device("cuda:0")
        autotune_model = mock_model_class(model_init_description)

        def fake_split_autotune(dataset, validation_split, seed, **kwargs):
            n = len(dataset)
            train_size = int((1 - validation_split) * n)
            val_size = n - train_size
            return (
                torch.utils.data.TensorDataset(torch.zeros(train_size, 1)),
                torch.utils.data.TensorDataset(torch.zeros(val_size, 1)),
                None,
            )

        mock_autotuner_instance = MagicMock()
        mock_autotuner_instance.estimate_optimal_batch_size.return_value = 4
        mock_autotuner_instance.chosen_peak_reserved_bytes = 0
        mock_autotuner_instance.chosen_total_bytes = 0

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch.object(autotune_model, "to", return_value=autotune_model),
            patch(
                "neuracore.ml.trainers.batch_autotuner.resolve_input_output_preprocessing",
                return_value=({}, {}),
            ),
            patch(
                "neuracore.ml.trainers.batch_autotuner.split_train_val_datasets",
                side_effect=fake_split_autotune,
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
            find_optimal_batch_size(
                mock_cfg_training,
                autotune_model,
                mock_sync_ds,
                device,
            )

        autotune_kwargs = mock_autotuner_cls.call_args.kwargs
        autotune_train_w = autotune_kwargs["train_dataloader_kwargs"]["num_workers"]
        assert autotune_train_w == train_workers_cfg

        dataloader_num_workers: list[int | None] = []

        def tracking_dataloader(*args, **kwargs):
            dataloader_num_workers.append(kwargs.get("num_workers"))
            return MagicMock()

        mock_dataset.__len__ = Mock(return_value=100)
        mock_train_dataset = Mock(unsafe=True)
        mock_train_dataset.__len__ = Mock(return_value=80)
        mock_val_dataset = Mock(unsafe=True)
        mock_val_dataset.__len__ = Mock(return_value=20)

        def mock_split_train(dataset, validation_split, seed, **kwargs):
            return (mock_train_dataset, mock_val_dataset, None)

        monkeypatch.setattr("neuracore.ml.train.DataLoader", tracking_dataloader)
        monkeypatch.setattr(
            "neuracore.ml.train.split_train_val_datasets",
            Mock(side_effect=mock_split_train),
        )

        setup = RunTrainingTestSetup(
            monkeypatch,
            model_init_description,
            mock_model_class,
        )
        setup.setup_mocks()

        setup.call_run_training(mock_cfg_training, mock_dataset)

        assert dataloader_num_workers == [train_workers_cfg, val_workers_cfg]
        assert autotune_train_w == dataloader_num_workers[0]


class TestMain:
    """Tests for main function."""

    @pytest.mark.parametrize(
        "cfg_updates,expected_error_match",
        [
            (
                {"algorithm": {"_target_": "test"}, "algorithm_id": "test-id"},
                "Both 'algorithm' and 'algorithm_id' are provided",
            ),
            (
                {"algorithm_id": None},
                "Neither 'algorithm' nor 'algorithm_id' is provided",
            ),
            (
                {
                    "algorithm_id": "test-algorithm-id",
                    "dataset_id": None,
                    "dataset_name": None,
                },
                "Either 'dataset_id' or 'dataset_name' must be provided",
            ),
            (
                {
                    "algorithm_id": "test-algorithm-id",
                    "dataset_id": "test-dataset-id",
                    "dataset_name": "test-dataset-name",
                },
                "Both 'dataset_id' and 'dataset_name' are provided",
            ),
        ],
    )
    def test_main_raises_validation_errors_for_invalid_configurations(
        self, monkeypatch, cfg_updates, expected_error_match
    ):
        base_cfg = {
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "local_output_dir": "/tmp/test",
            "batch_size": 8,
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        }
        base_cfg.update(cfg_updates)
        cfg = OmegaConf.create(base_cfg)

        monkeypatch.setattr("neuracore.ml.train.logger.info", Mock())

        with pytest.raises(ValueError, match=expected_error_match):
            main(cfg)

    def test_main_loads_dataset_by_name_when_dataset_name_provided(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": None,
            "dataset_name": "test-dataset-name",
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks(include_set_organization=True)

        main(cfg)

        setup.mock_get_dataset.assert_called_once_with(name="test-dataset-name")
        setup.mock_set_organization.assert_not_called()

    def test_main_sets_organization_when_org_id_provided(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": "test-org-id",
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks(include_set_organization=True)

        main(cfg)

        setup.mock_set_organization.assert_called_once_with("test-org-id")
        setup.mock_get_dataset.assert_called_once_with(id="test-dataset-id")

    def test_main_uses_algorithm_config_when_algorithm_provided_instead_of_algorithm_id(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm": {
                "_target_": "tests.unit.ml.test_train.LocalValidationAlgorithm",
            },
            "algorithm_id": None,
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        main(cfg)

        setup.mock_storage_handler_class.assert_not_called()


class TestResolveAlgorithmNameAndSupportedDataTypes:
    """Tests for _resolve_algorithm_name_and_supported_data_types helper."""

    def test_uses_algorithm_id_path_and_resolves_supported_types(self, monkeypatch):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "algorithm": None,
        })
        algorithms_jsons = [{"id": "test-algorithm-id", "name": "TestAlgorithm"}]
        expected_input_types = {DataType.JOINT_POSITIONS}
        expected_output_types = {DataType.JOINT_TARGET_POSITIONS}

        mock_get_algorithm_name = Mock(return_value="ResolvedAlgorithmName")
        mock_get_data_types = Mock(
            return_value=(expected_input_types, expected_output_types)
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.get_algorithm_name",
            mock_get_algorithm_name,
        )
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config._get_data_types_for_algorithms",
            mock_get_data_types,
        )

        (
            algorithm_name,
            supported_input_data_types,
            supported_output_data_types,
        ) = _resolve_algorithm_name_and_supported_data_types(cfg, algorithms_jsons)

        assert algorithm_name == "ResolvedAlgorithmName"
        assert supported_input_data_types == expected_input_types
        assert supported_output_data_types == expected_output_types
        mock_get_algorithm_name.assert_called_once_with(
            algorithm_id=cfg.algorithm_id,
            algorithm_jsons=algorithms_jsons,
        )
        mock_get_data_types.assert_called_once_with(
            algorithm_name="ResolvedAlgorithmName",
            algorithm_jsons=algorithms_jsons,
        )

    def test_uses_local_algorithm_contract_when_no_algorithm_id(self, monkeypatch):
        cfg = OmegaConf.create({
            "algorithm": {
                "_target_": "tests.unit.ml.test_train.LocalValidationAlgorithm",
            },
            "algorithm_id": None,
        })
        algorithms_jsons: list[dict] = []

        # Ensure hydra.utils.get_object returns our local validation class.
        monkeypatch.setattr(
            "neuracore.ml.utils.training_config.hydra.utils.get_object",
            lambda target: LocalValidationAlgorithm,
        )

        (
            algorithm_name,
            supported_input_data_types,
            supported_output_data_types,
        ) = _resolve_algorithm_name_and_supported_data_types(cfg, algorithms_jsons)

        assert algorithm_name == "LocalValidationAlgorithm"
        assert supported_input_data_types == {DataType.JOINT_POSITIONS}
        assert supported_output_data_types == {DataType.JOINT_TARGET_POSITIONS}

    def test_main_uses_local_algorithm_contract_when_not_in_cloud_registry(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm": {
                "_target_": "tests.unit.ml.test_train.LocalValidationAlgorithm",
            },
            "algorithm_id": None,
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()
        setup.mock_get_algorithms.return_value = []

        main(cfg)

        call = setup.mock_validate_training_params.call_args
        kwargs = call.kwargs
        assert kwargs["supported_input_data_types"] == {DataType.JOINT_POSITIONS}
        assert kwargs["supported_output_data_types"] == {
            DataType.JOINT_TARGET_POSITIONS
        }

    def test_main_uses_default_device_when_device_is_none(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks(include_get_default_device=True)

        main(cfg)

        setup.mock_get_default_device.assert_called_once()
        assert setup.mock_run_training.call_args[0][-1] == torch.device("cuda:0")

    def test_main_uses_explicit_device_when_device_is_provided(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": "cuda:1",
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks(include_get_default_device=True)

        main(cfg)

        # get_default_device should NOT be called when device is explicitly provided
        setup.mock_get_default_device.assert_not_called()
        # Verify the explicit device is passed to run_training
        assert setup.mock_run_training.call_args[0][-1] == torch.device("cuda:1")

    def test_main_uses_provided_batch_size_when_not_auto(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 16,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks(include_determine_optimal_batch_size=True)

        main(cfg)

        setup.mock_determine_optimal_batch_size.assert_not_called()
        setup.mock_assert_valid_batch_size.assert_called_once()
        assert setup.mock_assert_valid_batch_size.call_args.kwargs["batch_size"] == 16
        assert setup.mock_run_training.call_args[0][3] == 16

    def test_main_propagates_invalid_batch_size_error(
        self, monkeypatch, temp_output_dir
    ):
        """If assert_valid_batch_size raises ValueError, _main propagates it."""
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 64,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()
        setup.mock_assert_valid_batch_size.side_effect = ValueError(
            "Batch size 64 is not valid."
        )

        with pytest.raises(ValueError, match="Batch size 64 is not valid"):
            main(cfg)

        setup.mock_run_training.assert_not_called()

    def test_main_loads_algorithm_by_id_when_algorithm_not_in_cfg_but_algorithm_id_provided(  # noqa: E501
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        main(cfg)

        # Verify AlgorithmStorageHandler was called to download the algorithm
        setup.mock_storage_handler_class.assert_called_once_with(
            algorithm_id="test-algorithm-id"
        )
        expected_extract_dir = Path(temp_output_dir) / "algorithm"
        setup.mock_storage_handler.download_algorithm.assert_called_once_with(
            extract_dir=expected_extract_dir
        )

    def test_main_loads_dataset_by_id_when_dataset_id_provided_but_dataset_name_none(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        main(cfg)

        setup.mock_get_dataset.assert_called_once_with(id="test-dataset-id")

    def test_main_converts_string_batch_size_to_int_when_not_auto(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": "16",
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks(include_determine_optimal_batch_size=True)

        main(cfg)

        setup.mock_determine_optimal_batch_size.assert_not_called()
        assert setup.mock_run_training.call_args[0][3] == 16

    @pytest.mark.parametrize(
        "world_size,should_use_mp_spawn",
        [
            (1, False),
            (2, True),
        ],
    )
    def test_main_uses_mp_spawn_for_distributed_training_when_world_size_greater_than_one(  # noqa: E501
        self, monkeypatch, temp_output_dir, world_size, should_use_mp_spawn
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch, cuda_device_count=world_size)
        setup.setup_mocks(include_mp_spawn=True)

        main(cfg)

        if should_use_mp_spawn:
            setup.mock_mp_spawn.assert_called_once()
            call_args = setup.mock_mp_spawn.call_args
            assert len(call_args[0]) >= 1
            assert call_args[1]["nprocs"] == world_size
            assert call_args[1]["join"] is True
            args_tuple = call_args[1]["args"]
            assert args_tuple[0] == world_size
            spawned_cfg = args_tuple[1]
            assert spawned_cfg.dataset_id == "test-dataset-id"
            assert spawned_cfg.dataset_name == "test-dataset-name"
            assert spawned_cfg.algorithm_id == "test-algorithm-id"
            assert args_tuple[2] == 8  # batch_size
            setup.mock_run_training.assert_not_called()
        else:
            setup.mock_mp_spawn.assert_not_called()
            setup.mock_run_training.assert_called_once()
            assert setup.mock_run_training.call_args[0][0] == 0  # rank
            assert setup.mock_run_training.call_args[0][1] == 1  # world_size

    @pytest.mark.parametrize("world_size", [1, 2])
    @pytest.mark.parametrize("has_unused_parameters", [True, False])
    def test_main_passes_unused_parameter_search_from_algorithm_metadata(
        self, monkeypatch, temp_output_dir, world_size, has_unused_parameters
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch, cuda_device_count=world_size)
        setup.mock_storage_handler.has_unused_parameters.return_value = (
            has_unused_parameters
        )
        setup.mock_storage_handler.algorithm_metadata = {
            "unused_parameter_names": (["head.weight"] if has_unused_parameters else [])
        }
        setup.setup_mocks(include_mp_spawn=True)

        main(cfg)

        if world_size > 1:
            spawned_args = setup.mock_mp_spawn.call_args[1]["args"]
            assert spawned_args[-1] is has_unused_parameters
        else:
            run_training_kwargs = setup.mock_run_training.call_args[1]
            assert (
                run_training_kwargs["find_unused_parameters"] is has_unused_parameters
            )

    def test_main_calls_setup_logging(self, monkeypatch, temp_output_dir):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        mock_setup_logging = Mock()
        monkeypatch.setattr("neuracore.ml.train.setup_logging", mock_setup_logging)

        main(cfg)

        mock_setup_logging.assert_called_once_with(cfg.local_output_dir)

    def test_main_sets_up_logging_before_login(self, monkeypatch, temp_output_dir):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        call_order: list[str] = []

        def record_setup_logging(*args, **kwargs):
            call_order.append("setup_logging")

        def record_login(*args, **kwargs):
            call_order.append("login")

        monkeypatch.setattr("neuracore.ml.train.setup_logging", record_setup_logging)
        setup.mock_login.side_effect = record_login

        main(cfg)

        assert call_order.index("setup_logging") < call_order.index("login")

    def test_main_saves_local_metadata_for_local_runs(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": "test-org",
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks(include_set_organization=True)

        main(cfg)

        metadata_path = temp_output_dir / "training_run.json"
        assert metadata_path.exists()
        metadata = json.loads(metadata_path.read_text())
        assert metadata["algorithm"] == "test-algorithm"
        assert metadata["dataset_id"] == "test-dataset-id"
        assert metadata["status"] == "RUNNING"
        assert (
            "JOINT_POSITIONS"
            in metadata["input_cross_embodiment_description"]["robot-id-1"]
        )

    def test_main_calls_dataset_synchronize_with_correct_parameters(
        self, monkeypatch, temp_output_dir
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        main(cfg)

        # Verify synchronize was called with correct parameters
        setup.mock_dataset.synchronize.assert_called_once()
        call_kwargs = setup.mock_dataset.synchronize.call_args[1]
        assert call_kwargs["frequency"] == cfg.frequency
        assert call_kwargs["prefetch_videos"] is True
        assert call_kwargs["max_delay_s"] == cfg.max_delay_s
        assert call_kwargs["allow_duplicates"] is cfg.allow_duplicates
        assert call_kwargs["trim_start_end"] is cfg.trim_start_end
        # Verify data_types includes both input and output types
        expected_data_types = [
            DataType.JOINT_POSITIONS,
            DataType.JOINT_VELOCITIES,
            DataType.JOINT_TARGET_POSITIONS,
        ]
        embodiment_union = cast(
            CrossEmbodimentUnion, call_kwargs["cross_embodiment_union"]
        )
        assert set(extract_data_types(embodiment_union)) == set(expected_data_types)

    def test_main_uses_default_recording_cache_dir(self, monkeypatch, temp_output_dir):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "recording_cache_dir": None,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        main(cfg)

        assert setup.mock_dataset.cache_dir == DEFAULT_RECORDING_CACHE_DIR

    def test_main_uses_custom_recording_cache_dir(self, monkeypatch, temp_output_dir):
        custom_cache_dir = temp_output_dir / "custom-recording-cache"
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "recording_cache_dir": str(custom_cache_dir),
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        main(cfg)

        assert setup.mock_dataset.cache_dir == custom_cache_dir

    def test_main_uses_autotuning_when_batch_size_is_auto(
        self, monkeypatch, temp_output_dir, model_init_description, mock_model_class
    ):
        cfg = OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "local_output_dir": str(temp_output_dir),
            "batch_size": "auto",
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_batch_size": 32,
            "min_batch_size": 2,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks(include_determine_optimal_batch_size=True)

        setup.mock_pytorch_dataset.__len__ = Mock(return_value=100)

        # Mock get_default_device
        mock_get_device = Mock(return_value=torch.device("cuda:0"))
        monkeypatch.setattr("neuracore.ml.train.get_default_device", mock_get_device)
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)

        # Mock determine_optimal_batch_size to return a value
        setup.mock_determine_optimal_batch_size.return_value = 16

        main(cfg)

        setup.mock_determine_optimal_batch_size.assert_called_once()
        det_kwargs = setup.mock_determine_optimal_batch_size.call_args.kwargs
        assert det_kwargs["dataset"] is setup.mock_pytorch_dataset
        assert det_kwargs["cfg"].dataset_id == "test-dataset-id"
        assert det_kwargs["cfg"].batch_size == "auto"
        # Verify run_training was called with the optimal batch size
        assert setup.mock_run_training.call_args[0][3] == 16


class TestMainErrorReporting:
    """Tests for top-level error capture and cloud reporting in main()."""

    def _cloud_cfg(self, temp_output_dir, training_id="cloud-job-id"):
        """Return a minimal valid cfg with the given training_id."""
        return OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "training_id": training_id,
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "input_data_types": {},
            "output_data_types": {},
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "input_observation_horizon": 1,
            "input_observation_stride": 1,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

    def test_calls_try_report_error_to_cloud_when_training_id_set_and_run_training_raises(  # noqa: E501
        self, monkeypatch, temp_output_dir
    ):
        cfg = self._cloud_cfg(temp_output_dir, training_id="cloud-job-id")
        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()
        setup.mock_run_training.side_effect = RuntimeError("simulated crash")

        mock_report = Mock()
        monkeypatch.setattr(
            "neuracore.ml.train._try_report_error_to_cloud", mock_report
        )

        with pytest.raises(RuntimeError, match="simulated crash"):
            main(cfg)

        mock_report.assert_called_once()
        reported_cfg, reported_error_msg = mock_report.call_args[0]
        assert "simulated crash" in reported_error_msg

    def test_does_not_call_try_report_error_to_cloud_when_training_id_is_none(
        self, monkeypatch, temp_output_dir
    ):
        cfg = self._cloud_cfg(temp_output_dir, training_id=None)
        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()
        setup.mock_run_training.side_effect = RuntimeError("simulated crash")

        mock_report = Mock()
        monkeypatch.setattr(
            "neuracore.ml.train._try_report_error_to_cloud", mock_report
        )

        with pytest.raises(RuntimeError, match="simulated crash"):
            main(cfg)

        mock_report.assert_not_called()

    def test_reraises_original_exception_after_cloud_reporting(
        self, monkeypatch, temp_output_dir
    ):
        cfg = self._cloud_cfg(temp_output_dir, training_id="cloud-job-id")
        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()
        setup.mock_run_training.side_effect = ValueError("original error")

        monkeypatch.setattr("neuracore.ml.train._try_report_error_to_cloud", Mock())

        with pytest.raises(ValueError, match="original error"):
            main(cfg)

    def test_reports_pre_training_errors_that_occur_before_run_training(
        self, monkeypatch, temp_output_dir
    ):
        """Errors during dataset loading (before run_training) are also reported."""
        cfg = self._cloud_cfg(temp_output_dir, training_id="cloud-job-id")
        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()
        # Force failure at dataset loading — before run_training is ever called
        setup.mock_get_dataset.side_effect = ValueError("dataset not found")

        mock_report = Mock()
        monkeypatch.setattr(
            "neuracore.ml.train._try_report_error_to_cloud", mock_report
        )

        with pytest.raises(ValueError, match="dataset not found"):
            main(cfg)

        mock_report.assert_called_once()
        _, reported_error_msg = mock_report.call_args[0]
        assert "dataset not found" in reported_error_msg
        setup.mock_cloud_log_streamer.start.assert_called_once()
        setup.mock_cloud_log_streamer.close.assert_called_once()

    def test_cloud_log_streamer_starts_before_dataset_loading(
        self, monkeypatch, temp_output_dir
    ):
        cfg = self._cloud_cfg(temp_output_dir, training_id="cloud-job-id")
        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()

        call_order: list[str] = []

        def record_streamer_start():
            call_order.append("streamer_start")

        def record_get_dataset(*args, **kwargs):
            call_order.append("get_dataset")
            return setup.mock_dataset

        setup.mock_cloud_log_streamer.start.side_effect = record_streamer_start
        setup.mock_get_dataset.side_effect = record_get_dataset

        main(cfg)

        setup.mock_training_storage_handler_class.assert_called_once_with(
            local_dir=cfg.local_output_dir,
            training_job_id="cloud-job-id",
        )
        setup.mock_cloud_log_streamer_class.assert_called_once_with(
            storage_handler=setup.mock_training_storage_handler,
            output_dir=Path(cfg.local_output_dir),
        )
        assert call_order.index("streamer_start") < call_order.index("get_dataset")
        setup.mock_cloud_log_streamer.close.assert_called_once()

    def test_reported_error_message_contains_full_traceback(
        self, monkeypatch, temp_output_dir
    ):
        cfg = self._cloud_cfg(temp_output_dir, training_id="cloud-job-id")
        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()
        setup.mock_run_training.side_effect = RuntimeError("crash!")

        captured: list[str] = []

        def capture_report(cfg, error_msg):
            captured.append(error_msg)

        monkeypatch.setattr(
            "neuracore.ml.train._try_report_error_to_cloud", capture_report
        )

        with pytest.raises(RuntimeError):
            main(cfg)

        assert len(captured) == 1
        # The full traceback string should include the exception type and message
        assert "RuntimeError" in captured[0]
        assert "crash!" in captured[0]


TEST_HEARTBEAT_INTERVAL = 0.01
WAIT_LIMIT_SECONDS = 5.0


def _synchronize_until_stopped(*args, **kwargs):
    """Synchronize, skipping errors like the prefetch, until the run stops."""
    deadline = time.monotonic() + WAIT_LIMIT_SECONDS
    while time.monotonic() < deadline:
        try:
            time.sleep(TEST_HEARTBEAT_INTERVAL)
        except Exception:
            continue
    raise AssertionError("synchronization was not stopped")


class TestMainLocalRun:
    """Tests for how main reports a local run to Neuracore."""

    @pytest.fixture
    def cfg(self, temp_output_dir) -> DictConfig:
        return OmegaConf.create({
            "algorithm_id": "test-algorithm-id",
            "dataset_id": "test-dataset-id",
            "dataset_name": None,
            "org_id": None,
            "device": None,
            "_resolved_training_name": "test-run",
            "local_output_dir": str(temp_output_dir),
            "batch_size": 8,
            "epochs": 3,
            "input_cross_embodiment_description": INPUT_CROSS_EMBODIMENT_SPEC,
            "output_cross_embodiment_description": OUTPUT_CROSS_EMBODIMENT_SPEC,
            "output_prediction_horizon": 5,
            "frequency": 30,
            "algorithm_params": None,
            "max_prefetch_decode_workers": 4,
            "max_delay_s": 0.5,
            "allow_duplicates": True,
            "trim_start_end": True,
            "train_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
            "inference_preprocessing": MINIMAL_ROLE_PREPROCESSING_CFG,
        })

    @pytest.fixture
    def setup(self, monkeypatch) -> MainTestSetup:
        setup = MainTestSetup(monkeypatch)
        setup.setup_mocks()
        setup.mock_local_run_client.register.return_value = True
        setup.mock_local_run_client.lapsed.return_value = False
        monkeypatch.setattr(
            "neuracore.ml.train.LocalTrainingRunReporter",
            partial(
                LocalTrainingRunReporter, heartbeat_interval=TEST_HEARTBEAT_INTERVAL
            ),
        )
        return setup

    def test_registers_before_data_synchronization(self, cfg, setup):
        client = setup.mock_local_run_client
        call_order: list[str] = []
        client.register.side_effect = lambda request: call_order.append("register")
        setup.mock_dataset.synchronize.side_effect = lambda **kwargs: (
            call_order.append("synchronize")
        )

        main(cfg)

        assert call_order == ["register", "synchronize"]
        setup.mock_local_run_client_class.assert_called_once_with("org1")
        request = client.register.call_args.args[0]
        assert request.dataset_id == "test-dataset-id"
        assert request.algorithm_id == "test-algorithm-id"
        assert request.name == "test-run"
        assert request.algorithm_config["epochs"] == 3
        assert request.algorithm_config["validation_rollout_points"] == 0
        assert request.synchronization_details.frequency == 30
        assert request.synchronization_details.max_delay_s == 0.5

    def test_finds_a_hydra_algorithm_by_its_class_name(self, cfg, setup):
        cfg.algorithm_id = None
        cfg.algorithm = {
            "_target_": "tests.unit.ml.test_train.LocalValidationAlgorithm"
        }
        client = setup.mock_local_run_client
        client.find_algorithm_id.return_value = "local-algorithm-id"

        main(cfg)

        client.find_algorithm_id.assert_called_once_with("LocalValidationAlgorithm")
        request = client.register.call_args.args[0]
        assert request.algorithm_id == "local-algorithm-id"

    @pytest.mark.parametrize(
        "refusal",
        [
            ComputeLicenseError("All compute licenses are in use."),
            TrainingRunError("Algorithm not found."),
        ],
    )
    def test_refused_registration_stops_the_run_before_synchronization(
        self, cfg, setup, refusal
    ):
        setup.mock_local_run_client.register.side_effect = refusal

        with pytest.raises(type(refusal)):
            main(cfg)

        setup.mock_dataset.synchronize.assert_not_called()
        setup.mock_run_training.assert_not_called()

    def test_algorithm_that_is_not_uploaded_fails_before_synchronization(
        self, cfg, setup
    ):
        cfg.algorithm_id = None
        cfg.algorithm = {
            "_target_": "tests.unit.ml.test_train.LocalValidationAlgorithm"
        }
        setup.mock_local_run_client.find_algorithm_id.side_effect = TrainingRunError(
            "Upload the algorithm to train it locally."
        )

        with pytest.raises(TrainingRunError, match="Upload the algorithm"):
            main(cfg)

        setup.mock_local_run_client.register.assert_not_called()
        setup.mock_dataset.synchronize.assert_not_called()

    def test_cloud_run_never_registers(self, cfg, setup):
        cfg.training_id = "cloud-job-id"

        main(cfg)

        setup.mock_local_run_client_class.assert_not_called()

    def test_trains_unreported_when_the_backend_has_no_local_runs(self, cfg, setup):
        setup.mock_local_run_client.register.return_value = False

        main(cfg)

        assert setup.mock_run_training.call_args.kwargs["local_run_client"] is None

    @pytest.mark.parametrize(
        ("batch_size", "phases"),
        [
            (8, ["CALCULATING_STATISTICS", "TRAINING"]),
            ("auto", ["CALCULATING_STATISTICS", "TUNING_BATCH_SIZE", "TRAINING"]),
        ],
    )
    def test_reports_each_phase_before_training(
        self, cfg, setup, monkeypatch, batch_size, phases
    ):
        cfg.batch_size = batch_size
        monkeypatch.setattr(
            "neuracore.ml.train.determine_optimal_batch_size", Mock(return_value=4)
        )

        main(cfg)

        calls = setup.mock_local_run_client.report_phase.call_args_list
        assert [call.args[0].value for call in calls] == phases

    def test_hands_the_heartbeat_over_to_training(self, cfg, setup):
        client = setup.mock_local_run_client
        reports_during_training: list[tuple[int, int]] = []

        def train(*args, **kwargs):
            reports_before = client.report_metrics.call_count
            time.sleep(TEST_HEARTBEAT_INTERVAL * 5)
            reports_during_training.append(
                (reports_before, client.report_metrics.call_count)
            )

        setup.mock_run_training.side_effect = train

        main(cfg)

        assert setup.mock_run_training.call_args.kwargs["local_run_client"] is client
        [(reports_before, reports_after)] = reports_during_training
        assert reports_after == reports_before

    @pytest.mark.parametrize(
        "sigint_handler", [signal.default_int_handler, signal.SIG_IGN]
    )
    def test_no_free_license_during_synchronization_stops_the_run(
        self, cfg, setup, sigint_handler
    ):
        previous_handler = signal.signal(signal.SIGINT, sigint_handler)
        try:
            self._stop_during_synchronization(cfg, setup)
            assert signal.getsignal(signal.SIGINT) is sigint_handler
        finally:
            signal.signal(signal.SIGINT, previous_handler)

    @staticmethod
    def _stop_during_synchronization(cfg, setup):
        client = setup.mock_local_run_client
        client.report_metrics.side_effect = ComputeLicenseError(
            "All compute licenses are in use."
        )
        setup.mock_dataset.synchronize.side_effect = _synchronize_until_stopped

        with pytest.raises(ComputeLicenseError):
            main(cfg)

        client.report_metrics.assert_called_once_with({})
        setup.mock_run_training.assert_not_called()
        client.report_end.assert_called_once()
        assert client.report_end.call_args.args[0] is TrainingJobStatus.FAILED

    def test_stops_before_training_when_unreachable_for_the_lease(self, cfg, setup):
        client = setup.mock_local_run_client
        client.report_metrics.side_effect = ServerUnreachableError("No answer.")
        client.lapsed.return_value = True
        # An idle event loop waits in select until a signal wakes it.
        setup.mock_dataset.synchronize.side_effect = lambda **kwargs: asyncio.run(
            asyncio.sleep(WAIT_LIMIT_SECONDS)
        )
        started = time.monotonic()

        with pytest.raises(LocalTrainingRunUnreachableError):
            main(cfg)

        assert time.monotonic() - started < WAIT_LIMIT_SECONDS
        setup.mock_run_training.assert_not_called()

    def test_failure_before_training_ends_the_run_as_failed(self, cfg, setup):
        setup.mock_dataset.synchronize.side_effect = RuntimeError("sync failed")

        with pytest.raises(RuntimeError, match="sync failed"):
            main(cfg)

        status, error_text = setup.mock_local_run_client.report_end.call_args.args
        assert status is TrainingJobStatus.FAILED
        assert "sync failed" in error_text

    def test_ctrl_c_during_synchronization_cancels_the_run(self, cfg, setup):
        setup.mock_dataset.synchronize.side_effect = KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            main(cfg)

        status, _error_text = setup.mock_local_run_client.report_end.call_args.args
        assert status is TrainingJobStatus.CANCELLED

    def test_parent_leaves_the_end_report_to_training_after_the_hand_over(
        self, cfg, setup
    ):
        setup.mock_run_training.side_effect = ComputeLicenseError(
            "All compute licenses are in use."
        )

        with pytest.raises(ComputeLicenseError):
            main(cfg)

        setup.mock_local_run_client.report_end.assert_not_called()

    def test_spawned_ranks_get_the_client_of_the_run(self, cfg, monkeypatch, setup):
        monkeypatch.setattr("torch.cuda.device_count", Mock(return_value=2))
        mock_spawn = Mock()
        monkeypatch.setattr("torch.multiprocessing.spawn", mock_spawn)

        main(cfg)

        spawned = RUN_TRAINING_SIGNATURE.bind(0, *mock_spawn.call_args.kwargs["args"])
        assert spawned.arguments["local_run_client"] is setup.mock_local_run_client
