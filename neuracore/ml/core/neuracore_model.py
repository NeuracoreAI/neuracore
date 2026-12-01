"""Abstract base class for models in the Neuracore framework.

This module provides the foundational NeuracoreModel class that all
models must inherit from. It handles data type validation, device management,
and defines the required interface for training and inference. It also holds
shared helpers for predicting the episode done flag.
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from neuracore_types import (
    BatchedDoneData,
    BatchedNCData,
    DataType,
    DoneDataStats,
    GPUType,
    ModelInitDescription,
)

from .ml_types import (
    BatchedInferenceInputs,
    BatchedTrainingOutputs,
    BatchedTrainingSamples,
)

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DATA_TYPE_ORDER: tuple[DataType, ...] = (
    DataType.JOINT_TARGET_POSITIONS,
    DataType.JOINT_POSITIONS,
    DataType.END_EFFECTOR_TARGET_POSES,
    DataType.END_EFFECTOR_POSES,
    DataType.PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS,
    DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS,
    DataType.DONE,
)

# Done frames are rare, so BCE up-weights them by (1 - p) / p. The default
# multiplier stops here so one missed frame cannot dominate the loss. At 50 the
# weight is exact down to a ~2% positive rate.
MAX_DONE_POS_WEIGHT = 50.0

# Robot state that a done head may read: where the arm is and how open the
# gripper is say the most about whether a task has finished.
DONE_PROPRIO_DATA_TYPES: tuple[DataType, ...] = (
    DataType.JOINT_POSITIONS,
    DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS,
)


class NeuracoreModel(nn.Module, ABC):
    """Abstract base class for all Neuracore models.

    Provides the foundational structure for all robot learning models in the
    Neuracore framework. Handles automatic device placement, data type validation,
    and defines the required interface for training and inference operations.
    """

    CANONICAL_OUTPUT_DATA_TYPE_ORDER = DEFAULT_OUTPUT_DATA_TYPE_ORDER

    def __init__(
        self,
        model_init_description: ModelInitDescription,
    ):
        """Initialize the Neuracore model.

        Args:
            model_init_description: Model initialization parameters including
                input/output data types, dataset description, and prediction horizon

        Raises:
            ValueError: If requested data types are not supported by the model
                or not present in the dataset
        """
        super().__init__()
        self.model_init_description = model_init_description
        self._validate_input_output_types()
        self.input_dataset_statistics = model_init_description.input_dataset_statistics
        self.output_dataset_statistics = (
            model_init_description.output_dataset_statistics
        )
        self.input_data_types = model_init_description.input_data_types
        self.output_data_types = model_init_description.output_data_types
        self.ordered_output_data_types = self._get_ordered_output_data_types()
        self.data_types = self.input_data_types.union(self.output_data_types)
        self.output_prediction_horizon = (
            model_init_description.output_prediction_horizon
        )

    @property
    def device(self) -> torch.device:
        """Get the device for the model.

        Returns:
            torch.device: The device for the model
        """
        try:
            return next(self.parameters()).device
        except StopIteration:
            # No parameters, check buffers
            try:
                return next(self.buffers()).device
            except StopIteration:
                # No parameters or buffers, default to CPU
                return torch.device("cpu")

    def _validate_input_output_types(self) -> None:
        """Validate that requested data types are supported and available.

        Ensures that all requested input and output data types are both
        supported by the model implementation and present in the dataset.

        Raises:
            ValueError: If any requested data type is not supported or not
                available in the dataset
        """
        # Check input validation
        req_input_data_types = set(self.model_init_description.input_data_types)
        input_types_in_dataset = set(
            self.model_init_description.input_dataset_statistics.keys()
        )
        input_types_supported_by_model = set(self.get_supported_input_data_types())

        # Check if the requested input data types are in the dataset description
        if not req_input_data_types.issubset(input_types_in_dataset):
            raise ValueError(
                "Requested input data types not in dataset: "
                f"{req_input_data_types - input_types_in_dataset}"
            )

        # Check if the requested input data types are supported by the model
        if not req_input_data_types.issubset(input_types_supported_by_model):
            raise ValueError(
                "Requested input data types not supported by model: "
                f"{req_input_data_types - input_types_supported_by_model}"
            )

        # Check output validation
        req_output_data_types = set(self.model_init_description.output_data_types)
        output_types_in_dataset = set(
            self.model_init_description.output_dataset_statistics.keys()
        )
        outut_types_supported_by_model = set(self.get_supported_output_data_types())

        # Check if the requested output data types are supported by the model
        if not req_output_data_types.issubset(outut_types_supported_by_model):
            raise ValueError(
                "Requested output data types not supported by model: "
                f"{req_output_data_types - outut_types_supported_by_model}"
            )
        # Check if the requested output data types are in the dataset description
        if not req_output_data_types.issubset(output_types_in_dataset):
            raise ValueError(
                "Requested output data types not in dataset: "
                f"{req_output_data_types - output_types_in_dataset}"
            )

    @classmethod
    def get_output_data_type_order(cls) -> tuple[DataType, ...]:
        """Get the canonical order used to flatten and split model outputs."""
        return cls.CANONICAL_OUTPUT_DATA_TYPE_ORDER

    def _get_ordered_output_data_types(self) -> list[DataType]:
        """Order requested output data types using the model's canonical order."""
        ordered_output_data_types = [
            data_type
            for data_type in self.get_output_data_type_order()
            if data_type in self.output_data_types
        ]
        if len(ordered_output_data_types) != len(self.output_data_types):
            missing_output_types = set(self.output_data_types) - set(
                ordered_output_data_types
            )
            raise ValueError(
                "Encountered output data types without canonical order entries: "
                f"{missing_output_types}"
            )
        return ordered_output_data_types

    # ------------------------------------------------------------------
    # Done flag helpers
    #
    # A model that lists DataType.DONE as an output predicts one flag: is the
    # task done at the current step. The helpers below cover the parts every
    # such model shares: the class-balanced BCE loss and its metrics, the
    # target and mask for the current step, and the building blocks of a
    # small done head (attention pooling, MLP, optional joint and gripper
    # term). How a model builds the features it pools stays model specific.
    # ------------------------------------------------------------------

    def _done_pos_weight(
        self, max_pos_weight: float = MAX_DONE_POS_WEIGHT
    ) -> torch.Tensor:
        """Return the BCE positive-class weight for the done flag.

        Done labels are 0/1, so the dataset mean is the positive rate ``p``.
        The weight ``(1 - p) / p`` balances rare done frames against the many
        running frames, capped at ``max_pos_weight``.

        Args:
            max_pos_weight: Upper bound on the weight.

        Returns:
            torch.Tensor: Weight with shape (1,).

        Raises:
            ValueError: If the output statistics do not hold exactly one done
                flag.
        """
        done_stats = cast(
            list[DoneDataStats],
            self.output_dataset_statistics.get(DataType.DONE, []),
        )
        if len(done_stats) != 1 or len(done_stats[0].done.mean) != 1:
            raise ValueError(
                "DONE is configured as an output but the dataset statistics "
                "do not hold exactly one done flag."
            )
        pos_rate = torch.as_tensor(done_stats[0].done.mean, dtype=torch.float32).clamp(
            1e-4, 1.0 - 1e-4
        )
        return ((1.0 - pos_rate) / pos_rate).clamp(max=max_pos_weight)

    @staticmethod
    def _build_done_mlp(input_dim: int, hidden_dim: int, dropout: float) -> nn.Module:
        """Build the MLP that maps pooled features to one done logit.

        Args:
            input_dim: Size of the pooled feature vector.
            hidden_dim: Hidden width.
            dropout: Dropout probability after the hidden layer.

        Returns:
            nn.Module: Maps (B, input_dim) to (B, 1).
        """
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _zero_init_linear(in_features: int, out_features: int = 1) -> nn.Linear:
        """Build a linear layer whose weight and bias start at zero.

        A zero attention score layer starts as a uniform average, and a zero
        joint and gripper term starts as a no-op on the done logit.

        Args:
            in_features: Input size.
            out_features: Output size.

        Returns:
            nn.Linear: The zero-initialized layer.
        """
        layer = nn.Linear(in_features, out_features)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        return layer

    @staticmethod
    def _attention_pool(
        tokens: torch.Tensor,
        score_layer: nn.Module,
        *,
        score_offset: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool tokens into one vector with learned attention weights.

        A feature map of shape (B, C, H, W) pools the same way once flattened
        with ``feature_map.flatten(2).transpose(1, 2)``.

        Args:
            tokens: Tokens of shape (B, N, C).
            score_layer: Maps (B, N, C) to (B, N, 1) scores.
            score_offset: Added to the tokens before scoring only, for example
                position embeddings of shape (B, N, C).
            mask: Boolean mask of shape (B, N). False tokens get no weight.

        Returns:
            torch.Tensor: Pooled features of shape (B, C).
        """
        score_input = tokens if score_offset is None else tokens + score_offset
        scores = score_layer(score_input).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(
                ~mask.to(dtype=torch.bool), torch.finfo(scores.dtype).min
            )
        weights = torch.softmax(scores, dim=-1)
        return torch.einsum("bn,bnc->bc", weights, tokens)

    @staticmethod
    def _done_proprio_slices(
        proprio_dims: Mapping[DataType, tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Select the joint and gripper ranges of a flat proprio vector.

        Args:
            proprio_dims: ``(start, end)`` of each data type in the vector.

        Returns:
            list[tuple[int, int]]: Ranges of ``DONE_PROPRIO_DATA_TYPES``.

        Raises:
            ValueError: If the vector has neither joint positions nor gripper
                open amounts.
        """
        slices = [
            proprio_dims[data_type]
            for data_type in DONE_PROPRIO_DATA_TYPES
            if data_type in proprio_dims
        ]
        if not slices:
            raise ValueError(
                "done_use_proprio requires JOINT_POSITIONS or "
                "PARALLEL_GRIPPER_OPEN_AMOUNTS inputs."
            )
        return slices

    @staticmethod
    def _done_proprio_features(
        proprio_state: torch.Tensor | None,
        slices: list[tuple[int, int]],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        detach: bool,
    ) -> torch.Tensor:
        """Gather the joint and gripper values a done head reads.

        Args:
            proprio_state: Flat proprio of shape (B, D), or None when the
                model has no proprio input in this batch. None reads as zeros.
            slices: Ranges from ``_done_proprio_slices``.
            batch_size: Batch size, used when ``proprio_state`` is None.
            device: Device of the result.
            dtype: Dtype of the result.
            detach: When true, the done loss does not flow into the state.

        Returns:
            torch.Tensor: Selected values of shape (B, sum of slice widths).
        """
        if proprio_state is None:
            proprio_state = torch.zeros(
                batch_size,
                max(end for _, end in slices),
                device=device,
                dtype=dtype,
            )
        features = torch.cat(
            [proprio_state[:, start:end] for start, end in slices], dim=-1
        ).to(device=device, dtype=dtype)
        return features.detach() if detach else features

    def _build_done_mask(self, batch: BatchedTrainingSamples) -> torch.Tensor:
        """Return the mask of the current-step done target.

        Args:
            batch: Training batch.

        Returns:
            torch.Tensor: Mask of shape (B, 1). All zero when the batch has no
            done labels.
        """
        if DataType.DONE not in batch.outputs_mask:
            return torch.zeros(batch.batch_size, 1, device=self.device)
        return batch.outputs_mask[DataType.DONE][:, :1]

    @staticmethod
    def _current_done_targets(
        batch: BatchedTrainingSamples, done_logits: torch.Tensor
    ) -> torch.Tensor:
        """Return the current-step done target, the first step of the chunk.

        Args:
            batch: Training batch.
            done_logits: Logits of shape (B, 1, 1), for device and dtype.

        Returns:
            torch.Tensor: Targets of shape (B, 1, 1) in ``[0, 1]``. All zero
            when the batch has no done labels; the mask then hides them.
        """
        if DataType.DONE not in batch.outputs:
            return torch.zeros_like(done_logits)
        done_outputs = cast(list[BatchedDoneData], batch.outputs[DataType.DONE])
        return done_outputs[0].done[:, :1].to(done_logits.dtype).clamp(0.0, 1.0)

    @staticmethod
    def _done_bce_loss(
        done_logits: torch.Tensor,
        done_targets: torch.Tensor,
        done_mask: torch.Tensor,
        pos_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the masked, class-balanced BCE of the done flag.

        Args:
            done_logits: Logits of shape (B, 1, 1).
            done_targets: Targets of shape (B, 1, 1) in ``[0, 1]``.
            done_mask: Mask of shape (B, 1).
            pos_weight: Positive-class weight from ``_done_pos_weight``.

        Returns:
            torch.Tensor: Mean BCE over unmasked samples, a scalar.
        """
        bce = F.binary_cross_entropy_with_logits(
            done_logits,
            done_targets,
            reduction="none",
            pos_weight=pos_weight,
        )
        return (bce * done_mask.unsqueeze(1)).sum() / torch.clamp(
            done_mask.sum(), min=1.0
        )

    @staticmethod
    def _done_classification_metrics(
        done_logits: torch.Tensor,
        done_targets: torch.Tensor,
        done_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Score the current-step done flag at probability 0.5.

        A logit at or above zero is a positive prediction. Masked samples are
        left out of every count. An empty denominator is reported as zero: no
        predicted positives gives precision 0, and no labeled positives gives
        recall 0.

        Args:
            done_logits: Logits of shape (B, 1, 1).
            done_targets: Targets of shape (B, 1, 1) in ``[0, 1]``.
            done_mask: Mask of shape (B, 1).

        Returns:
            dict[str, torch.Tensor]: ``done_accuracy``, ``done_precision`` and
            ``done_recall``.
        """
        targets = done_targets.clamp(0.0, 1.0)
        predicted_positive = (done_logits >= 0).to(dtype=targets.dtype)
        actual_positive = (targets >= 0.5).to(dtype=targets.dtype)
        mask = done_mask.unsqueeze(1).to(dtype=targets.dtype)

        true_positive = (predicted_positive * actual_positive * mask).sum()
        predicted_positive_count = (predicted_positive * mask).sum()
        actual_positive_count = (actual_positive * mask).sum()
        correct = (
            (predicted_positive == actual_positive).to(dtype=targets.dtype) * mask
        ).sum()
        evaluated = mask.sum()
        return {
            "done_accuracy": correct / torch.clamp(evaluated, min=1.0),
            "done_precision": true_positive
            / torch.clamp(predicted_positive_count, min=1.0),
            "done_recall": true_positive / torch.clamp(actual_positive_count, min=1.0),
        }

    def _done_loss_and_metrics(
        self,
        batch: BatchedTrainingSamples,
        done_logits: torch.Tensor,
        pos_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the done loss and its metrics for a training step.

        Args:
            batch: Training batch.
            done_logits: Current-step logits of shape (B, 1, 1).
            pos_weight: Positive-class weight from ``_done_pos_weight``.

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]: The unweighted BCE
            loss, and metrics with ``done_bce_loss`` and the classification
            metrics. The caller applies its own loss weight.
        """
        targets = self._current_done_targets(batch, done_logits)
        mask = self._build_done_mask(batch)
        loss = self._done_bce_loss(done_logits, targets, mask, pos_weight)
        metrics = {"done_bce_loss": loss}
        metrics.update(self._done_classification_metrics(done_logits, targets, mask))
        return loss, metrics

    @abstractmethod
    def forward(
        self, batch: BatchedInferenceInputs
    ) -> dict[DataType, list[BatchedNCData]]:
        """Perform inference forward pass.

        Args:
            batch: Batched input samples for inference

        Returns:
            ModelPrediction: Model predictions with appropriate structure
        """
        pass

    @abstractmethod
    def training_step(self, batch: BatchedTrainingSamples) -> BatchedTrainingOutputs:
        """Perform a single training step.

        Args:
            batch: Batched training samples including inputs and targets

        Returns:
            BatchedTrainingOutputs: Training outputs including loss and metrics
        """
        pass

    @abstractmethod
    def configure_optimizers(self) -> list[torch.optim.Optimizer]:
        """Configure and return optimizers for the model.

        Returns:
            list[torch.optim.Optimizer]: List of optimizers for model parameters
        """
        pass

    def configure_schedulers(
        self,
        optimizers: list[torch.optim.Optimizer],
        num_training_steps: int,
    ) -> list[torch.optim.lr_scheduler._LRScheduler]:
        """Configure and return schedulers for the model.

        Args:
            optimizers: List of optimizers for model parameters
            num_training_steps: Number of training steps

        Returns:
            list[torch.optim.lr_scheduler._LRScheduler]: List of schedulers
        """
        return []

    @staticmethod
    @abstractmethod
    def get_supported_input_data_types() -> set[DataType]:
        """Get the input data types supported by this model.

        Returns:
            Set of supported input data types
        """
        pass

    @staticmethod
    @abstractmethod
    def get_supported_output_data_types() -> set[DataType]:
        """Get the output data types supported by this model.

        Returns:
            Set of supported output data types
        """
        pass

    @staticmethod
    @abstractmethod
    def get_supported_gpus() -> frozenset[GPUType]:
        """Get the GPU types supported for training this model.

        Returns:
            Frozen set of supported GPU types
        """
        pass
