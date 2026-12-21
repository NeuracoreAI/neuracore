"""ACT with a per-step speed-factor head.

The head sits beside the action head and reads the same decoder state.
Actions stay ``(B, H, D)``. Speed factors are ``(B, H, 1)`` in
``DataType.CUSTOM_1D``, one float per horizon step, learned from the
speedup-agent ``speed_factor`` labels.
"""

from typing import Any, cast

import torch
import torch.nn.functional as F
from neuracore_types import (
    BatchedCustom1DData,
    BatchedNCData,
    Custom1DDataStats,
    DataType,
    ModelInitDescription,
)
from torch import nn

from neuracore.ml import BatchedTrainingSamples
from neuracore.ml.algorithms.act.act import ACT


class ACTSpeed(ACT):
    """ACT plus a linear head that predicts a speed factor at each horizon step."""

    # Output ordering requires each data type once.
    CANONICAL_OUTPUT_DATA_TYPE_ORDER = tuple(
        dict.fromkeys((*ACT.CANONICAL_OUTPUT_DATA_TYPE_ORDER, DataType.CUSTOM_1D))
    )

    def __init__(
        self,
        model_init_description: ModelInitDescription,
        speed_loss_weight: float = 0.1,
        **act_kwargs: Any,
    ) -> None:
        """Initialize ACT and the speed-factor head.

        Args:
            model_init_description: Model initialization parameters. Outputs
                must include one scalar ``CUSTOM_1D`` stream, the speed factor.
            speed_loss_weight: Weight of the speed-factor L1 relative to the
                ACT L1 + KL loss.
            **act_kwargs: Forwarded to :class:`ACT`.
        """
        super().__init__(model_init_description, **act_kwargs)
        self.speed_loss_weight = speed_loss_weight
        self._check_speed_factor_output()
        self.speed_head = nn.Linear(self.hidden_dim, 1)
        # ACT builds optimizer groups before this head exists.
        self._setup_optimizer_param_groups()

    def _check_speed_factor_output(self) -> None:
        """Require a single scalar CUSTOM_1D output for the speed factor."""
        if DataType.CUSTOM_1D not in self.output_data_types:
            raise ValueError(
                "ACTSpeed requires a CUSTOM_1D output. Select the "
                "speed_factor stream from the speedup-agent labels."
            )
        stats_list = self.output_dataset_statistics[DataType.CUSTOM_1D]
        if len(stats_list) != 1:
            raise ValueError(
                "ACTSpeed expects exactly one CUSTOM_1D output stream "
                f"(speed_factor), got {len(stats_list)}."
            )
        stats = cast(Custom1DDataStats, stats_list[0])
        width = len(stats.data.mean)
        if width != 1:
            raise ValueError(
                "ACTSpeed speed_factor must be a single float, "
                f"got CUSTOM_1D width {width}."
            )

    def _predict_speed(self, decoder_hidden: torch.Tensor) -> torch.Tensor:
        """Predict one raw speed factor per horizon step.

        Args:
            decoder_hidden: Decoder states with shape (B, T, hidden).

        Returns:
            torch.Tensor: Speed factors with shape (B, T, 1).
        """
        return self.speed_head(decoder_hidden)

    def _extra_outputs(
        self, decoder_hidden: torch.Tensor
    ) -> dict[DataType, list[BatchedNCData]]:
        """Return the speed factor as a CUSTOM_1D series.

        Args:
            decoder_hidden: Decoder states with shape (B, T, hidden).

        Returns:
            dict[DataType, list[BatchedNCData]]: One scalar series, shape
            (B, T, 1), aligned with the action horizon.
        """
        return {
            DataType.CUSTOM_1D: [
                BatchedCustom1DData(data=self._predict_speed(decoder_hidden))
            ]
        }

    def _extra_losses(
        self,
        decoder_hidden: torch.Tensor,
        batch: BatchedTrainingSamples,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Masked L1 between predicted and labelled speed factors.

        The factor is already the frequency multiplier, so it is not normalized.

        Args:
            decoder_hidden: Decoder states with shape (B, T, hidden).
            batch: Training batch. ``outputs[CUSTOM_1D][0].data`` is (B, T, 1).

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]: Weighted
            loss ``speed_l1_loss`` and the unweighted ``speed_l1`` metric.
        """
        prediction = self._predict_speed(decoder_hidden)
        target = cast(BatchedCustom1DData, batch.outputs[DataType.CUSTOM_1D][0]).data
        sensor_mask = batch.outputs_mask[DataType.CUSTOM_1D]
        if sensor_mask.ndim > 1:
            sensor_mask = sensor_mask[:, 0]
        weights = sensor_mask.to(dtype=prediction.dtype).view(-1, 1, 1)
        per_step = F.l1_loss(prediction, target, reduction="none")
        speed_l1 = (per_step * weights).sum() / torch.clamp(
            weights.sum() * prediction.shape[1], min=1.0
        )
        return (
            {"speed_l1_loss": self.speed_loss_weight * speed_l1},
            {"speed_l1": speed_l1},
        )

    @staticmethod
    def get_supported_output_data_types() -> set[DataType]:
        """Output types ACT supports, plus the speed-factor stream."""
        return ACT.get_supported_output_data_types() | {DataType.CUSTOM_1D}
