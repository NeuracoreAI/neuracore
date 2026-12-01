"""Tests for the done flag helpers on NeuracoreModel."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from neuracore_types import (
    BatchedDoneData,
    BatchedNCData,
    DataItemStats,
    DataType,
    DoneDataStats,
    GPUType,
    ModelInitDescription,
)

from neuracore.ml import (
    BatchedInferenceInputs,
    BatchedTrainingOutputs,
    BatchedTrainingSamples,
    NeuracoreModel,
)
from neuracore.ml.core.neuracore_model import MAX_DONE_POS_WEIGHT


class DoneModel(NeuracoreModel):
    @staticmethod
    def get_supported_gpus() -> frozenset[GPUType]:
        return frozenset({GPUType.NVIDIA_TESLA_V100})

    @staticmethod
    def get_supported_input_data_types() -> set[DataType]:
        return {DataType.JOINT_POSITIONS}

    @staticmethod
    def get_supported_output_data_types() -> set[DataType]:
        return {DataType.JOINT_TARGET_POSITIONS, DataType.DONE}

    def forward(
        self, batch: BatchedInferenceInputs
    ) -> dict[DataType, list[BatchedNCData]]:
        return {}

    def training_step(self, batch: BatchedTrainingSamples) -> BatchedTrainingOutputs:
        raise NotImplementedError

    def configure_optimizers(self) -> list:
        return []


def _done_stats(positive_rate: float) -> DoneDataStats:
    return DoneDataStats(done=DataItemStats(mean=np.array([positive_rate])))


def _model(done_stats: list[DoneDataStats]) -> DoneModel:
    return DoneModel(
        ModelInitDescription(
            input_data_types={DataType.JOINT_POSITIONS},
            output_data_types={DataType.JOINT_TARGET_POSITIONS, DataType.DONE},
            input_dataset_statistics={DataType.JOINT_POSITIONS: []},
            output_dataset_statistics={
                DataType.JOINT_TARGET_POSITIONS: [],
                DataType.DONE: done_stats,
            },
            output_prediction_horizon=3,
        )
    )


def _batch(done: torch.Tensor, mask: torch.Tensor) -> BatchedTrainingSamples:
    return BatchedTrainingSamples(
        inputs={},
        inputs_mask={},
        outputs={DataType.DONE: [BatchedDoneData(done=done)]},
        outputs_mask={DataType.DONE: mask},
        batch_size=done.shape[0],
    )


def test_done_follows_the_actions_in_the_output_order():
    model = _model([_done_stats(0.1)])

    assert model.ordered_output_data_types == [
        DataType.JOINT_TARGET_POSITIONS,
        DataType.DONE,
    ]


def test_pos_weight_balances_the_positive_rate():
    model = _model([_done_stats(0.2)])

    assert model._done_pos_weight() == pytest.approx(torch.tensor([4.0]))


def test_pos_weight_is_capped():
    model = _model([_done_stats(0.001)])

    assert model._done_pos_weight() == pytest.approx(
        torch.tensor([MAX_DONE_POS_WEIGHT])
    )
    assert model._done_pos_weight(max_pos_weight=10.0) == pytest.approx(
        torch.tensor([10.0])
    )


@pytest.mark.parametrize("count", [0, 2])
def test_pos_weight_requires_exactly_one_done_flag(count):
    model = _model([_done_stats(0.1)] * count)

    with pytest.raises(ValueError, match="exactly one done flag"):
        model._done_pos_weight()


def test_current_targets_and_mask_use_the_first_step():
    # Batch of 2, horizon of 3: only step 0 is the current step.
    done = torch.tensor([[[0.0], [1.0], [1.0]], [[1.0], [1.0], [1.0]]])
    mask = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    batch = _batch(done, mask)
    model = _model([_done_stats(0.1)])

    targets = model._current_done_targets(batch, torch.zeros(2, 1, 1))

    assert targets.shape == (2, 1, 1)
    assert targets.flatten().tolist() == [0.0, 1.0]
    assert model._build_done_mask(batch).tolist() == [[1.0], [0.0]]


def test_missing_done_labels_give_zero_targets_and_mask():
    model = _model([_done_stats(0.1)])
    batch = BatchedTrainingSamples(
        inputs={}, inputs_mask={}, outputs={}, outputs_mask={}, batch_size=2
    )
    logits = torch.ones(2, 1, 1)

    assert torch.equal(model._current_done_targets(batch, logits), torch.zeros(2, 1, 1))
    assert torch.equal(model._build_done_mask(batch), torch.zeros(2, 1))


def test_bce_loss_ignores_masked_samples():
    logits = torch.tensor([[[2.0]], [[-1.0]], [[5.0]]])
    targets = torch.tensor([[[1.0]], [[0.0]], [[0.0]]])
    mask = torch.tensor([[1.0], [1.0], [0.0]])
    pos_weight = torch.tensor([3.0])

    loss = NeuracoreModel._done_bce_loss(logits, targets, mask, pos_weight)

    expected = F.binary_cross_entropy_with_logits(
        logits[:2], targets[:2], pos_weight=pos_weight
    )
    assert loss == pytest.approx(expected.item())


def test_classification_metrics_count_unmasked_samples():
    # Predictions: done, done, not done, done (masked out).
    logits = torch.tensor([[[1.0]], [[0.5]], [[-1.0]], [[3.0]]])
    targets = torch.tensor([[[1.0]], [[0.0]], [[1.0]], [[0.0]]])
    mask = torch.tensor([[1.0], [1.0], [1.0], [0.0]])

    metrics = NeuracoreModel._done_classification_metrics(logits, targets, mask)

    assert metrics["done_accuracy"].item() == pytest.approx(1 / 3)
    assert metrics["done_precision"].item() == pytest.approx(1 / 2)
    assert metrics["done_recall"].item() == pytest.approx(1 / 2)


def test_classification_metrics_report_zero_for_empty_denominators():
    logits = torch.full((2, 1, 1), -1.0)
    targets = torch.zeros(2, 1, 1)
    mask = torch.ones(2, 1)

    metrics = NeuracoreModel._done_classification_metrics(logits, targets, mask)

    assert metrics["done_accuracy"].item() == pytest.approx(1.0)
    assert metrics["done_precision"].item() == 0.0
    assert metrics["done_recall"].item() == 0.0


def test_loss_and_metrics_match_the_inline_algorithm_code():
    torch.manual_seed(0)
    done = (torch.rand(4, 3, 1) > 0.5).float()
    mask = torch.tensor([[1.0] * 3, [1.0] * 3, [0.0] * 3, [1.0] * 3])
    logits = torch.randn(4, 1, 1)
    model = _model([_done_stats(0.25)])
    pos_weight = model._done_pos_weight()

    loss, metrics = model._done_loss_and_metrics(_batch(done, mask), logits, pos_weight)

    # The code each done algorithm carried before these helpers existed.
    targets = done[:, :1]
    current_mask = mask[:, :1]
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    expected = (bce * current_mask.unsqueeze(1)).sum() / current_mask.sum()
    assert loss.item() == pytest.approx(expected.item())
    assert metrics["done_bce_loss"] is loss
    assert set(metrics) == {
        "done_bce_loss",
        "done_accuracy",
        "done_precision",
        "done_recall",
    }


def test_done_mlp_maps_features_to_one_logit():
    mlp = NeuracoreModel._build_done_mlp(input_dim=8, hidden_dim=4, dropout=0.0)

    assert mlp(torch.randn(5, 8)).shape == (5, 1)


def test_zero_init_linear_starts_at_zero():
    layer = NeuracoreModel._zero_init_linear(6)

    assert torch.equal(layer(torch.randn(3, 6)), torch.zeros(3, 1))


def test_attention_pool_starts_as_a_uniform_average():
    tokens = torch.randn(2, 5, 4)
    score = NeuracoreModel._zero_init_linear(4)

    pooled = NeuracoreModel._attention_pool(tokens, score)

    assert torch.allclose(pooled, tokens.mean(dim=1), atol=1e-6)


def test_attention_pool_skips_masked_tokens():
    tokens = torch.randn(2, 5, 4)
    score = NeuracoreModel._zero_init_linear(4)
    mask = torch.tensor([[True, True, False, False, False]] * 2)

    pooled = NeuracoreModel._attention_pool(tokens, score, mask=mask)

    assert torch.allclose(pooled, tokens[:, :2].mean(dim=1), atol=1e-6)


def test_attention_pool_scores_with_the_offset_but_pools_the_tokens():
    tokens = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    offset = torch.tensor([[[100.0, 0.0], [0.0, 0.0]]])
    score = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        score.weight.copy_(torch.tensor([[1.0, 0.0]]))

    pooled = NeuracoreModel._attention_pool(tokens, score, score_offset=offset)

    # The offset pushes all weight onto the first token, whose value is pooled.
    assert torch.allclose(pooled, torch.tensor([[1.0, 0.0]]), atol=1e-6)


def test_proprio_slices_pick_joints_and_gripper():
    proprio_dims = {
        DataType.JOINT_POSITIONS: (0, 7),
        DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS: (7, 8),
        DataType.JOINT_VELOCITIES: (8, 15),
    }

    assert NeuracoreModel._done_proprio_slices(proprio_dims) == [(0, 7), (7, 8)]


def test_proprio_slices_require_joints_or_gripper():
    with pytest.raises(ValueError, match="done_use_proprio"):
        NeuracoreModel._done_proprio_slices({DataType.JOINT_VELOCITIES: (0, 7)})


def test_proprio_features_select_and_detach():
    state = torch.arange(10.0).reshape(1, 10).requires_grad_()

    features = NeuracoreModel._done_proprio_features(
        state,
        [(0, 2), (5, 6)],
        batch_size=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
        detach=True,
    )

    assert features.tolist() == [[0.0, 1.0, 5.0]]
    assert not features.requires_grad


def test_missing_proprio_reads_as_zeros():
    features = NeuracoreModel._done_proprio_features(
        None,
        [(0, 2), (5, 6)],
        batch_size=3,
        device=torch.device("cpu"),
        dtype=torch.float32,
        detach=False,
    )

    assert torch.equal(features, torch.zeros(3, 3))
