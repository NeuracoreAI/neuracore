"""Tests for observation-window frame selection and the live history cache."""

import pytest
import torch
from neuracore_types import DataType, JointData, SynchronizedPoint

from neuracore.ml.utils.observation_history import (
    ObservationHistory,
    current_frame_token_mask,
    current_views,
    left_repeat_to_horizon,
    observation_horizon_from_description,
)


def test_current_views_take_the_last_step_of_each_camera() -> None:
    views = [f"c{camera}t{step}" for camera in range(2) for step in range(3)]
    assert current_views(views, 2) == ["c0t2", "c1t2"]
    assert current_views(["c0", "c1"], 2) == ["c0", "c1"]


def test_current_views_reject_a_partial_camera_block() -> None:
    with pytest.raises(ValueError, match="multiple of 2"):
        current_views(["c0t0", "c0t1", "c1t0"], 2)


def test_current_frame_token_mask_is_not_a_suffix() -> None:
    tokens = 4
    cameras, steps = 2, 3
    length = cameras * steps * tokens + 5
    mask = torch.zeros(2, length, dtype=torch.bool)
    mask[:, : cameras * steps * tokens] = True
    kept = current_frame_token_mask(
        mask, num_cameras=cameras, time_steps=steps, tokens_per_frame=tokens
    )
    expected = torch.zeros_like(mask)
    expected[:, 8:12] = True
    expected[:, 20:24] = True
    assert torch.equal(kept, expected)

    suffix = torch.zeros_like(mask)
    suffix[:, 16:24] = True
    assert not torch.equal(kept, suffix)


def test_current_frame_token_mask_keeps_a_one_frame_window() -> None:
    mask = torch.zeros(1, 10, dtype=torch.bool)
    mask[:, :8] = True
    kept = current_frame_token_mask(
        mask, num_cameras=2, time_steps=1, tokens_per_frame=4
    )
    assert torch.equal(kept, mask)


def _point(timestamp: float, value: float = 0.0) -> SynchronizedPoint:
    return SynchronizedPoint(
        timestamp=timestamp,
        data={
            DataType.JOINT_POSITIONS: {
                "j0": JointData(timestamp=timestamp, value=value),
            }
        },
    )


def test_window_is_oldest_first_and_length_h_obs() -> None:
    history = ObservationHistory(horizon=3)
    history.append(_point(0.0, 1.0))
    history.append(_point(0.1, 2.0))
    history.append(_point(0.2, 3.0))

    window = history.window()

    assert len(window) == 3
    assert [float(point.timestamp) for point in window] == [0.0, 0.1, 0.2]
    assert float(window[0].data[DataType.JOINT_POSITIONS]["j0"].value) == 1.0
    assert float(window[-1].data[DataType.JOINT_POSITIONS]["j0"].value) == 3.0


def test_empty_cache_errors() -> None:
    history = ObservationHistory(horizon=2)
    with pytest.raises(ValueError, match="empty"):
        history.window()


def test_append_copies_the_point_so_later_mutation_is_ignored() -> None:
    history = ObservationHistory(horizon=1)
    point = _point(0.0, 1.0)
    history.append(point)
    point.data[DataType.JOINT_POSITIONS]["j0"].value = 99.0

    window = history.window()
    assert float(window[0].data[DataType.JOINT_POSITIONS]["j0"].value) == 1.0


def test_duplicate_timestamps_stay_in_arrival_order() -> None:
    history = ObservationHistory(horizon=2)
    history.append(_point(0.1, 1.0))
    history.append(_point(0.1, 2.0))
    window = history.window()
    values = [
        float(point.data[DataType.JOINT_POSITIONS]["j0"].value) for point in window
    ]
    assert values == [1.0, 2.0]


def test_window_is_a_copy() -> None:
    history = ObservationHistory(horizon=1)
    history.append(_point(0.0, 1.0))
    window = history.window()
    window[0].data[DataType.JOINT_POSITIONS]["j0"].value = 5.0
    again = history.window()
    assert float(again[0].data[DataType.JOINT_POSITIONS]["j0"].value) == 1.0


def test_left_repeat_to_horizon() -> None:
    points = [_point(0.2, 3.0)]
    padded = left_repeat_to_horizon(points, 3)
    assert len(padded) == 3
    assert padded[0] is padded[1] is padded[2]


def test_observation_horizon_from_old_archive() -> None:
    horizon, stride, frequency = observation_horizon_from_description(None)
    assert horizon == 1
    assert stride == 1
    assert frequency == 10.0


def test_window_samples_every_stride_ticks() -> None:
    history = ObservationHistory(horizon=3, stride=2)
    for index, value in enumerate((1.0, 2.0, 3.0, 4.0, 5.0), start=0):
        history.append(_point(0.1 * index, value))

    window = history.window()

    assert [float(point.timestamp) for point in window] == [0.0, 0.2, 0.4]
    values = [
        float(point.data[DataType.JOINT_POSITIONS]["j0"].value) for point in window
    ]
    assert values == [1.0, 3.0, 5.0]


def test_short_strided_window_repeats_the_oldest_frame() -> None:
    history = ObservationHistory(horizon=3, stride=2)
    history.append(_point(0.0, 1.0))
    history.append(_point(0.1, 2.0))
    history.append(_point(0.2, 3.0))

    window = history.window()
    values = [
        float(point.data[DataType.JOINT_POSITIONS]["j0"].value) for point in window
    ]
    assert values == [1.0, 1.0, 3.0]


def test_stride_must_be_at_least_one() -> None:
    with pytest.raises(ValueError, match="stride"):
        ObservationHistory(horizon=2, stride=0)


def test_window_follows_arrival_order() -> None:
    history = ObservationHistory(horizon=3)
    history.append(_point(0.2, 2.0))
    history.append(_point(0.0, 0.0))
    history.append(_point(0.1, 1.0))
    window = history.window()
    assert [float(point.timestamp) for point in window] == [0.2, 0.0, 0.1]


def test_window_repeats_oldest_until_full() -> None:
    history = ObservationHistory(horizon=3)
    history.append(_point(0.2, 3.0))
    window = history.window()
    assert len(window) == 3
    assert all(
        float(point.data[DataType.JOINT_POSITIONS]["j0"].value) == 3.0
        for point in window
    )


def test_reset_clears_the_cache() -> None:
    history = ObservationHistory(horizon=1)
    history.append(_point(0.0))
    history.reset()
    with pytest.raises(ValueError, match="empty"):
        history.window()
    assert history.ready is False
