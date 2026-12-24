"""Frame selection inside an observation window."""

import pytest
import torch

from neuracore.ml.utils.observation_history import (
    current_frame_token_mask,
    current_views,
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
