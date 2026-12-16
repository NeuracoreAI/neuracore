"""Frame selection inside an observation window."""

import pytest

from neuracore.ml.utils.observation_history import current_views


def test_current_views_take_the_last_step_of_each_camera() -> None:
    views = [f"c{camera}t{step}" for camera in range(2) for step in range(3)]
    assert current_views(views, 2) == ["c0t2", "c1t2"]
    assert current_views(["c0", "c1"], 2) == ["c0", "c1"]


def test_current_views_reject_a_partial_camera_block() -> None:
    with pytest.raises(ValueError, match="multiple of 2"):
        current_views(["c0t0", "c0t1", "c1t0"], 2)
