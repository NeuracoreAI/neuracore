import pytest
from neuracore_types import DataType

from neuracore.core.utils.synthesized_done import (
    SYNTHESIZED_DONE_SENSOR_NAME,
    validate_synthesize_done_tail_s,
    with_synthesized_done,
)


def test_with_synthesized_done_adds_done_when_missing():
    embodiment = {DataType.JOINT_POSITIONS: {0: "joint1"}}

    assert with_synthesized_done(embodiment) == {
        DataType.JOINT_POSITIONS: {0: "joint1"},
        DataType.DONE: {0: SYNTHESIZED_DONE_SENSOR_NAME},
    }
    assert DataType.DONE not in embodiment


def test_with_synthesized_done_keeps_a_logged_done():
    embodiment = {DataType.DONE: {0: "logged_done"}}

    assert with_synthesized_done(embodiment) == embodiment


@pytest.mark.parametrize(
    ("tail_s", "frequency"), [(None, 10), (0.2, 10), (0.5, 10), (0.01, 0)]
)
def test_validate_synthesize_done_tail_s_accepts(tail_s, frequency):
    validate_synthesize_done_tail_s(tail_s, frequency)


@pytest.mark.parametrize(
    ("tail_s", "frequency", "match"),
    [
        (0, 10, "positive"),
        (-1.0, 10, "positive"),
        (0.15, 10, "fewer than 2 frames at 10 Hz. Use at least 0.2 seconds"),
    ],
)
def test_validate_synthesize_done_tail_s_rejects(tail_s, frequency, match):
    with pytest.raises(ValueError, match=match):
        validate_synthesize_done_tail_s(tail_s, frequency)
