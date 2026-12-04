"""Tests for the dummy embodiment names used by algorithm validation."""

from neuracore_types import DataType

from neuracore.ml.datasets.pytorch_dummy_dataset import MAX_LEN_PER_DATA_TYPE
from neuracore.ml.utils.validate import _indexed_names


def test_done_gets_a_single_name():
    assert _indexed_names(DataType.DONE) == {0: "DONE_0"}


def test_other_data_types_get_every_slot():
    names = _indexed_names(DataType.JOINT_POSITIONS)

    assert len(names) == MAX_LEN_PER_DATA_TYPE
    assert names[0] == f"{DataType.JOINT_POSITIONS.value}_0"
