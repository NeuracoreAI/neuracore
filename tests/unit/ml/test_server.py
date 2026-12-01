"""Tests for server utility helpers."""

import json
import logging

import pytest
from neuracore_types import DataType, JointData, SynchronizedPoint

from neuracore.core.utils.server import (
    _parse_embodiment_description,
    setup_server_logging,
)


def test_parse_embodiment_description_restores_numeric_indices():
    """Parser should convert JSON string indices back to numeric ordering."""
    joint_names = [f"joint{i}" for i in range(12)]
    raw_description = json.dumps(
        {DataType.JOINT_POSITIONS.value: dict(enumerate(joint_names))}
    )

    embodiment_description = _parse_embodiment_description(raw_description)
    sync_point = SynchronizedPoint(
        data={
            DataType.JOINT_POSITIONS: {
                name: JointData(value=float(index))
                for index, name in enumerate(joint_names)
            }
        }
    )

    ordered = sync_point.order(embodiment_description)

    assert list(ordered.data[DataType.JOINT_POSITIONS]) == joint_names


@pytest.fixture
def isolated_loggers():
    root = logging.getLogger()
    neuracore_logger = logging.getLogger("neuracore")
    original_handlers = root.handlers[:]
    original_level = root.level
    original_neuracore_level = neuracore_logger.level
    # Detach rather than close, since force=True closes attached handlers.
    root.handlers.clear()
    yield root
    for handler in root.handlers:
        handler.close()
    root.handlers[:] = original_handlers
    root.setLevel(original_level)
    neuracore_logger.setLevel(original_neuracore_level)


def test_server_logging_writes_neuracore_debug_to_file_only(
    tmp_path, isolated_loggers, capsys
):
    log_path = tmp_path / "endpoint.log"
    setup_server_logging(log_level="info", log_file_path=str(log_path))

    logging.getLogger("neuracore.test").debug("neuracore debug")
    logging.getLogger("third_party").debug("third party debug")
    logging.getLogger("neuracore.test").info("neuracore info")
    for handler in isolated_loggers.handlers:
        handler.flush()

    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [(r["severity"], r["message"]) for r in records] == [
        ("DEBUG", "neuracore debug"),
        ("INFO", "neuracore info"),
    ]
    stderr = capsys.readouterr().err
    assert "neuracore info" in stderr
    assert "debug" not in stderr
