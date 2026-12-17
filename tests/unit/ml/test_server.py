"""Tests for server utility helpers."""

import json
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from neuracore_types import DataType, JointData, SynchronizedPoint

from neuracore.core.const import PREDICT_ENDPOINT
from neuracore.core.utils.server import ModelServer, _parse_embodiment_description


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


def test_predict_route_accepts_a_json_array_of_sync_points():
    """The inference server body is a JSON array, including horizon 1."""
    server = ModelServer.__new__(ModelServer)
    server.policy_inference = MagicMock(return_value={})
    client = TestClient(server._create_app())
    point = SynchronizedPoint(
        data={DataType.JOINT_POSITIONS: {"joint1": JointData(value=0.1)}}
    )

    response = client.post(PREDICT_ENDPOINT, json=[point.model_dump(mode="json")])

    assert response.status_code == 200
    server.policy_inference.assert_called_once()
    called_points = server.policy_inference.call_args[0][0]
    assert len(called_points) == 1
    assert called_points[0].data[DataType.JOINT_POSITIONS]["joint1"].value == 0.1

    wrapped = client.post(
        PREDICT_ENDPOINT,
        json={"sync_points": [point.model_dump(mode="json")]},
    )
    assert wrapped.status_code == 422


def test_predict_route_accepts_a_single_sync_point():
    """Older clients post one SynchronizedPoint object."""
    server = ModelServer.__new__(ModelServer)
    server.policy_inference = MagicMock(return_value={})
    client = TestClient(server._create_app())
    point = SynchronizedPoint(
        data={DataType.JOINT_POSITIONS: {"joint1": JointData(value=0.1)}}
    )

    response = client.post(PREDICT_ENDPOINT, json=point.model_dump(mode="json"))

    assert response.status_code == 200
    called = server.policy_inference.call_args[0][0]
    assert isinstance(called, SynchronizedPoint)
    assert called.data[DataType.JOINT_POSITIONS]["joint1"].value == 0.1
