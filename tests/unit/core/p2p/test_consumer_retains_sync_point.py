"""Samples already received survive a connection being replaced."""

import asyncio
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from neuracore_types import DataType, JointData, LanguageData, SynchronizedPoint

from neuracore.core.streaming.p2p.consumer.client_consumer_stream_manager import (
    RETAINED_SAMPLE_KEEP_S,
    ClientConsumerStreamManager,
)
from neuracore.core.streaming.p2p.enabled_manager import EnabledManager


def _sync_point(
    timestamp_us: int,
    *,
    joint: float | None = None,
    text: str | None = None,
) -> SynchronizedPoint:
    data: dict = {}
    if joint is not None:
        data[DataType.JOINT_POSITIONS] = {
            "arm": JointData(timestamp_us=timestamp_us, value=joint)
        }
    if text is not None:
        data[DataType.LANGUAGE] = {
            "instruction": LanguageData(timestamp_us=timestamp_us, text=text)
        }
    return SynchronizedPoint(timestamp_us=timestamp_us, data=data)


class _Connection:
    """Stand-in for a peer connection that only stores a sync point."""

    def __init__(
        self,
        remote_stream_id: str,
        data: SynchronizedPoint,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.remote_stream_id = remote_stream_id
        self.data = data
        self.closed = False
        self.enabled_manager = (
            EnabledManager(True, loop=loop) if loop is not None else MagicMock()
        )

    def get_latest_data(self) -> SynchronizedPoint:
        return self.data

    def close(self) -> None:
        self.closed = True
        self.enabled_manager.disable()


def _manager() -> ClientConsumerStreamManager:
    manager = ClientConsumerStreamManager.__new__(ClientConsumerStreamManager)
    manager.connections = {}
    manager._retained_data = {}
    manager._retained_at = {}
    return manager


def test_replacing_a_connection_keeps_samples_already_received() -> None:
    """A new empty connection must not wipe what the old one already delivered."""
    manager = _manager()
    original = _Connection("joint-node", _sync_point(1_000, joint=0.5, text="pick"))
    manager.connections["c1"] = original

    assert manager.get_latest_data()[DataType.JOINT_POSITIONS]["arm"].value == 0.5

    asyncio.run(manager.remove_connection("c1"))
    assert original.closed
    assert "c1" not in manager.connections

    # The replacement has not delivered anything yet.
    manager.connections["c2"] = _Connection("joint-node", SynchronizedPoint())
    kept = manager.get_latest_data()
    assert kept[DataType.JOINT_POSITIONS]["arm"].value == 0.5
    assert kept[DataType.LANGUAGE]["instruction"].text == "pick"

    # A newer sample overrides its own key and leaves the other modality.
    manager.connections["c2"].data = _sync_point(2_000, joint=0.9)
    updated = manager.get_latest_data()
    assert updated[DataType.JOINT_POSITIONS]["arm"].value == 0.9
    assert updated[DataType.LANGUAGE]["instruction"].text == "pick"


def test_replacing_one_node_keeps_a_node_that_stayed_up() -> None:
    manager = _manager()
    manager.connections["joints"] = _Connection(
        "joint-node", _sync_point(1_000, joint=0.25)
    )
    manager.connections["camera"] = _Connection(
        "camera-node", _sync_point(1_000, text="frame")
    )

    asyncio.run(manager.remove_connection("joints"))
    manager.connections["joints-new"] = _Connection("joint-node", SynchronizedPoint())

    kept = manager.get_latest_data()
    assert kept[DataType.JOINT_POSITIONS]["arm"].value == 0.25
    assert kept[DataType.LANGUAGE]["instruction"].text == "frame"


def test_forgetting_a_remote_drops_samples_kept_from_it() -> None:
    manager = _manager()
    manager.connections["joints"] = _Connection(
        "joint-node", _sync_point(1_000, joint=0.25)
    )
    manager.connections["camera"] = _Connection(
        "camera-node", _sync_point(1_000, text="frame")
    )
    manager.get_latest_data()

    asyncio.run(manager.forget_remote("joint-node"))

    kept = manager.get_latest_data()
    assert DataType.JOINT_POSITIONS not in kept.data
    assert kept[DataType.LANGUAGE]["instruction"].text == "frame"
    assert "joints" not in manager.connections
    assert "camera" in manager.connections


@pytest.mark.asyncio
async def test_peer_close_keeps_samples_already_received() -> None:
    """The close callback, not only remove_connection, has to keep the samples."""
    manager = _manager()
    manager.local_stream_id = "local"
    manager.signalling = lambda: None
    manager._current_track_information = None
    manager.client_session = MagicMock()
    manager.org_id = "org"
    manager.loop = asyncio.get_running_loop()
    manager.auth = MagicMock()

    async def _ice_config(_: Any) -> MagicMock:
        return MagicMock()

    manager._get_ice_config = _ice_config  # type: ignore[method-assign]

    created: list[_Connection] = []

    def _build(**kwargs: Any) -> _Connection:
        connection = _Connection(
            kwargs["remote_stream_id"],
            _sync_point(1_000, joint=0.4, text="hold"),
            loop=asyncio.get_running_loop(),
        )
        created.append(connection)
        return connection

    module = "neuracore.core.streaming.p2p.consumer.client_consumer_stream_manager"
    with patch(f"{module}.PeerToPeerConsumerConnection", side_effect=_build):
        await manager.create_new_connection("joint-node", "c1", MagicMock())

    created[0].enabled_manager.disable()

    assert "c1" not in manager.connections
    kept = manager.get_latest_data()
    assert kept[DataType.JOINT_POSITIONS]["arm"].value == 0.4
    assert kept[DataType.LANGUAGE]["instruction"].text == "hold"


def test_retained_samples_expire_when_the_replacement_sends_nothing() -> None:
    """A replaced link is not kept longer than a minute without new samples."""
    manager = _manager()
    manager.connections["c1"] = _Connection(
        "joint-node", _sync_point(1_000, joint=0.5, text="pick")
    )
    manager.get_latest_data()
    asyncio.run(manager.remove_connection("c1"))
    manager.connections["c2"] = _Connection("joint-node", SynchronizedPoint())

    manager._retained_at["joint-node"] -= RETAINED_SAMPLE_KEEP_S
    assert not manager.get_latest_data().data


def test_a_newer_sample_restarts_how_long_the_other_keys_are_kept() -> None:
    manager = _manager()
    manager.connections["c1"] = _Connection(
        "joint-node", _sync_point(1_000, joint=0.5, text="pick")
    )
    manager.get_latest_data()
    asyncio.run(manager.remove_connection("c1"))
    replacement = _Connection("joint-node", SynchronizedPoint())
    manager.connections["c2"] = replacement

    manager._retained_at["joint-node"] -= RETAINED_SAMPLE_KEEP_S - 1
    replacement.data = _sync_point(2_000, joint=0.9)
    updated = manager.get_latest_data()
    assert updated[DataType.JOINT_POSITIONS]["arm"].value == 0.9
    assert updated[DataType.LANGUAGE]["instruction"].text == "pick"

    # The link drops again. The sample just received starts a new minute.
    asyncio.run(manager.remove_connection("c2"))
    manager._retained_at["joint-node"] -= RETAINED_SAMPLE_KEEP_S
    assert not manager.get_latest_data().data


def test_a_connected_node_is_kept_when_a_replaced_one_expires() -> None:
    manager = _manager()
    manager.connections["joints"] = _Connection(
        "joint-node", _sync_point(1_000, joint=0.25)
    )
    manager.connections["camera"] = _Connection(
        "camera-node", _sync_point(1_000, text="frame")
    )
    manager.get_latest_data()
    asyncio.run(manager.remove_connection("joints"))

    for remote_stream_id in ("joint-node", "camera-node"):
        manager._retained_at[remote_stream_id] -= RETAINED_SAMPLE_KEEP_S
    kept = manager.get_latest_data()
    assert DataType.JOINT_POSITIONS not in kept.data
    assert kept[DataType.LANGUAGE]["instruction"].text == "frame"
