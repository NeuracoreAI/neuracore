"""The bridge passes lifecycle timestamps to the daemon in microseconds."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from neuracore.data_daemon import bridge

TIMESTAMP_US = 12_500_000
ROBOT_INDEX = 1
ROBOT_INSTANCE = 2
ROBOT_SOURCE = bridge.RobotInstanceSource(ROBOT_INDEX, ROBOT_INSTANCE)
IMPORT_SOURCE = bridge.ImportItemSource("session-1", "episode-0")


@pytest.fixture
def native(monkeypatch) -> MagicMock:
    native_module = MagicMock()
    monkeypatch.setattr(bridge, "_load_native", lambda: native_module)
    monkeypatch.setattr(bridge, "ensure_daemon_running", lambda: None)
    return native_module


def _native_handle(native: MagicMock, source: bridge.RecordingSource) -> MagicMock:
    if isinstance(source, bridge.ImportItemSource):
        return native.RecordingSource.import_item.return_value
    return native.RecordingSource.robot_instance.return_value


def test_start_recording_sends_microseconds(native: MagicMock) -> None:
    bridge.RecordingContext().start_recording(ROBOT_SOURCE, timestamp_us=TIMESTAMP_US)

    native.RecordingSource.robot_instance.assert_called_once_with(
        ROBOT_INDEX, ROBOT_INSTANCE
    )
    native.start_recording.assert_called_once_with(
        native.RecordingSource.robot_instance.return_value,
        None,
        None,
        None,
        TIMESTAMP_US,
        None,
    )


def test_an_import_item_starts_with_the_org_it_was_started_in(
    native: MagicMock,
) -> None:
    bridge.RecordingContext().start_recording(
        IMPORT_SOURCE,
        dataset_index=4,
        timestamp_us=TIMESTAMP_US,
        import_org_id="org-1",
    )

    native.RecordingSource.import_item.assert_called_once_with(
        "session-1", "episode-0", IMPORT_SOURCE.attempt
    )
    native.RecordingSource.robot_instance.assert_not_called()
    native.start_recording.assert_called_once_with(
        native.RecordingSource.import_item.return_value,
        None,
        4,
        None,
        TIMESTAMP_US,
        "org-1",
    )


@pytest.mark.parametrize("source", [ROBOT_SOURCE, IMPORT_SOURCE])
@pytest.mark.parametrize(
    ("operation", "trailing_args"),
    [("stop_recording", ([],)), ("cancel_recording", ())],
)
def test_stop_and_cancel_send_microseconds_for_the_bound_source(
    native: MagicMock,
    operation: str,
    trailing_args: tuple,
    source: bridge.RecordingSource,
) -> None:
    context = bridge.RecordingContext()
    context.bind_source(source)

    getattr(context, operation)(TIMESTAMP_US)

    getattr(native, operation).assert_called_once_with(
        _native_handle(native, source), TIMESTAMP_US, *trailing_args
    )


@pytest.mark.parametrize("operation", ["stop_recording", "cancel_recording"])
def test_an_unbound_context_does_not_reach_the_daemon(
    native: MagicMock, operation: str
) -> None:
    getattr(bridge.RecordingContext(), operation)(TIMESTAMP_US)

    getattr(native, operation).assert_not_called()


def test_rebinding_the_same_source_reuses_its_native_handle(
    native: MagicMock,
) -> None:
    context = bridge.RecordingContext()
    context.bind_source(bridge.RobotInstanceSource(ROBOT_INDEX, ROBOT_INSTANCE))
    context.bind_source(bridge.RobotInstanceSource(ROBOT_INDEX, ROBOT_INSTANCE))

    native.RecordingSource.robot_instance.assert_called_once()
    assert context.source == ROBOT_SOURCE


@pytest.mark.parametrize(
    "build",
    [
        lambda: bridge.ImportItemSource("", "episode-0"),
        lambda: bridge.ImportItemSource("session-1", ""),
        lambda: bridge.ImportItemSource("session-1", "episode-0", ""),
    ],
)
def test_an_import_source_needs_every_identifier(build) -> None:
    with pytest.raises(ValueError):
        build()


def test_each_import_source_is_a_separate_attempt() -> None:
    first = bridge.ImportItemSource("session-1", "episode-0")
    second = bridge.ImportItemSource("session-1", "episode-0")

    assert first.attempt != second.attempt
    assert first != second


def test_one_import_attempt_keeps_its_token_from_start_to_stop_and_query(
    native: MagicMock,
) -> None:
    source = bridge.ImportItemSource("session-1", "episode-0")
    context = bridge.RecordingContext()
    context.start_recording(source, timestamp_us=TIMESTAMP_US, import_org_id="org-1")
    context.stop_recording(TIMESTAMP_US)
    native.recording_state.return_value = None
    with pytest.raises(bridge.RecordingStateUnavailableError):
        bridge.query_recording_state(source)

    expected = ("session-1", "episode-0", source.attempt)
    assert [c.args for c in native.RecordingSource.import_item.call_args_list] == [
        expected,
        expected,
    ]
    handle = native.RecordingSource.import_item.return_value
    assert native.start_recording.call_args.args[0] is handle
    assert native.stop_recording.call_args.args[0] is handle
