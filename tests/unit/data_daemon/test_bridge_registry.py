from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from neuracore.data_daemon import bridge

# The real registry calls, before the unit tests' fake registry replaces them.
_REAL_CALLS = {
    name: getattr(bridge, name)
    for name in (
        "connect_robot_row",
        "select_dataset_row",
        "dataset_row_for_cloud_id",
        "robot_row_state",
        "dataset_row_state",
    )
}


class _NativeUnavailable(RuntimeError):
    pass


class _NativeRefused(RuntimeError):
    pass


@pytest.fixture
def native(monkeypatch) -> MagicMock:
    native = MagicMock()
    native.RegistryUnavailableError = _NativeUnavailable
    native.RegistryRefusedError = _NativeRefused
    monkeypatch.setattr(bridge, "_load_native", lambda: native)
    monkeypatch.setattr(bridge, "ensure_daemon_running", lambda: None)
    for name, call in _REAL_CALLS.items():
        monkeypatch.setattr(bridge, name, call)
    return native


def test_connecting_a_robot_returns_its_row_index(native) -> None:
    native.connect_robot.return_value = 12

    index = bridge.connect_robot_row(
        org_id="org-1",
        name="arm",
        shared=False,
        instance=7,
        overwrite_urdf=True,
        package_path="/saved/package.zip",
    )

    assert index == 12
    native.connect_robot.assert_called_once_with(
        org_id="org-1",
        name="arm",
        shared=False,
        instance=7,
        overwrite_urdf=True,
        package_path="/saved/package.zip",
        timeout_s=bridge.REGISTRY_TIMEOUT_S,
    )


def test_selecting_a_dataset_returns_its_row_index(native) -> None:
    native.select_dataset.return_value = 4

    index = bridge.select_dataset_row(
        org_id="org-1",
        name="warehouse",
        shared=False,
        description="pick and place",
        tags=["shelf-a"],
    )

    assert index == 4
    native.select_dataset.assert_called_once_with(
        org_id="org-1",
        name="warehouse",
        shared=False,
        description="pick and place",
        tags=["shelf-a"],
        timeout_s=bridge.REGISTRY_TIMEOUT_S,
    )


def test_a_row_held_for_the_instance_limit_is_read_back(native) -> None:
    native.robot_state.return_value = SimpleNamespace(
        status="pending", cloud_id=None, reason="robot_instance_limit"
    )

    assert bridge.robot_row_state(12) == bridge.RowState(
        status="pending", cloud_id=None, reason="robot_instance_limit"
    )


def test_a_row_state_is_read_back(native) -> None:
    native.robot_state.return_value = SimpleNamespace(
        status="pending", cloud_id=None, reason="robot_archived"
    )
    native.dataset_state.return_value = None

    assert bridge.robot_row_state(12) == bridge.RowState(
        status="pending", cloud_id=None, reason="robot_archived"
    )
    native.robot_state.assert_called_once_with(
        robot_index=12, timeout_s=bridge.REGISTRY_TIMEOUT_S
    )
    assert bridge.dataset_row_state(4) is None


def test_native_errors_become_sdk_errors(native) -> None:
    native.connect_robot.side_effect = _NativeRefused("no organization is selected")
    native.select_dataset.side_effect = _NativeUnavailable("no answer")

    with pytest.raises(bridge.RegistryRefusedError, match="no organization"):
        bridge.connect_robot_row(
            org_id="",
            name="arm",
            shared=False,
            instance=0,
            overwrite_urdf=False,
            package_path=None,
        )
    with pytest.raises(bridge.RegistryUnavailableError):
        bridge.select_dataset_row(
            org_id="org-1",
            name="warehouse",
            shared=False,
            description=None,
            tags=[],
        )


def test_reading_a_row_state_never_starts_the_daemon(native, monkeypatch) -> None:
    started = []
    monkeypatch.setattr(bridge, "ensure_daemon_running", lambda: started.append(1))
    native.robot_state.return_value = None
    native.dataset_state.return_value = None

    bridge.robot_row_state(1)
    bridge.dataset_row_state(1)

    assert started == []


def test_a_dataset_read_from_the_server_gets_a_row_by_its_server_id(native) -> None:
    native.dataset_for_cloud_id.return_value = 9

    index = bridge.dataset_row_for_cloud_id(
        org_id="org-1", cloud_dataset_id="cloud-dataset-1"
    )

    assert index == 9
    native.dataset_for_cloud_id.assert_called_once_with(
        org_id="org-1",
        cloud_dataset_id="cloud-dataset-1",
        timeout_s=bridge.REGISTRY_TIMEOUT_S,
    )


def test_a_robot_package_is_sent_with_the_upload_timeout(native) -> None:
    bridge.send_robot_package(
        org_id="org-1",
        robot_id="robot-1",
        shared=True,
        has_urdf=False,
        overwrite_urdf=False,
        package_path="/saved/package.zip",
    )

    native.send_robot_package.assert_called_once_with(
        org_id="org-1",
        robot_id="robot-1",
        shared=True,
        has_urdf=False,
        overwrite_urdf=False,
        package_path="/saved/package.zip",
        timeout_s=bridge.PACKAGE_UPLOAD_TIMEOUT_S,
    )


@pytest.mark.parametrize(
    ("native_error", "sdk_error"),
    [
        (_NativeRefused("the server refused it"), bridge.RegistryRefusedError),
        (_NativeUnavailable("no answer"), bridge.RegistryUnavailableError),
    ],
)
def test_a_failed_robot_package_upload_raises(native, native_error, sdk_error) -> None:
    native.send_robot_package.side_effect = native_error

    with pytest.raises(sdk_error):
        bridge.send_robot_package(
            org_id="org-1",
            robot_id="robot-1",
            shared=False,
            has_urdf=False,
            overwrite_urdf=False,
            package_path="/saved/package.zip",
        )
