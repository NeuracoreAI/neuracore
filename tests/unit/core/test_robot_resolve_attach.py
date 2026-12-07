from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from neuracore.api import core as api_core
from neuracore.api.globals import GlobalSingleton
from neuracore.core import robot as robot_module
from neuracore.core.const import API_URL
from neuracore.core.exceptions import RobotArchivedError, RobotError
from neuracore.data_daemon import bridge

ORG_ID = "test-org-id"
ROBOT_ID = "robot-id-1"
ROBOT_NAME = "robot"
ROBOTS_URL = f"{API_URL}/org/{ORG_ID}/robots"
RESOLVE_URL = f"{ROBOTS_URL}/resolve"


@pytest.fixture
def clean_registry():
    robots = dict(robot_module._robots)
    name_mapping = dict(robot_module._robot_name_id_mapping)
    yield
    robot_module._robots.clear()
    robot_module._robots.update(robots)
    robot_module._robot_name_id_mapping.clear()
    robot_module._robot_name_id_mapping.update(name_mapping)


@pytest.fixture
def send_robot_package(monkeypatch) -> Mock:
    send = Mock(return_value=None)
    monkeypatch.setattr(bridge, "send_robot_package", send)
    return send


def _resolves_to(mock_auth_requests, *, has_urdf: bool):
    return mock_auth_requests.post(
        RESOLVE_URL,
        json={"robot_id": ROBOT_ID, "has_urdf": has_urdf, "archived": False},
    )


@pytest.mark.usefixtures("mock_login", "clean_registry")
class TestResolve:
    def test_resolves_the_robot_without_an_instance_or_robot_row(
        self, mock_auth_requests, fake_registry, send_robot_package
    ):
        _resolves_to(mock_auth_requests, has_urdf=False)
        instance_registration = mock_auth_requests.post(ROBOTS_URL, json={})
        registry_before = dict(robot_module._robots)

        robot = robot_module.resolve(ROBOT_NAME, shared=True)

        last = mock_auth_requests.request_history[-1]
        assert last.path.endswith(f"/org/{ORG_ID}/robots/resolve")
        assert "is_shared=true" in last.query
        assert last.json() == {"name": ROBOT_NAME}
        assert not instance_registration.called
        assert fake_registry.robot_specs == []
        assert robot.id == ROBOT_ID
        assert robot.instance is None
        assert robot_module._robots == registry_before
        send_robot_package.assert_not_called()

    def test_the_daemon_uploads_the_package_the_server_lacks(
        self, mock_auth_requests, fake_registry, send_robot_package, mock_urdf
    ):
        _resolves_to(mock_auth_requests, has_urdf=False)

        robot_module.resolve(ROBOT_NAME, urdf_path=mock_urdf, shared=True)

        send_robot_package.assert_called_once()
        kwargs = send_robot_package.call_args.kwargs
        package_path = Path(kwargs.pop("package_path"))
        assert kwargs == dict(
            org_id=ORG_ID,
            robot_id=ROBOT_ID,
            shared=True,
            has_urdf=False,
            overwrite_urdf=False,
        )
        assert package_path.is_file()
        assert package_path.parent.name == ".robot_packages"
        assert fake_registry.robot_specs == []

    def test_a_urdf_the_server_has_is_not_sent_again(
        self, mock_auth_requests, send_robot_package, mock_urdf
    ):
        _resolves_to(mock_auth_requests, has_urdf=True)

        robot_module.resolve(ROBOT_NAME, urdf_path=mock_urdf)

        send_robot_package.assert_not_called()

    def test_overwrite_sends_the_package_even_if_the_server_has_one(
        self, mock_auth_requests, send_robot_package, mock_urdf
    ):
        _resolves_to(mock_auth_requests, has_urdf=True)

        robot_module.resolve(ROBOT_NAME, urdf_path=mock_urdf, overwrite=True)

        kwargs = send_robot_package.call_args.kwargs
        assert kwargs["has_urdf"] is True
        assert kwargs["overwrite_urdf"] is True

    @pytest.mark.parametrize(
        "error",
        [
            bridge.RegistryRefusedError("the server refused the package"),
            bridge.RegistryUnavailableError("the daemon did not answer"),
        ],
    )
    def test_a_failed_upload_raises(
        self, mock_auth_requests, send_robot_package, mock_urdf, error
    ):
        _resolves_to(mock_auth_requests, has_urdf=False)
        send_robot_package.side_effect = error

        with pytest.raises(RobotError, match="URDF package") as raised:
            robot_module.resolve(ROBOT_NAME, urdf_path=mock_urdf)

        assert raised.value.__cause__ is error

    def test_an_archived_robot_raises(self, mock_auth_requests, send_robot_package):
        mock_auth_requests.post(
            RESOLVE_URL,
            status_code=409,
            json={"detail": {"error_type": "ROBOT_ARCHIVED", "message": "archived"}},
        )

        with pytest.raises(RobotArchivedError):
            robot_module.resolve(ROBOT_NAME)
        send_robot_package.assert_not_called()

    def test_a_forbidden_organization_raises(self, mock_auth_requests):
        mock_auth_requests.post(RESOLVE_URL, status_code=403, json={})

        with pytest.raises(RobotError, match="no organisation selected"):
            robot_module.resolve(ROBOT_NAME)


@pytest.mark.usefixtures("mock_login", "clean_registry")
def test_init_still_connects_through_a_robot_row(
    mock_auth_requests, fake_registry, send_robot_package
):
    resolve = _resolves_to(mock_auth_requests, has_urdf=False)

    robot = robot_module.init(ROBOT_NAME, instance=3)

    assert [spec["instance"] for spec in fake_registry.robot_specs] == [3]
    assert robot.id == f"cloud-robot-{ROBOT_NAME}"
    assert not resolve.called
    send_robot_package.assert_not_called()


@pytest.mark.usefixtures("clean_registry")
class TestAttach:
    def test_creates_an_instance_free_handle_without_contacting_the_server(
        self, requests_mock, fake_registry
    ):
        registry_before = dict(robot_module._robots)
        names_before = dict(robot_module._robot_name_id_mapping)

        robot = robot_module.attach(ROBOT_NAME, ROBOT_ID, shared=True)

        assert requests_mock.request_history == []
        assert fake_registry.robot_specs == []
        assert robot.id == ROBOT_ID
        assert robot.shared is True
        assert robot.instance is None
        assert robot_module._robots == registry_before
        assert robot_module._robot_name_id_mapping == names_before
        with pytest.raises(RobotError):
            robot_module.get_robot(ROBOT_NAME, 0)

    @pytest.mark.parametrize(
        ("robot_name", "robot_id"), [("", ROBOT_ID), (ROBOT_NAME, "")]
    )
    def test_requires_a_name_and_an_id(self, robot_name, robot_id):
        with pytest.raises(ValueError):
            robot_module.attach(robot_name, robot_id, shared=False)

    def test_an_attached_handle_is_active_and_shares_no_live_data(
        self, monkeypatch, reset_neuracore
    ):
        orchestrator = Mock()
        daemon_started = Mock()
        monkeypatch.setattr(api_core, "StreamManagerOrchestrator", lambda: orchestrator)
        monkeypatch.setattr(api_core, "ensure_daemon_running", daemon_started)

        robot = api_core._attach_robot(ROBOT_NAME, ROBOT_ID, shared=False)

        assert GlobalSingleton()._active_robot is robot
        daemon_started.assert_called_once_with()
        orchestrator.get_provider_manager.assert_not_called()
        robot.id = None


def test_resolve_requires_a_name():
    with pytest.raises(ValueError):
        robot_module.resolve("")
