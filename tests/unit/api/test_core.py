import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import requests
import requests_mock

import neuracore as nc
from neuracore.api import core as api_core
from neuracore.api.globals import GlobalSingleton
from neuracore.core.auth import Auth, get_auth
from neuracore.core.config.config_manager import get_config_manager
from neuracore.core.const import API_URL
from neuracore.core.exceptions import (
    AuthenticationError,
    RobotArchivedError,
    RobotError,
    ServerUnreachableError,
    VersionMismatchError,
)
from neuracore.core.robot import Robot
from neuracore.data_daemon import bridge as recording_context
from neuracore.data_daemon.daemon_control import DaemonLifecycleError

ARCHIVED_ROBOT_ERROR = (
    "Robot 'test_robot' is archived. Unarchive it on the Archived Robots "
    "page of the Neuracore dashboard, then connect again."
)


def test_login_with_api_key(temp_config_dir, monkeypatch):
    """Test login functionality."""
    # Create mock requests
    with requests_mock.Mocker() as m:
        # Mock the authentication endpoint to match the API_URL
        m.post(
            f"{API_URL}/auth/verify-api-key",
            json={"access_token": "test_token"},
            status_code=200,
        )
        m.get(f"{API_URL}/auth/verify-version", status_code=200)

        # Perform login
        nc.login("test_api_key")

        # Check config file was created
        config_file = temp_config_dir / "config.json"
        assert config_file.exists()

        # Verify config contents
        with open(config_file) as f:
            config = json.load(f)
            assert config["api_key"] == "test_api_key"

    # Verify authentication state
    auth = get_auth()
    assert auth.is_authenticated
    assert auth.access_token == "test_token"


def test_logout(temp_config_dir, monkeypatch):
    """Test logout functionality."""
    # Create a dummy config directory
    config_file = temp_config_dir / "config.json"

    # Write initial config
    with open(config_file, "w") as f:
        json.dump({"api_key": "test_key", "current_org_id": "test-org-id"}, f)

    logout_listener = Mock()
    auth = get_auth()
    auth.add_listener(Auth.LOGOUT_EVENT, logout_listener)

    try:
        # Perform logout
        nc.logout()
    finally:
        auth.remove_listener(Auth.LOGOUT_EVENT, logout_listener)

    logout_listener.assert_called_once_with()

    # Verify config contents
    with open(config_file) as f:
        config = json.load(f)
        assert config["api_key"] is None
        assert config["current_org_id"] is None


def test_logout_resets_global_state_when_listener_raises(temp_config_dir):
    """A failing teardown listener must not leave stale public API state."""
    global_state = api_core.GlobalSingleton()
    global_state._active_robot = Mock()
    global_state._active_dataset = Mock()
    global_state._has_validated_version = True

    auth = get_auth()
    failing_listener = Mock(side_effect=RuntimeError("teardown failed"))
    auth.add_listener(Auth.LOGOUT_EVENT, failing_listener)

    try:
        with pytest.raises(RuntimeError, match="teardown failed"):
            nc.logout()
    finally:
        auth.remove_listener(Auth.LOGOUT_EVENT, failing_listener)

    assert global_state._active_robot is None
    assert global_state._active_dataset is None
    assert global_state._has_validated_version is False


def test_auth_instance_singleton():
    """Test that Auth is a singleton."""
    auth1 = get_auth()
    auth2 = get_auth()

    assert auth1 is auth2, "Auth should be a singleton"


def test_auth_headers(temp_config_dir, monkeypatch):
    """Test generation of authentication headers."""
    # Create mock authentication
    with requests_mock.Mocker() as m:
        # Mock the authentication endpoint to match the API_URL
        m.post(
            f"{API_URL}/auth/verify-api-key",
            json={"access_token": "test_token"},
            status_code=200,
        )
        m.get(f"{API_URL}/auth/verify-version", status_code=200)

        # Perform login
        nc.login("test_api_key")

    # Get auth instance
    auth = get_auth()

    # Get headers
    headers = auth.get_headers()

    assert "Authorization" in headers
    assert headers["Authorization"] == "Bearer test_token"


def test_login_logout(temp_config_dir, mock_auth_requests, reset_neuracore):
    """Test login and logout functionality."""
    # Perform login
    nc.login("test_api_key")

    # Check authentication state
    auth = get_auth()
    assert auth.is_authenticated

    # Logout
    nc.logout()
    assert not auth.is_authenticated


def test_login_version_mismatch_surfaces_installed_version(
    temp_config_dir, reset_neuracore
):
    """Test version validation surfaces the installed version and mitigation steps."""
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_URL}/auth/verify-version",
            json={"detail": {"error": "Neuracore client version mismatch"}},
            status_code=400,
        )

        with pytest.raises(VersionMismatchError) as exc_info:
            nc.login("test_api_key")

    message = str(exc_info.value)
    assert "Neuracore client version mismatch" in message
    assert f"Installed version: {nc.__version__}" in message
    assert "pip install --upgrade neuracore" in message


def test_login_version_check_service_unavailable_is_not_version_mismatch(
    temp_config_dir, reset_neuracore
):
    """Transient backend errors should not be reported as a client version mismatch."""
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_URL}/auth/verify-version",
            text="Service Unavailable",
            status_code=503,
        )

        with pytest.raises(AuthenticationError) as exc_info:
            nc.login("test_api_key")

    assert not isinstance(exc_info.value, VersionMismatchError)
    assert "Service Unavailable" in str(exc_info.value)
    assert "pip install --upgrade neuracore" not in str(exc_info.value)


def test_login_offline_saves_the_key_unverified_when_none_is_saved(
    temp_config_dir, monkeypatch, reset_neuracore
):
    monkeypatch.delenv("NEURACORE_API_KEY", raising=False)
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_URL}/auth/verify-version",
            exc=requests.exceptions.ConnectionError("network is unreachable"),
        )
        verify_key = m.post(f"{API_URL}/auth/verify-api-key")

        with pytest.warns(UserWarning, match="API key was not verified") as warned:
            nc.login("test_api_key")

    assert warned[0].filename == __file__
    auth = get_auth()
    assert auth.is_offline
    assert not auth.is_authenticated
    assert not verify_key.called
    with open(temp_config_dir / "config.json") as f:
        assert json.load(f)["api_key"] == "test_api_key"
    with pytest.raises(ServerUnreachableError):
        auth.get_headers()
    nc.logout()


def test_login_offline_keeps_a_saved_key(temp_config_dir, monkeypatch, reset_neuracore):
    # The saved key was verified; the one given now may be mistyped, and the
    # data daemon uploads with whatever is saved.
    monkeypatch.delenv("NEURACORE_API_KEY", raising=False)
    config_manager = get_config_manager()
    config_manager.config.api_key = "saved_api_key"
    config_manager.save_config()
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_URL}/auth/verify-version",
            exc=requests.exceptions.ConnectionError("network is unreachable"),
        )

        with pytest.warns(UserWarning, match="the saved one is kept"):
            nc.login("other_api_key")

    assert get_auth().is_offline
    with open(temp_config_dir / "config.json") as f:
        assert json.load(f)["api_key"] == "saved_api_key"
    nc.logout()


def test_login_offline_without_a_key_does_not_prompt(
    temp_config_dir, monkeypatch, reset_neuracore
):
    monkeypatch.delenv("NEURACORE_API_KEY", raising=False)

    def prompt(*args, **kwargs):
        raise AssertionError("must not prompt for credentials while offline")

    monkeypatch.setattr("neuracore.core.auth.get_api_key", prompt)
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_URL}/auth/verify-version",
            exc=requests.exceptions.ConnectionError("network is unreachable"),
        )

        with pytest.warns(UserWarning, match="neuracore login"):
            nc.login()

    assert get_auth().is_offline
    assert not (temp_config_dir / "config.json").exists()
    nc.logout()


def test_login_offline_with_no_org_selected_says_to_select_one(
    temp_config_dir, monkeypatch, reset_neuracore
):
    monkeypatch.delenv("NEURACORE_API_KEY", raising=False)
    monkeypatch.delenv("NEURACORE_ORG_ID")
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_URL}/auth/verify-version",
            exc=requests.exceptions.ConnectionError("network is unreachable"),
        )

        with pytest.warns(UserWarning) as warned:
            nc.login("test_api_key")

    messages = [str(w.message) for w in warned]
    assert any("API key was not verified" in message for message in messages)
    assert any("neuracore select-org" in message for message in messages)
    assert {w.filename for w in warned} == {__file__}
    nc.logout()


def test_login_offline_with_an_empty_org_id_says_to_select_one(
    temp_config_dir, monkeypatch, reset_neuracore
):
    monkeypatch.delenv("NEURACORE_API_KEY", raising=False)
    monkeypatch.setenv("NEURACORE_ORG_ID", "")
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_URL}/auth/verify-version",
            exc=requests.exceptions.ConnectionError("network is unreachable"),
        )

        with pytest.warns(UserWarning) as warned:
            nc.login("test_api_key")

    assert any("neuracore select-org" in str(w.message) for w in warned)
    nc.logout()


def test_login_offline_when_the_key_check_cannot_connect(
    temp_config_dir, monkeypatch, reset_neuracore
):
    monkeypatch.delenv("NEURACORE_API_KEY", raising=False)
    with requests_mock.Mocker() as m:
        m.get(f"{API_URL}/auth/verify-version", status_code=200)
        m.post(
            f"{API_URL}/auth/verify-api-key",
            exc=requests.exceptions.ConnectionError("connection reset"),
        )

        with pytest.warns(UserWarning, match="API key was not verified"):
            nc.login("test_api_key")

    assert get_auth().is_offline
    nc.logout()


@pytest.mark.parametrize("status_code", [401, 503])
def test_login_error_carries_the_status_of_a_failed_key_check(
    temp_config_dir, monkeypatch, reset_neuracore, status_code
):
    monkeypatch.delenv("NEURACORE_API_KEY", raising=False)
    monkeypatch.setattr(
        "neuracore.core.auth.thread_local_session", lambda **_: requests.Session()
    )
    with requests_mock.Mocker() as m:
        m.get(f"{API_URL}/auth/verify-version", status_code=200)
        m.post(f"{API_URL}/auth/verify-api-key", status_code=status_code)

        with pytest.raises(AuthenticationError) as error:
            nc.login("test_api_key")

    assert error.value.status_code == status_code


def test_login_that_reaches_the_server_is_no_longer_offline(
    temp_config_dir, monkeypatch, reset_neuracore
):
    monkeypatch.delenv("NEURACORE_API_KEY", raising=False)
    with requests_mock.Mocker() as m:
        m.get(
            f"{API_URL}/auth/verify-version",
            exc=requests.exceptions.ConnectionError("network is unreachable"),
        )
        with pytest.warns(UserWarning):
            nc.login("test_api_key")

    with requests_mock.Mocker() as m:
        m.get(f"{API_URL}/auth/verify-version", status_code=200)
        m.post(
            f"{API_URL}/auth/verify-api-key",
            json={"access_token": "test_token"},
            status_code=200,
        )
        m.get(f"{API_URL}/org-management/my-orgs", json=[])
        nc.login()

    auth = get_auth()
    assert not auth.is_offline
    assert auth.is_authenticated


def test_login_version_check_retries_read_timeouts(monkeypatch, reset_neuracore):
    """A hung version check is an idempotent GET, so it is retried."""
    requested_policies = []

    def record(**kwargs):
        requested_policies.append(kwargs)
        return type("_Session", (), {"get": lambda *_a, **_k: Mock(status_code=200)})()

    monkeypatch.setattr("neuracore.core.auth.thread_local_session", record)

    get_auth().validate_version()

    assert requested_policies == [{"retry_transient": True, "retry_read_timeout": True}]


def test_login_retries_transient_api_key_verification_errors(
    monkeypatch, reset_neuracore
):
    """Concurrent logins can hit transient backend errors, so login retries them."""
    requested_policies = []

    def record(**kwargs):
        requested_policies.append(kwargs)
        return type("_Session", (), {"post": lambda *_a, **_k: Mock(status_code=500)})()

    monkeypatch.setattr(Auth, "validate_version", lambda self: None)
    monkeypatch.setattr("neuracore.core.auth.thread_local_session", record)

    with pytest.raises(AuthenticationError, match=r"HTTP 500"):
        nc.login("test_api_key")

    assert requested_policies == [{"retry_transient": True}]


def test_connect_robot(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mock_urdf,
    mocked_org_id,
    fake_registry,
):
    """connect_robot connects the robot through the daemon, with its package."""
    nc.login("test_api_key")

    robot = nc.connect_robot("test_robot", urdf_path=mock_urdf)

    assert robot.name == "test_robot"
    [spec] = fake_registry.robot_specs
    assert (spec["org_id"], spec["name"], spec["instance"]) == (
        mocked_org_id,
        "test_robot",
        0,
    )
    assert spec["package_path"] is not None
    assert robot.id == "cloud-robot-test_robot"


def test_connect_robot_starts_the_data_daemon(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mock_urdf,
    mocked_org_id,
    monkeypatch,
):
    """A producer that never starts a recording still needs a daemon for web starts."""
    ensure_daemon_running = Mock(return_value=1)
    monkeypatch.setattr(api_core, "ensure_daemon_running", ensure_daemon_running)
    nc.login("test_api_key")
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/robots",
        json={"robot_id": "mock_robot_id", "has_urdf": True},
        status_code=200,
    )

    nc.connect_robot("test_robot", urdf_path=mock_urdf)

    ensure_daemon_running.assert_called_once_with()


def test_connect_robot_raises_when_the_daemon_fails_to_start(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mock_urdf,
    mocked_org_id,
    monkeypatch,
):
    """A daemon that cannot start fails the connect rather than going unnoticed."""
    monkeypatch.setattr(
        api_core,
        "ensure_daemon_running",
        Mock(side_effect=DaemonLifecycleError("daemon did not start")),
    )
    nc.login("test_api_key")
    mock_auth_requests.post(
        f"{API_URL}/org/{mocked_org_id}/robots",
        json={"robot_id": "mock_robot_id", "has_urdf": True},
        status_code=200,
    )

    with pytest.raises(DaemonLifecycleError):
        nc.connect_robot("test_robot", urdf_path=mock_urdf)


def test_connect_robot_refuses_an_archived_robot(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    fake_registry,
):
    """Waiting for an archived robot gives the actionable error."""
    nc.login("test_api_key")
    fake_registry.set_robot_state("test_robot", "pending", "robot_archived")

    with pytest.raises(RobotArchivedError) as raised:
        nc.connect_robot("test_robot", wait=True)

    assert str(raised.value) == ARCHIVED_ROBOT_ERROR


def test_connect_robot_at_the_instance_limit_tells_the_user_how_to_free_capacity(
    temp_config_dir,
    mock_auth_requests,
    reset_neuracore,
    mocked_org_id,
    fake_registry,
):
    """A robot held for the organization's instance limit raises an actionable error."""
    nc.login("test_api_key")
    fake_registry.set_robot_state("test_robot", "pending", "robot_instance_limit")

    with pytest.raises(RobotError, match="robot instance limit") as raised:
        nc.connect_robot("test_robot", wait=True)

    assert not isinstance(raised.value, RobotArchivedError)
    assert "Archive a robot instance" in str(raised.value)
    assert "upgrade" not in str(raised.value)
    assert str(raised.value).endswith("on the Neuracore dashboard, then try again.")


def test_a_refused_robot_raises_when_waited_for(
    temp_config_dir, mock_auth_requests, reset_neuracore, fake_registry
):
    """A robot the server rejected raises its reason when waited for."""
    nc.login("test_api_key")
    fake_registry.set_robot_state("test_robot", "failed", "rejected")

    with pytest.raises(RobotError, match="the server rejected it"):
        nc.connect_robot("test_robot", wait=True)


def test_online_connect_robot_raises_the_servers_refusal_by_default(
    temp_config_dir, mock_auth_requests, reset_neuracore, fake_registry
):
    """Online, connect_robot waits for the server, so a refusal raises from it."""
    nc.login("test_api_key")
    fake_registry.set_robot_state("test_robot", "failed", "rejected")

    with pytest.raises(RobotError, match="the server rejected it"):
        nc.connect_robot("test_robot")


def test_offline_connect_robot_returns_before_the_server_registers_it(
    temp_config_dir, mock_auth_requests, reset_neuracore, fake_registry, monkeypatch
):
    """Offline, connect_robot does not wait for the server by default."""
    nc.login("test_api_key")
    monkeypatch.setattr(type(get_auth()), "is_offline", property(lambda self: True))
    fake_registry.set_robot_state("test_robot", "pending")

    robot = nc.connect_robot("test_robot")

    assert not robot.is_registered


def test_connect_robot_returns_at_once_when_the_daemon_runs_offline(
    temp_config_dir, mock_auth_requests, reset_neuracore, fake_registry
):
    """A daemon running offline never asks the server, so nothing is waited for."""
    nc.login("test_api_key")
    fake_registry.set_robot_state("test_robot", "pending", "daemon_offline")

    robot = nc.connect_robot("test_robot")

    assert not robot.is_registered
    with pytest.raises(RobotError, match="data daemon is running offline"):
        nc.connect_robot("test_robot", wait=True)


def test_connect_robot_returns_before_the_server_registers_it(
    temp_config_dir, mock_auth_requests, reset_neuracore, fake_registry
):
    """Without wait, a robot still pending is connected and records by its row."""
    nc.login("test_api_key")
    fake_registry.set_robot_state("test_robot", "pending")

    robot = nc.connect_robot("test_robot", wait=False)

    assert not robot.is_registered
    assert robot.robot_index == robot._robot_index


def test_update_robot_name_calls_underlying_and_returns_robot_id(monkeypatch):
    calls: list[tuple] = []

    def fake_update_robot_name(
        robot_name: str,
        new_robot_name: str,
        shared: bool = False,
    ) -> str:
        calls.append((robot_name, new_robot_name, shared))
        return "robot_id_123"

    monkeypatch.setattr(api_core, "_update_robot_name", fake_update_robot_name)

    robot_id = nc.update_robot_name("old_name_or_id", "new_name", shared=True)

    assert robot_id == "robot_id_123"
    assert calls == [("old_name_or_id", "new_name", True)]


def test_update_robot_name_forwards_arguments(monkeypatch):
    def fake_update_robot_name(
        robot_name: str,
        new_robot_name: str,
        shared: bool = False,
    ) -> str:
        return "robot_id_123"

    monkeypatch.setattr(api_core, "_update_robot_name", fake_update_robot_name)

    robot_id = nc.update_robot_name("old", "new")

    assert robot_id == "robot_id_123"


@pytest.mark.parametrize("complete", [True, False])
def test_is_recording_upload_complete_returns_backend_state(
    monkeypatch,
    complete: bool,
) -> None:
    response = Mock()
    response.json.return_value = complete

    session = Mock()
    session.get.return_value = response

    auth = Mock()
    auth.get_headers.return_value = {"Authorization": "Bearer test-token"}

    session_factory = Mock(return_value=session)

    monkeypatch.setattr(
        api_core.backend_utils,
        "thread_local_session",
        session_factory,
    )
    monkeypatch.setattr(
        api_core.backend_utils,
        "get_current_org",
        lambda: "org-123",
    )
    monkeypatch.setattr(
        api_core.backend_utils,
        "get_auth",
        lambda: auth,
    )

    result = api_core.backend_utils.is_recording_upload_complete("recording-123")

    session_factory.assert_called_once_with(
        retry_transient=True,
        retry_read_timeout=True,
    )

    assert result is complete
    session.get.assert_called_once_with(
        (f"{API_URL}/org/org-123/recording/" "recording-123/traces/complete"),
        headers={"Authorization": "Bearer test-token"},
        timeout=3,
    )
    response.raise_for_status.assert_called_once_with()


def test_is_recording_upload_complete_rejects_invalid_response(
    monkeypatch,
) -> None:
    response = Mock()
    response.json.return_value = {"complete": True}

    session = Mock()
    session.get.return_value = response

    auth = Mock()
    auth.get_headers.return_value = {}

    session_factory = Mock(return_value=session)

    monkeypatch.setattr(
        api_core.backend_utils,
        "thread_local_session",
        session_factory,
    )
    monkeypatch.setattr(
        api_core.backend_utils,
        "get_current_org",
        lambda: "org-123",
    )
    monkeypatch.setattr(
        api_core.backend_utils,
        "get_auth",
        lambda: auth,
    )

    with pytest.raises(
        TypeError,
        match="Expected a boolean recording upload-completion response",
    ):
        api_core.backend_utils.is_recording_upload_complete("recording-123")

    session_factory.assert_called_once_with(
        retry_transient=True,
        retry_read_timeout=True,
    )


def test_stop_recording_forwards_wait_flag_to_robot(monkeypatch) -> None:
    stops = 0
    completion_checks: list[str] = []

    class _FakeRobot:
        id = "robot-1"

        def is_recording(self) -> bool:
            return True

        def get_cloud_recording_id(self) -> str:
            return "rec-123"

        def stop_recording(
            self, timestamp: float | None = None, tags: list[str] | None = None
        ) -> None:
            nonlocal stops
            stops += 1

    def is_upload_complete(recording_id: str) -> bool:
        completion_checks.append(recording_id)
        return True

    monkeypatch.setattr(
        api_core,
        "_get_robot",
        lambda robot_name, instance: _FakeRobot(),
    )
    monkeypatch.setattr(
        api_core.backend_utils,
        "is_recording_upload_complete",
        is_upload_complete,
    )

    nc.stop_recording(wait=False)
    nc.stop_recording(wait=True)

    assert stops == 2
    assert completion_checks == ["rec-123"]


def test_stop_recording_wait_waits_for_the_robot_and_dataset_first(
    monkeypatch,
) -> None:
    calls: list[str] = []

    class _FakeRobot:
        @property
        def id(self) -> str:
            calls.append("robot id")
            return "robot-1"

        def is_recording(self) -> bool:
            return True

        def get_cloud_recording_id(self) -> str:
            calls.append("recording id")
            return "rec-123"

        def stop_recording(
            self, timestamp: float | None = None, tags: list[str] | None = None
        ) -> None:
            calls.append(f"stop at {timestamp}")

    class _FakeDataset:
        dataset_index = 4

        @property
        def id(self) -> str:
            calls.append("dataset id")
            return "dataset-1"

    clock = iter((100.0, 200.0))
    monkeypatch.setattr(
        api_core, "_get_robot", lambda robot_name, instance: _FakeRobot()
    )
    monkeypatch.setattr(GlobalSingleton(), "_active_dataset", _FakeDataset())
    monkeypatch.setattr(api_core.time, "time", lambda: next(clock))
    monkeypatch.setattr(
        api_core.backend_utils, "is_recording_upload_complete", lambda _id: True
    )

    nc.stop_recording(wait=True)

    assert calls == ["robot id", "dataset id", "recording id", "stop at 100.0"]


def test_stop_recording_wait_times_out_when_upload_never_completes(
    monkeypatch,
) -> None:
    poll_count = 0

    class _FakeRobot:
        id = "robot-1"

        def is_recording(self) -> bool:
            return True

        def get_cloud_recording_id(self) -> str:
            return "rec-123"

        def stop_recording(
            self, timestamp: float | None = None, tags: list[str] | None = None
        ) -> None:
            pass

    def upload_never_completes(recording_id: str) -> bool:
        nonlocal poll_count
        poll_count += 1
        return False

    # First call creates the deadline:
    #     0.0 + 1.0 = 1.0
    # Second call allows one poll:
    #     0.0 < 1.0
    # Third call passes the deadline:
    #     2.0 > 1.0
    clock = iter((0.0, 0.0, 2.0))

    monkeypatch.setattr(
        api_core,
        "_get_robot",
        lambda robot_name, instance: _FakeRobot(),
    )
    monkeypatch.setattr(
        api_core.backend_utils,
        "is_recording_upload_complete",
        upload_never_completes,
    )
    monkeypatch.setattr(
        api_core.time,
        "monotonic",
        lambda: next(clock),
    )
    monkeypatch.setattr(
        api_core.time,
        "sleep",
        lambda _seconds: None,
    )

    with pytest.raises(
        TimeoutError,
        match="Timed out waiting for recording uploads to complete",
    ):
        nc.stop_recording(wait=True, wait_timeout_s=1.0)

    assert poll_count == 1


def test_stop_recording_wait_offline_stops_then_says_it_cannot_wait(
    monkeypatch,
) -> None:
    stops: list[list[str] | None] = []

    class _FakeRobot:
        def is_recording(self) -> bool:
            return True

        def get_cloud_recording_id(self) -> str:
            raise AssertionError("offline there is no cloud id to wait for")

        def stop_recording(
            self, timestamp: float | None = None, tags: list[str] | None = None
        ) -> None:
            stops.append(tags)

    monkeypatch.setattr(
        api_core,
        "_get_robot",
        lambda robot_name, instance: _FakeRobot(),
    )
    monkeypatch.setattr(api_core, "get_auth", lambda: SimpleNamespace(is_offline=True))

    with pytest.raises(ServerUnreachableError, match="stored on this machine"):
        nc.stop_recording(wait=True, tags=["good"])

    # The tags reach a recording stopped offline too.
    assert stops == [["good"]]


def test_version_check_sends_sdk_and_types_versions():
    """Send both package versions using the backend query parameter names."""
    from neuracore_types import __version__ as types_version

    with requests_mock.Mocker() as mock:
        request = mock.get(f"{API_URL}/auth/verify-version", status_code=200)
        get_auth().validate_version()

    assert request.last_request.qs == {
        "neuracore_types_version": [types_version.lower()],
        "neuracore_version": [nc.__version__.lower()],
    }


PATCHED_NOW_US = 42_000_000


@pytest.fixture
def recording_robot(monkeypatch):
    """A recording robot whose daemon bridge is a mock."""
    robot = Robot("test_robot", instance=0, org_id="org-1")
    robot._robot_index = 1
    native = MagicMock()
    monkeypatch.setattr(recording_context, "_load_native", lambda: native)
    monkeypatch.setattr(recording_context, "ensure_daemon_running", lambda: None)
    monkeypatch.setattr(api_core, "_get_robot", lambda *_args: robot)
    # Its rows are made up, not kept by the (fake) daemon.
    monkeypatch.setattr(api_core, "_require_daemon_rows", lambda *_args: None)
    monkeypatch.setattr(robot, "is_recording", lambda: True)
    monkeypatch.setattr(
        GlobalSingleton(),
        "_active_dataset",
        SimpleNamespace(
            name="dataset",
            is_shared=False,
            org_id="org-1",
            dataset_index=4,
        ),
    )
    monkeypatch.setattr(
        "neuracore.core.utils.timestamp_utils.now_us", lambda: PATCHED_NOW_US
    )
    yield native
    # Avoid Robot.__del__ consulting the process-global recording manager.
    robot.id = None


@pytest.mark.parametrize(
    "timestamp,expected_us", [(None, PATCHED_NOW_US), (12.5, 12_500_000)]
)
def test_recording_lifecycle_passes_microseconds_to_the_daemon(
    recording_robot, timestamp, expected_us
) -> None:
    nc.start_recording(timestamp=timestamp)
    nc.stop_recording(timestamp=timestamp)
    nc.cancel_recording(timestamp=timestamp)

    assert recording_robot.start_recording.call_args.args[4] == expected_us
    assert recording_robot.stop_recording.call_args.args[1] == expected_us
    assert recording_robot.cancel_recording.call_args.args[1] == expected_us


def test_stop_recording_sends_normalized_tags_to_the_daemon(recording_robot) -> None:
    nc.stop_recording(tags=[" Good Run", "good run", "Edge"])

    assert recording_robot.stop_recording.call_args.args[2] == ["good-run", "edge"]


def test_stop_recording_without_tags_sends_an_empty_list(recording_robot) -> None:
    nc.stop_recording()

    assert recording_robot.stop_recording.call_args.args[2] == []


@pytest.mark.parametrize("tags", [["ok", "a,b"], ["  "], "good-run", [None], ["ok", 1]])
def test_stop_recording_rejects_an_invalid_tag_without_stopping(
    recording_robot, tags
) -> None:
    with pytest.raises(ValueError):
        nc.stop_recording(tags=tags)

    recording_robot.stop_recording.assert_not_called()


def test_start_recording_rejects_a_timestamp_outside_the_microsecond_range(
    recording_robot,
) -> None:
    with pytest.raises(ValueError):
        nc.start_recording(timestamp=-1.0)

    recording_robot.start_recording.assert_not_called()


def test_start_recording_records_into_the_selected_dataset_row(
    recording_robot,
) -> None:
    nc.start_recording()

    assert recording_robot.start_recording.call_args.args[2] == 4


def test_start_recording_passes_the_import_session_item_to_the_daemon(
    recording_robot,
) -> None:
    nc.start_recording(import_session_id="session-1", item_key="episode-7")

    recording_robot.RecordingSource.import_item.assert_called_once()
    assert recording_robot.RecordingSource.import_item.call_args.args[:2] == (
        "session-1",
        "episode-7",
    )
    assert (
        recording_robot.start_recording.call_args.args[0]
        == recording_robot.RecordingSource.import_item.return_value
    )
    assert recording_robot.start_recording.call_args.args[5] == "org-1"


def test_start_recording_gives_a_dataset_read_from_the_server_a_row(
    recording_robot, fake_registry, monkeypatch
) -> None:
    """A dataset read from the server records into the row for its server id."""
    dataset = SimpleNamespace(
        id="cloud-dataset-1",
        name="dataset",
        is_shared=False,
        org_id="org-1",
        dataset_index=None,
    )
    monkeypatch.setattr(GlobalSingleton(), "_active_dataset", dataset)

    nc.start_recording()

    assert dataset.dataset_index is not None
    assert fake_registry.dataset_row_state(dataset.dataset_index).cloud_id == (
        "cloud-dataset-1"
    )
    assert recording_robot.start_recording.call_args.args[2] == dataset.dataset_index


def test_start_recording_refuses_a_dataset_in_another_organization(
    recording_robot, monkeypatch
) -> None:
    monkeypatch.setattr(GlobalSingleton()._active_dataset, "org_id", "org-2")

    with pytest.raises(RobotError, match="different organizations"):
        nc.start_recording()

    recording_robot.start_recording.assert_not_called()


def test_start_recording_without_a_dataset_raises(recording_robot, monkeypatch) -> None:
    monkeypatch.setattr(GlobalSingleton(), "_active_dataset", None)

    with pytest.raises(RobotError, match="No active dataset"):
        nc.start_recording()

    recording_robot.start_recording.assert_not_called()
