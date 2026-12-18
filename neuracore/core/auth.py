"""Authentication management for Neuracore API access.

This module provides authentication functionality including API key management,
access token handling, configuration persistence, and version validation.
It implements a singleton pattern to maintain authentication state across
the application.
"""

import os
from typing import Any

import requests
from pyee import EventEmitter

from neuracore.api.orgs_fetch import fetch_org_ids
from neuracore.core.config.config_manager import get_config_manager
from neuracore.core.config.get_api_key import get_api_key
from neuracore.core.utils.http_errors import extract_error_detail
from neuracore.core.utils.http_session import thread_local_session
from neuracore.core.utils.singleton_metaclass import SingletonMetaclass
from neuracore.core.utils.user_warnings import warn_user

from .const import API_URL
from .exceptions import (
    AuthenticationError,
    ServerUnreachableError,
    VersionMismatchError,
)

_OFFLINE_WITH_KEY_WARNING = (
    "Could not reach the Neuracore server, so your API key was not verified. "
    "Continuing offline: recordings are stored on this machine and upload once "
    "the server can be reached."
)
_OFFLINE_WITHOUT_KEY_WARNING = (
    "Could not reach the Neuracore server and no API key is saved. Continuing "
    "offline: recordings are stored on this machine. Run `neuracore login` once "
    "you are online so they can upload."
)
_OFFLINE_KEPT_SAVED_KEY_WARNING = (
    "Could not reach the Neuracore server to verify the API key given, so the "
    "saved one is kept for uploads. Log in again once you are online to switch "
    "keys."
)
_OFFLINE_WITHOUT_ORG_WARNING = (
    "No organization is selected, so you cannot record offline. Run "
    "`neuracore select-org` once you are online."
)


def _response_json_payload(response: requests.Response) -> dict[str, Any] | None:
    """Return the response JSON body when it is an object."""
    try:
        payload: Any = response.json()
    except ValueError:
        return None

    if isinstance(payload, dict):
        return payload
    return None


def _installed_neuracore_version() -> str:
    """Return the installed neuracore package version."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    try:
        return pkg_version("neuracore")
    except PackageNotFoundError:
        return "0.0.0+unknown"


def _format_version_validation_error(response: requests.Response) -> str:
    """Build a user-facing version validation error message with mitigation steps."""
    detail = extract_error_detail(response) or "Version validation failed."
    return (
        f"{detail}. Installed version: {_installed_neuracore_version()}. "
        "To resolve this, upgrade to the latest client: "
        "pip install --upgrade neuracore"
    )


class Auth(EventEmitter, metaclass=SingletonMetaclass):
    """Singleton class for managing Neuracore authentication state.

    This class handles API key management, access token retrieval, configuration
    persistence, and provides authenticated request headers. It maintains
    authentication state throughout the application lifecycle and automatically
    loads saved configuration on initialization.
    """

    LOGOUT_EVENT = "logout"

    def __init__(self) -> None:
        """Initialize the Auth instance and load saved configuration."""
        super().__init__()
        self._access_token = None
        self._offline = False

    def login(self, api_key: str | None = None) -> None:
        """Authenticate with the Neuracore server using an API key.

        Attempts authentication using the provided API key, environment variable,
        or saved configuration. If no API key is available, initiates the API
        key generation process. Upon successful verification, saves the
        configuration for future use.

        If the server cannot be reached, logs in offline instead: a warning is
        shown and :attr:`is_offline` becomes true. When no key is saved yet,
        the key is saved unverified so the data daemon can use it once online;
        a saved key, which was verified, is kept.

        Args:
            api_key: API key for authentication. If not provided, will attempt
                to use the NEURACORE_API_KEY environment variable or previously
                saved configuration. If none are available, will prompt for
                interactive API key generation.

        Raises:
            AuthenticationError: If API key verification fails due to invalid
                credentials or server errors.
            InputError: If there is an issue with the user's input when gathering
                credentials
        """
        api_key = (
            api_key
            or os.environ.get("NEURACORE_API_KEY")
            or get_config_manager().config.api_key
        )
        try:
            self.validate_version()
        except ServerUnreachableError:
            self._login_offline(api_key)
            return
        self._offline = False
        api_key = api_key or get_api_key()
        # Verify API key with server and get access token
        try:
            session = thread_local_session(retry_transient=True)
            response = session.post(
                f"{API_URL}/auth/verify-api-key",
                json={"api_key": api_key},
            )
            if response.status_code >= 500:
                raise AuthenticationError(
                    f"Could not verify API key (HTTP {response.status_code}). "
                    "Server error, please try again later.",
                    status_code=response.status_code,
                )
            if response.status_code != 200:
                raise AuthenticationError(
                    f"Could not verify API key (HTTP {response.status_code}). "
                    "Please check your key and try again.",
                    status_code=response.status_code,
                )
            token_data = response.json()
            self._access_token = token_data["access_token"]

            if self._access_token is None:
                raise AuthenticationError(
                    "Login succeeded but no access token returned."
                )

            config_manager = get_config_manager()
            prev_org_id = config_manager.config.current_org_id

            org_ids_optional = fetch_org_ids(self._access_token)
            fetched_orgs_success = org_ids_optional is not None
            user_org_ids = org_ids_optional or set()

            has_saved_org = prev_org_id is not None
            saved_org_no_longer_accessible = (
                fetched_orgs_success and prev_org_id not in user_org_ids
            )

            clear_saved_org = has_saved_org and saved_org_no_longer_accessible

            if clear_saved_org:
                # only clear if the saved org isn’t in the new account’s org list.
                config_manager.config.current_org_id = None

            config_manager.config.api_key = api_key

            # Persist the config if the config has changed.
            config_manager.save_config()

        except requests.exceptions.ConnectionError:
            self._login_offline(api_key)
            return
        except requests.exceptions.RequestException:
            raise AuthenticationError(
                "Could not verify API key. Please check your key and try again."
            )

    def _login_offline(self, api_key: str | None) -> None:
        """Accept ``api_key`` unverified because the server cannot be reached.

        The key is saved only when none is: a saved key was verified when it
        was saved, and replacing it with one that may be mistyped would stop
        the data daemon uploading anything once online.
        """
        # Imported here: get_current_org imports the CLI, which imports auth.
        from neuracore.core.config.get_current_org import get_saved_org

        self._access_token = None
        self._offline = True
        config_manager = get_config_manager()
        saved_key = config_manager.config.api_key
        if api_key is None:
            warn_user(_OFFLINE_WITHOUT_KEY_WARNING)
        elif saved_key is None:
            config_manager.config.api_key = api_key
            config_manager.save_config()
            warn_user(_OFFLINE_WITH_KEY_WARNING)
        elif saved_key != api_key:
            warn_user(_OFFLINE_KEPT_SAVED_KEY_WARNING)
        else:
            warn_user(_OFFLINE_WITH_KEY_WARNING)
        if not get_saved_org():
            warn_user(_OFFLINE_WITHOUT_ORG_WARNING)

    def logout(self) -> None:
        """Clear authentication state and remove saved configuration.

        Resets all authentication data including API key and access token,
        and removes the saved current org.

        Raises:
            ConfigError: If saving the config fails.
        """
        self._access_token = None
        self._offline = False
        config_manager = get_config_manager()
        config_manager.config.api_key = None
        config_manager.config.current_org_id = None
        config_manager.save_config()
        self.emit(self.LOGOUT_EVENT)

    def validate_version(self) -> None:
        """Validate client version compatibility with the Neuracore server.

        Checks that the current Neuracore client version is compatible with
        the server API version. This helps ensure that API calls will work
        correctly and prevents issues from version mismatches.

        Raises:
            VersionMismatchError: If the server reports an incompatible client
                version (HTTP 4xx).
            ServerUnreachableError: If the server cannot be reached.
            AuthenticationError: If version validation fails due to server
                communication issues (including transient HTTP 5xx after retries).
        """
        from neuracore_types import __version__ as nc_types_version

        from neuracore import __version__ as neuracore_version

        try:
            session = thread_local_session(
                retry_transient=True, retry_read_timeout=True
            )
            response = session.get(
                f"{API_URL}/auth/verify-version",
                params={
                    "neuracore_types_version": nc_types_version,
                    "neuracore_version": neuracore_version,
                },
            )
            response.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            response = exc.response
            if response is None:
                raise AuthenticationError(str(exc)) from exc

            if 400 <= response.status_code < 500:
                error_message = _format_version_validation_error(response)
                raise VersionMismatchError(
                    error_message, response_payload=_response_json_payload(response)
                ) from exc

            detail = extract_error_detail(response) or str(exc)
            raise AuthenticationError(
                detail, response_payload=_response_json_payload(response)
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise ServerUnreachableError(str(exc)) from exc
        except requests.exceptions.RequestException as exc:
            raise AuthenticationError(str(exc)) from exc

    @property
    def access_token(self) -> str | None:
        """Get the current access token.

        Returns:
            The current access token received from the server, or None
            if not authenticated.
        """
        return self._access_token

    @property
    def is_authenticated(self) -> bool:
        """Check if currently authenticated with valid credentials.

        Returns:
            True if an access token is available, indicating
            successful authentication.
        """
        return self._access_token is not None

    @property
    def is_offline(self) -> bool:
        """Whether the last login could not reach the server.

        Returns:
            True after a login that continued offline, until the next login
            that reaches the server or a logout.
        """
        return self._offline

    def get_headers(self) -> dict:
        """Get HTTP headers for authenticated API requests.

        Provides the authorization header required for making authenticated
        requests to the Neuracore API.

        Returns:
            Dictionary containing the Authorization header with the bearer token.

        Raises:
            ServerUnreachableError: If the last login could not reach the server.
            AuthenticationError: If not currently authenticated.
        """
        if not self.is_authenticated:
            if self._offline:
                raise ServerUnreachableError(
                    "Not connected to the Neuracore server. Call login() again "
                    "once you are online."
                )
            raise AuthenticationError("Not authenticated. Please call login() first.")
        return {
            "Authorization": f"Bearer {self._access_token}",
        }


# Global instance
_auth = Auth()


def login(api_key: str | None = None) -> None:
    """Global convenience function for authentication.

    Args:
        api_key: Optional API key for authentication.
    """
    _auth.login(api_key)


def logout() -> None:
    """Global convenience function for clearing authentication state.

    Raises:
        ConfigError: If saving the updated config fails
    """
    _auth.logout()


def get_auth() -> Auth:
    """Get the global Auth singleton instance.

    Returns:
        The global Auth instance used throughout the application.
    """
    return _auth
