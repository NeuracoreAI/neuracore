"""Storage handler for endpoint inference log uploads."""

import logging

from neuracore.core.auth import get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import API_URL
from neuracore.core.utils.http_session import thread_local_session
from neuracore.ml.utils.upload_storage_mixin import UploadStorageMixin

logger = logging.getLogger(__name__)


class EndpointStorageHandler(UploadStorageMixin):
    """Upload helper for endpoint cloud logs."""

    def __init__(self, endpoint_id: str | None = None) -> None:
        """Initialize endpoint storage handler.

        Args:
            endpoint_id: Optional endpoint ID for cloud uploads.
        """
        self.endpoint_id = endpoint_id
        self.log_to_cloud = self.endpoint_id is not None
        self.org_id = get_current_org()
        if self.log_to_cloud:
            session = thread_local_session(retry_transient=True)
            url = f"{API_URL}/org/{self.org_id}/models/endpoints/{self.endpoint_id}"
            response = session.get(url, headers=get_auth().get_headers())
            if response.status_code != 200:
                raise ValueError(
                    f"Endpoint {self.endpoint_id} not found or access denied."
                )

    def _get_upload_url(self, filepath: str, content_type: str) -> str:
        """Get a signed upload URL for endpoint logs."""
        assert self.endpoint_id is not None, "Endpoint ID not provided"
        session = thread_local_session(retry_transient=True)
        url = (
            f"{API_URL}/org/{self.org_id}/models/endpoints/{self.endpoint_id}"
            "/upload-url"
        )
        params = {"filepath": filepath, "content_type": content_type}
        response = session.get(url, headers=get_auth().get_headers(), params=params)
        if response.status_code != 200:
            raise ValueError(
                f"Failed to get upload URL for {filepath}: {response.text}"
            )
        return response.json()["url"]

    def _upload_start_url(self) -> str:
        """Return the endpoint's v2 upload start route."""
        assert self.endpoint_id is not None, "Endpoint ID not provided"
        return f"{self._upload_base_url()}/models/endpoints/{self.endpoint_id}/uploads"

    def report_endpoint_error(self, error: str) -> None:
        """Report endpoint startup/runtime failures to cloud metadata."""
        if not self.log_to_cloud:
            return

        assert self.endpoint_id is not None, "Endpoint ID not provided"
        session = thread_local_session(retry_transient=True)
        url = f"{API_URL}/org/{self.org_id}/models/endpoints/{self.endpoint_id}/update"
        json = {"error": error}
        response = session.put(url, headers=get_auth().get_headers(), json=json)
        if response.status_code != 200:
            logger.error("Failed to report endpoint error to cloud: %s", response.text)
