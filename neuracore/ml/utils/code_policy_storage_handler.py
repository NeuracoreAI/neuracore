"""Handles storage operations for code policy jobs."""

import logging

from neuracore.core.auth import get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import API_URL
from neuracore.core.utils.http_session import thread_local_session
from neuracore.ml.utils.upload_storage_mixin import UploadStorageMixin

logger = logging.getLogger(__name__)


class CodePolicyStorageHandler(UploadStorageMixin):
    """Handles storage operations for code policy generation logs."""

    def __init__(self, job_id: str | None = None) -> None:
        """Initialize the CodePolicyStorageHandler.

        Args:
            job_id: Optional ID of the code policy job. If provided, cloud
                logging is enabled.
        """
        self.job_id = job_id
        self.log_to_cloud = self.job_id is not None
        self.org_id = get_current_org()
        if self.log_to_cloud:
            session = thread_local_session(retry_transient=True)
            url = f"{API_URL}/org/{self.org_id}/code-policies/jobs/{self.job_id}"
            response = session.get(url, headers=get_auth().get_headers())
            if response.status_code != 200:
                raise ValueError(
                    f"Code policy job {self.job_id} not found or access denied."
                )

    def _get_upload_url(self, filepath: str, content_type: str) -> str:
        """Get a signed upload URL for a code policy log file."""
        assert self.job_id is not None, "Code policy job ID not provided"
        session = thread_local_session(retry_transient=True)
        url = f"{API_URL}/org/{self.org_id}/code-policies/jobs/{self.job_id}/upload-url"
        params = {"filepath": filepath, "content_type": content_type}
        response = session.get(url, headers=get_auth().get_headers(), params=params)
        if response.status_code != 200:
            raise ValueError(
                f"Failed to get upload URL for {filepath}: {response.text}"
            )
        return response.json()["url"]

    def _upload_start_url(self) -> str:
        """Return the code policy job's v2 upload start route."""
        assert self.job_id is not None, "Code policy job ID not provided"
        return f"{self._upload_base_url()}/code-policies/jobs/{self.job_id}/uploads"
