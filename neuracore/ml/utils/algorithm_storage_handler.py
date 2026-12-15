"""Handles storage operations for algorithms."""

import logging
import zipfile
from pathlib import Path

import wget

from neuracore.core.auth import get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import API_URL
from neuracore.core.utils.http_session import thread_local_session
from neuracore.ml.utils.upload_storage_mixin import UploadStorageMixin
from neuracore.ml.utils.validate import AlgorithmCheck

logger = logging.getLogger(__name__)

# Most unused parameter names sent to the backend. A model that leaves a large
# submodule unused could otherwise produce an algorithm record too big to save.
MAX_STORED_UNUSED_PARAMETER_NAMES = 200


class AlgorithmStorageHandler(UploadStorageMixin):
    """Handles storage operations for algorithms."""

    def __init__(self, algorithm_id: str | None = None):
        """Initialize the AlgorithmStorageHandler.

        Args:
            algorithm_id: Optional ID of the algorithm to manage.
                If provided, will enable cloud logging and validation.
        """
        self.algorithm_id = algorithm_id
        self.log_to_cloud = self.algorithm_id is not None
        self.org_id = get_current_org()
        self.algorithm_metadata: dict = {}
        if self.log_to_cloud:
            session = thread_local_session(retry_transient=True)
            url = f"{API_URL}/org/{self.org_id}/algorithms/{self.algorithm_id}"
            response = session.get(url, headers=get_auth().get_headers())
            if response.status_code != 200:
                raise ValueError(
                    f"Algorithm {self.algorithm_id} not found or access denied."
                )
            self.algorithm_metadata = response.json()

    def may_have_unused_parameters(self) -> bool:
        """Return whether multi-GPU training must search for unused parameters.

        Validation records the trainable parameters that receive no gradient.
        An empty list means every parameter is used, so the faster setting is
        safe. A missing value means the algorithm was validated before this
        was recorded, or the run failed before the check; it is treated as
        possibly unused so that training does not crash.
        """
        unused_parameter_names = self.algorithm_metadata.get("unused_parameter_names")
        return unused_parameter_names is None or len(unused_parameter_names) > 0

    def save_algorithm_validation_error(self, error_message: str) -> None:
        """Save error message from failed algorithm validation.

        Args:
            error_message: Error message to save.
        """
        if self.log_to_cloud:
            session = thread_local_session(retry_transient=True)
            url = (
                f"{API_URL}/org/{self.org_id}/algorithms/{self.algorithm_id}"
                "/validation-error"
            )
            json = {"error_message": error_message}
            response = session.post(url, headers=get_auth().get_headers(), json=json)
            if response.status_code != 200:
                logger.error(
                    f"Failed to save algorithm validation error: {response.text}"
                )

    def download_algorithm(self, extract_dir: Path) -> None:
        """Download and extract algorithm code from storage.

        Args:
            extract_dir: Directory to extract algorithm code to.
        """
        session = thread_local_session(retry_transient=True)
        url = f"{API_URL}/org/{self.org_id}/algorithms/download_url/{self.algorithm_id}"
        response = session.get(url, headers=get_auth().get_headers())
        if response.status_code != 200:
            raise ValueError(
                f"Failed to get download URL for algorithm {self.algorithm_id}: "
                f"{response.text}"
            )
        download_url = response.json()["url"]
        local_zip_path = extract_dir / "algorithm.zip"
        extract_dir.mkdir(parents=True, exist_ok=True)
        wget.download(str(download_url), str(local_zip_path))

        # Extract the zip file
        logger.info(f"Extracting algorithm to {extract_dir}")
        with zipfile.ZipFile(local_zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

        # Clean up the zip file
        local_zip_path.unlink()

    def save_algorithm_validation_check(
        self, checklist: AlgorithmCheck, error_message: str
    ) -> None:
        """Save algorithm validation checklist and status.

        Args:
            checklist: AlgorithmCheck instance with validation results.
            error_message: Error message if validation failed.
        """
        assert self.algorithm_id is not None, "Algorithm ID not provided"
        unused_parameter_names = checklist.unused_parameter_names
        if unused_parameter_names is not None:
            # Keep the algorithm record small; training only needs to know
            # whether the list is empty. The full list is in the validation log.
            unused_parameter_names = unused_parameter_names[
                :MAX_STORED_UNUSED_PARAMETER_NAMES
            ]
        dict_to_save = {
            "validation_checklist": checklist.model_dump(
                mode="json", exclude={"unused_parameter_names"}
            ),
            "unused_parameter_names": unused_parameter_names,
        }
        if checklist.all_checks_passed():
            dict_to_save["validation_status"] = "available"
        else:
            dict_to_save["validation_status"] = "validation_failed"
            dict_to_save["validation_message"] = error_message
        session = thread_local_session(retry_transient=True)
        url = (
            f"{API_URL}/org/{self.org_id}/algorithms/{self.algorithm_id}"
            "/update-algorithm-validation"
        )
        response = session.put(url, headers=get_auth().get_headers(), json=dict_to_save)
        if response.status_code != 200:
            logger.error(f"Failed to save algorithm validation check: {response.text}")
        else:
            logger.info("Algorithm validation check saved successfully.")

    def _get_upload_url(self, filepath: str, content_type: str) -> str:
        """Get a signed upload URL for algorithm artifacts/logs."""
        assert self.algorithm_id is not None, "Algorithm ID not provided"
        session = thread_local_session(retry_transient=True)
        url = f"{API_URL}/org/{self.org_id}/algorithms/{self.algorithm_id}/upload-url"
        params = {"filepath": filepath, "content_type": content_type}
        response = session.get(url, headers=get_auth().get_headers(), params=params)
        if response.status_code != 200:
            raise ValueError(
                f"Failed to get upload URL for {filepath}: {response.text}"
            )
        return response.json()["url"]

    def _upload_start_url(self) -> str:
        """Return the algorithm's v2 upload start route."""
        assert self.algorithm_id is not None, "Algorithm ID not provided"
        return f"{self._upload_base_url()}/algorithms/{self.algorithm_id}/uploads"
