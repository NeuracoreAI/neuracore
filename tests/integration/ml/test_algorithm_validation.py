"""Integration tests for algorithm validation via the full GCP pipeline.

Uploads AllTypesModel to the Neuracore API, which triggers a GCE validation
job on the backend (GCE instance → run_in_venv → run_validation), then polls
until the backend reports a final validation status.
"""

import logging
from pathlib import Path

import neuracore as nc
from neuracore.core.config.get_current_org import get_current_org
from tests.integration.ml.shared.algorithms import (
    delete_algorithm,
    poll_until_validation_complete,
    upload_algorithm,
    zip_fixture_directory,
)

logger = logging.getLogger(__name__)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "all_types_model"
ALGORITHM_NAME = "AllTypesModel Integration Test"
ALGORITHM_DESCRIPTION = "AllTypesModel integration test — tests all data types"
VALIDATION_TIMEOUT_MINUTES = 30
POLLING_INTERVAL_SECONDS = 60

EXPECTED_VALIDATION_CHECKLIST = {
    "successfully_loaded_file": True,
    "successfully_initialized_model": True,
    "successfully_configured_optimizer": True,
    "successfully_forward_pass": True,
    "successfully_backward_pass": True,
    "successfully_optimiser_step": True,
    "successfully_exported_model": True,
}


def test_all_types_model_passes_gcp_validation() -> None:
    """Upload AllTypesModel and verify it passes the full GCP validation pipeline.

    Submits the fixture to the Neuracore API, waits for the backend GCE
    validation job to complete, and asserts the resulting checklist.
    """
    nc.login()
    org_id = get_current_org()

    algorithm_zip_bytes = zip_fixture_directory(FIXTURE_DIR)
    upload_response = upload_algorithm(
        org_id=org_id,
        algorithm_zip_bytes=algorithm_zip_bytes,
        algorithm_name=ALGORITHM_NAME,
        algorithm_description=ALGORITHM_DESCRIPTION,
    )
    algorithm_id = upload_response["id"]
    logger.info(
        "Uploaded algorithm — id: %s, initial status: %s",
        algorithm_id,
        upload_response["validation_status"],
    )

    try:
        final_algorithm_data = poll_until_validation_complete(
            org_id=org_id,
            algorithm_id=algorithm_id,
            timeout_minutes=VALIDATION_TIMEOUT_MINUTES,
            polling_interval_seconds=POLLING_INTERVAL_SECONDS,
        )

        logger.info("Final algorithm data: %s", final_algorithm_data)

        final_validation_status = final_algorithm_data["validation_status"]
        final_validation_checklist = final_algorithm_data.get(
            "validation_checklist", {}
        )

        assert final_validation_status == "available", (
            f"Validation completed with unexpected status '{final_validation_status}'. "
            f"Checklist: {final_validation_checklist}"
        )
        assert final_validation_checklist == EXPECTED_VALIDATION_CHECKLIST, (
            f"Validation checklist mismatch.\n"
            f"  Expected: {EXPECTED_VALIDATION_CHECKLIST}\n"
            f"  Actual:   {final_validation_checklist}"
        )

    finally:
        logger.info("Cleaning up — deleting algorithm %s", algorithm_id)
        delete_algorithm(org_id, algorithm_id)
