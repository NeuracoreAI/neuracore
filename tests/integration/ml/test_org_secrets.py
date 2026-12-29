"""Integration test: org secrets reach validation, training and endpoint jobs.

The fixture model only initializes when a secret saved in step 1 is in its
environment, so each job that loads the model proves that job type got it.
"""

import hashlib
import logging
import os
import secrets
import shutil
import sys
from collections.abc import Callable
from functools import partial
from http import HTTPStatus
from pathlib import Path
from uuid import uuid4

import requests
from neuracore_types import DataType, EmbodimentDescription

import neuracore as nc
from neuracore.core.auth import get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import API_URL
from neuracore.core.data.dataset import Dataset
from tests.integration.ml.shared.algorithms import (
    delete_algorithm,
    poll_until_validation_complete,
    raise_for_status_with_detail,
    upload_algorithm,
    zip_fixture_directory,
)
from tests.integration.ml.shared.dataset import (
    collect_demo_data,
    wait_for_dataset_recording_count,
)
from tests.integration.ml.shared.endpoint import wait_for_endpoint
from tests.integration.ml.shared.training import (
    build_cross_embodiment_descriptions,
    get_training_failure_context,
    wait_for_training,
)
from tests.integration.ml.shared.utils import unique_name
from tests.integration.platform.data_daemon.shared.test_infrastructure import (
    delete_cloud_robot,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EXAMPLES_DIR = os.path.join(_THIS_DIR, "..", "..", "..", "examples")
if _EXAMPLES_DIR not in sys.path:
    sys.path.append(_EXAMPLES_DIR)

# ruff: noqa: E402
from common.base_env import BimanualViperXTask

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# -- Secret and fixture -------------------------------------------------------

SECRET_KEY_PREFIX = "NC_IT_SECRET_"
SECRET_VALUE_BYTES = 32
RESERVED_SECRET_KEY = "NEURACORE_API_KEY"

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "secret_env_model"
FIXTURE_MODEL_FILE = "model.py"
SECRET_KEY_PLACEHOLDER = "__SECRET_KEY__"
EXPECTED_SHA256_PLACEHOLDER = "__EXPECTED_SHA256__"

ALGORITHM_NAME_PREFIX = "secret_env_model"
ALGORITHM_DESCRIPTION = "Org secrets integration test: reads a secret env var"
VALIDATION_TIMEOUT_MINUTES = 30
VALIDATION_POLL_SECONDS = 30
VALIDATION_AVAILABLE = "available"

# -- Data collection and training ---------------------------------------------

NC_CAM_NAME = "rgb_angle"
JOINT_NAMES = (
    BimanualViperXTask.LEFT_ARM_JOINT_NAMES + BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
)
GRIPPER_NAMES = ["left_gripper", "right_gripper"]
POSE_SENSOR_NAME = "tcp"
LANGUAGE_LABEL = "instruction"

ROBOT_NAME = "integration_test_robot_org_secrets"
ROBOT_INSTANCE = 3
DATASET_PREFIX = "org_secrets"
TRAIN_RUN_PREFIX = "ml_integration_org_secrets"
COLLECT_NUM_EPISODES = 3
FREQUENCY = 20
GPU_TYPE = "NVIDIA_TESLA_V100"
NUM_GPUS = 1
TRAINING_CONFIG = {
    "batch_size": 16,
    "epochs": 1,
    "input_observation_horizon": 1,
    "input_observation_stride": 1,
    "output_prediction_horizon": 5,
}
TRAINING_TIMEOUT_MINUTES = 60
TRAINING_COMPLETED = "COMPLETED"

# -- Endpoint -----------------------------------------------------------------

ENDPOINT_PREFIX = "org_secrets_endpoint"
ENDPOINT_TTL_SECONDS = 60 * 30
ENDPOINT_ACTIVE = "active"


def _indexed_names(names: list[str] | tuple[str, ...]) -> dict[int, str]:
    return {index: name for index, name in enumerate(names)}


INPUT_EMBODIMENT_DESCRIPTION: EmbodimentDescription = {
    DataType.JOINT_POSITIONS: _indexed_names(names=JOINT_NAMES),
}
OUTPUT_EMBODIMENT_DESCRIPTION: EmbodimentDescription = {
    DataType.JOINT_TARGET_POSITIONS: _indexed_names(names=JOINT_NAMES),
}
INPUT_DATA_TYPES = list(INPUT_EMBODIMENT_DESCRIPTION.keys())
OUTPUT_DATA_TYPES = list(OUTPUT_EMBODIMENT_DESCRIPTION.keys())


def _secrets_url(org_id: str) -> str:
    return f"{API_URL}/org/{org_id}/secrets/key"


def _save_org_secret(org_id: str, key: str, value: str) -> requests.Response:
    """Save an org secret; return the response so callers can check rejections."""
    return requests.post(
        _secrets_url(org_id),
        headers=get_auth().get_headers(),
        json={"key": key, "value": value},
    )


def _delete_org_secret(org_id: str, key: str) -> None:
    """Delete an org secret by key."""
    response = requests.delete(
        f"{_secrets_url(org_id)}/{key}",
        headers=get_auth().get_headers(),
    )
    raise_for_status_with_detail(response)


def _build_secret_fixture(
    destination: Path, secret_key: str, expected_sha256: str
) -> Path:
    """Copy the fixture into *destination* with its placeholders filled in."""
    algorithm_dir = destination / FIXTURE_DIR.name
    shutil.copytree(FIXTURE_DIR, algorithm_dir)
    model_file = algorithm_dir / FIXTURE_MODEL_FILE
    source = model_file.read_text()
    for placeholder, replacement in (
        (SECRET_KEY_PLACEHOLDER, secret_key),
        (EXPECTED_SHA256_PLACEHOLDER, expected_sha256),
    ):
        assert placeholder in source, f"{placeholder} missing from {model_file}"
        source = source.replace(placeholder, replacement)
    model_file.write_text(source)
    return algorithm_dir


def _try_cleanup(description: str, cleanup: Callable[[], None]) -> None:
    """Run one cleanup step; log a failure so the remaining steps still run."""
    try:
        cleanup()
    except Exception:
        logger.warning(f"Failed to delete {description}", exc_info=True)


class TestOrgSecrets:
    """Save an org secret, then check each job type can read it."""

    org_id: str
    secret_key: str
    secret_keys_to_delete: list[str]
    secret_sha256: str | None = None
    algorithm_name: str
    algorithm_id: str | None = None
    validation_status: str | None = None
    dataset_name: str
    dataset: Dataset | None = None
    training_name: str
    job_id: str | None = None
    training_status: str | None = None
    endpoint_id: str | None = None

    @classmethod
    def setup_class(cls) -> None:
        nc.login()
        cls.org_id = get_current_org()
        # Secrets are org-wide and runs can overlap, so each run has its own key.
        cls.secret_key = f"{SECRET_KEY_PREFIX}{uuid4().hex}"
        cls.secret_keys_to_delete = [cls.secret_key]
        cls.secret_sha256 = None
        cls.algorithm_name = unique_name(prefix=ALGORITHM_NAME_PREFIX)
        cls.algorithm_id = None
        cls.validation_status = None
        cls.dataset_name = unique_name(prefix=DATASET_PREFIX)
        cls.dataset = None
        cls.training_name = unique_name(prefix=TRAIN_RUN_PREFIX)
        cls.job_id = None
        cls.training_status = None
        cls.endpoint_id = None

    @classmethod
    def teardown_class(cls) -> None:
        """Always clean up: an org holds at most 64 secrets."""
        if cls.endpoint_id is not None:
            _try_cleanup(
                f"endpoint {cls.endpoint_id}",
                partial(nc.delete_endpoint, cls.endpoint_id),
            )
        if cls.job_id is not None:
            _try_cleanup(
                f"training job {cls.job_id}",
                partial(nc.delete_training_job, cls.job_id),
            )
        if cls.algorithm_id is not None:
            _try_cleanup(
                f"algorithm {cls.algorithm_id}",
                partial(delete_algorithm, cls.org_id, cls.algorithm_id),
            )
        if cls.dataset is not None:
            _try_cleanup(f"dataset {cls.dataset_name}", cls.dataset.delete)
        delete_cloud_robot(ROBOT_NAME)
        for key in cls.secret_keys_to_delete:
            _try_cleanup(f"secret {key}", partial(_delete_org_secret, cls.org_id, key))

    def test_step1_save_secret(self) -> None:
        value = secrets.token_urlsafe(SECRET_VALUE_BYTES)
        response = _save_org_secret(self.org_id, self.secret_key, value)
        raise_for_status_with_detail(response)
        # Keep only the hash: the value must never reach a log or report.
        self.__class__.secret_sha256 = hashlib.sha256(value.encode()).hexdigest()
        logger.info(f"[STEP 1] [PASSED] Saved Secret {self.secret_key}")

    def test_step2_reserved_secret_key_is_rejected(self) -> None:
        response = _save_org_secret(
            self.org_id, RESERVED_SECRET_KEY, secrets.token_urlsafe()
        )
        if response.ok:
            self.__class__.secret_keys_to_delete.append(RESERVED_SECRET_KEY)
        assert response.status_code == HTTPStatus.BAD_REQUEST, (
            f"Saving {RESERVED_SECRET_KEY} returned {response.status_code}, "
            f"expected {HTTPStatus.BAD_REQUEST}: {response.text}"
        )
        logger.info(f"[STEP 2] [PASSED] Saving {RESERVED_SECRET_KEY} Was Rejected")

    def test_step3_validation_job_reads_secret(self, tmp_path: Path) -> None:
        assert self.secret_sha256 is not None, "[STEP 1] Did Not Complete"
        algorithm_dir = _build_secret_fixture(
            tmp_path, self.secret_key, self.secret_sha256
        )
        upload_response = upload_algorithm(
            org_id=self.org_id,
            algorithm_zip_bytes=zip_fixture_directory(algorithm_dir),
            algorithm_name=self.algorithm_name,
            algorithm_description=ALGORITHM_DESCRIPTION,
        )
        self.__class__.algorithm_id = upload_response["id"]
        algorithm_data = poll_until_validation_complete(
            org_id=self.org_id,
            algorithm_id=upload_response["id"],
            timeout_minutes=VALIDATION_TIMEOUT_MINUTES,
            polling_interval_seconds=VALIDATION_POLL_SECONDS,
        )
        self.__class__.validation_status = algorithm_data["validation_status"]
        assert self.validation_status == VALIDATION_AVAILABLE, (
            f"Validation ended with status {self.validation_status!r}. "
            f"Checklist: {algorithm_data.get('validation_checklist')}"
        )
        logger.info(f"[STEP 3] [PASSED] Algorithm {self.algorithm_id} Validated")

    def test_step4_collect_demo_data(self) -> None:
        collect_demo_data(
            robot_name=ROBOT_NAME,
            dataset_name=self.dataset_name,
            joint_names=JOINT_NAMES,
            gripper_names=GRIPPER_NAMES,
            language_label=LANGUAGE_LABEL,
            nc_cam_name=NC_CAM_NAME,
            pose_sensor_name=POSE_SENSOR_NAME,
            num_episodes=COLLECT_NUM_EPISODES,
            instance_id=ROBOT_INSTANCE,
            frequency=FREQUENCY,
        )
        self.__class__.dataset = wait_for_dataset_recording_count(
            dataset_name=self.dataset_name,
            expected_recordings=COLLECT_NUM_EPISODES,
        )
        logger.info(
            f"[STEP 4] [PASSED] Collected {COLLECT_NUM_EPISODES} Recordings"
            f" Into '{self.dataset_name}'"
        )

    def test_step5_training_job_reads_secret(self) -> None:
        assert self.validation_status == VALIDATION_AVAILABLE, "[STEP 3] Did Not Pass"
        assert self.dataset is not None, "[STEP 4] Did Not Complete"
        input_desc, output_desc = build_cross_embodiment_descriptions(
            dataset=self.dataset,
            input_types=INPUT_DATA_TYPES,
            output_types=OUTPUT_DATA_TYPES,
        )
        job_data = nc.start_training_run(
            name=self.training_name,
            dataset_name=self.dataset_name,
            algorithm_name=self.algorithm_name,
            algorithm_config=TRAINING_CONFIG,
            gpu_type=GPU_TYPE,
            num_gpus=NUM_GPUS,
            frequency=FREQUENCY,
            input_cross_embodiment_description=input_desc,
            output_cross_embodiment_description=output_desc,
        )
        job_id = job_data["id"]
        self.__class__.job_id = job_id
        self.__class__.training_status = wait_for_training(
            job_id=job_id, timeout_minutes=TRAINING_TIMEOUT_MINUTES
        )
        assert self.training_status == TRAINING_COMPLETED, (
            f"Training ended with status {self.training_status!r}:\n"
            f"{get_training_failure_context(job_id)}"
        )
        logger.info(f"[STEP 5] [PASSED] Training Job {job_id} Completed")

    def test_step6_endpoint_reads_secret(self) -> None:
        assert self.job_id is not None, "[STEP 5] Did Not Start Training"
        assert self.training_status == TRAINING_COMPLETED, "[STEP 5] Did Not Pass"
        endpoint_data = nc.deploy_model(
            job_id=self.job_id,
            name=unique_name(prefix=ENDPOINT_PREFIX),
            input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
            output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
            ttl=ENDPOINT_TTL_SECONDS,
        )
        endpoint_id = endpoint_data["id"]
        self.__class__.endpoint_id = endpoint_id
        final_status = wait_for_endpoint(endpoint_id)
        assert (
            final_status == ENDPOINT_ACTIVE
        ), f"Endpoint did not become active, status: {final_status!r}"
        logger.info(f"[STEP 6] [PASSED] Endpoint {endpoint_id} Is Active")
