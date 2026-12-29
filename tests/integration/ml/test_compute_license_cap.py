"""Integration test: a local training run past the compute license cap is refused.

One compute license lets an organization run one local training run at a time.
The test reads the cap and the usage of the organization, and registers filler
runs until one license is free. Run A takes that last license. Run B starts
while run A trains and must fail at once with ``ComputeLicenseError``, before
it synchronizes any data. Run A then completes.

The filler runs take every license of the organization while the test runs.
The teardown ends them, also when the test fails.
"""

import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from neuracore_types import (
    LocalTrainingJobRequest,
    SynchronizationDetails,
    TrainingJobStatus,
)

import neuracore as nc
from neuracore.core.auth import get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.const import API_URL
from neuracore.core.data.dataset import Dataset
from neuracore.core.utils.http_session import thread_local_session
from neuracore.ml.logging.local_training_run_client import LocalTrainingRunClient
from neuracore.ml.logging.local_training_run_logger import LocalTrainingRunReporter
from tests.integration.ml.shared.dataset import wait_for_dataset_recording_count
from tests.integration.ml.shared.utils import unique_name
from tests.integration.platform.data_daemon.shared.test_infrastructure import (
    delete_cloud_robot,
)

logger = logging.getLogger(__name__)

# The cap of a plan whose cap is "CUSTOM" and that has no override. Must equal
# DEFAULT_COMPUTE_LICENSE_CAP in the backend's pricing plan models.
DEFAULT_COMPUTE_LICENSE_CAP = 4
CUSTOM_PLAN_VALUE = "CUSTOM"

ALGORITHM_NAME = "CNNMLP"
JOINT_NAMES = [f"joint_{index}" for index in range(4)]
NUM_EPISODES = 2
# Each episode must be longer than the prediction horizon at the training
# synchronization frequency, so the points are logged in real time.
POINTS_PER_EPISODE = 60
POINT_INTERVAL_S = 0.05
PREDICTION_HORIZON = 5
BATCH_SIZE = 2
# Filler runs never synchronize, so any valid frequency does.
FILLER_SYNCHRONIZATION_FREQUENCY_HZ = 10
# Enough epochs that run A still trains when run B registers.
TRAINING_EPOCHS = 10

REGISTRATION_TIMEOUT_S = 300
REFUSAL_TIMEOUT_S = 300
TRAINING_TIMEOUT_S = 1800
STOP_TIMEOUT_S = 60
POLL_INTERVAL_S = 2

# Logged by dataset synchronization. A refused run must log none of them.
SYNCHRONIZATION_LOG_MARKERS = (
    "Synchronizing dataset",
    "Dataset synchronization complete",
    "Dataset is already synchronized",
)


def _get_from_org(org_id: str, path: str) -> dict:
    response = thread_local_session().get(
        f"{API_URL}/org/{org_id}{path}", headers=get_auth().get_headers()
    )
    response.raise_for_status()
    return response.json()


def compute_license_cap(org_id: str) -> int:
    """Return the most local runs the organization may run at the same time."""
    plan = _get_from_org(org_id, "/billing/pricing-plan")["current_plan"]
    license_cap = plan["compute_licenses"]["license_cap"]
    if license_cap == CUSTOM_PLAN_VALUE:
        return DEFAULT_COMPUTE_LICENSE_CAP
    return int(license_cap)


def compute_licenses_in_use(org_id: str) -> int:
    """Return the number of live local runs of the organization."""
    usage = _get_from_org(org_id, "/billing/usage/compute-licenses")
    return int(usage["compute_licenses"])


def find_training_job(name: str) -> dict | None:
    """Return the training job with the given name, or None."""
    return next((job for job in nc.get_training_jobs() if job["name"] == name), None)


def delete_training_job(job_id: str) -> None:
    try:
        nc.delete_training_job(job_id)
    except Exception:
        logger.warning(f"Failed to delete training job {job_id}", exc_info=True)


class LocalTrainingRun:
    """A local CPU training run of CNNMLP in its own process."""

    def __init__(self, name: str, dataset_name: str, log_dir: Path):
        """Start the run.

        Args:
            name: Name of the training run.
            dataset_name: Name of the dataset to train on.
            log_dir: Folder for the output of the run.
        """
        self.name = name
        self._log_path = log_dir / f"{name}.log"
        with open(self._log_path, "w") as log_file:
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "neuracore.ml.train",
                    f"algorithm={ALGORITHM_NAME.lower()}",
                    f"dataset_name={dataset_name}",
                    f"training_name={name}",
                    f"epochs={TRAINING_EPOCHS}",
                    f"batch_size={BATCH_SIZE}",
                    "device=cpu",
                    "input_data_types=[JOINT_POSITIONS]",
                    "output_data_types=[JOINT_TARGET_POSITIONS]",
                    f"output_prediction_horizon={PREDICTION_HORIZON}",
                    "logging_frequency=1",
                ],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env={**os.environ, "HYDRA_FULL_ERROR": "1"},
            )

    def is_running(self) -> bool:
        return self._process.poll() is None

    def wait(self, timeout_s: float) -> int:
        """Wait for the run to end and return its exit code."""
        return self._process.wait(timeout=timeout_s)

    def output(self) -> str:
        return self._log_path.read_text()

    def stop(self) -> None:
        """Interrupt the run, so that it ends its training job as cancelled."""
        if not self.is_running():
            return
        self._process.send_signal(signal.SIGINT)
        try:
            self._process.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


def wait_until_licenses_in_use(
    org_id: str, expected: int, run: LocalTrainingRun
) -> None:
    """Wait until the organization uses the expected number of licenses."""
    deadline = time.monotonic() + REGISTRATION_TIMEOUT_S
    in_use = compute_licenses_in_use(org_id)
    while in_use != expected:
        assert run.is_running(), f"Run {run.name} ended early:\n{run.output()}"
        assert (
            time.monotonic() < deadline
        ), f"{in_use} licenses in use after {REGISTRATION_TIMEOUT_S} s, not {expected}"
        time.sleep(POLL_INTERVAL_S)
        in_use = compute_licenses_in_use(org_id)


@contextmanager
def local_training_run(
    name: str, dataset_name: str, log_dir: Path
) -> Iterator[LocalTrainingRun]:
    """Start a local training run, and stop it if it still runs at the end."""
    run = LocalTrainingRun(name, dataset_name, log_dir)
    try:
        yield run
    finally:
        run.stop()
        job = find_training_job(name)
        if job is not None:
            delete_training_job(job["id"])


@contextmanager
def filler_runs(org_id: str, dataset_id: str, count: int) -> Iterator[None]:
    """Register runs that hold licenses with heartbeats, and end them at the end."""
    algorithm_id = LocalTrainingRunClient(org_id).find_algorithm_id(ALGORITHM_NAME)
    reporters: list[LocalTrainingRunReporter] = []
    try:
        for _ in range(count):
            client = LocalTrainingRunClient(org_id)
            registered = client.register(
                LocalTrainingJobRequest(
                    dataset_id=dataset_id,
                    name=unique_name(prefix="compute_license_filler"),
                    algorithm_id=algorithm_id,
                    algorithm_config={},
                    synchronization_details=SynchronizationDetails(
                        frequency=FILLER_SYNCHRONIZATION_FREQUENCY_HZ
                    ),
                    input_cross_embodiment_description={},
                    output_cross_embodiment_description={},
                )
            )
            assert registered, "Neuracore does not record local training runs"
            reporters.append(LocalTrainingRunReporter(client))
        yield
    finally:
        for reporter in reporters:
            reporter.stop()
            try:
                reporter.client.report_end(TrainingJobStatus.CANCELLED, None)
            except Exception:
                logger.warning(
                    f"Failed to end filler run {reporter.client.job_id}",
                    exc_info=True,
                )
            delete_training_job(reporter.client.job_id)


def record_dataset(robot_name: str, dataset_name: str) -> Dataset:
    """Record a small dataset of joint positions and joint targets.

    The SDK starts the data daemon. The usual daemon helper is not used, because
    it counts, and can stop, every daemon on the host, also those of other users.
    """
    nc.connect_robot(robot_name=robot_name)
    nc.create_dataset(name=dataset_name)
    for episode in range(NUM_EPISODES):
        nc.start_recording()
        for point in range(POINTS_PER_EPISODE):
            positions = {
                name: 0.01 * (point + index) for index, name in enumerate(JOINT_NAMES)
            }
            timestamp = time.time()
            nc.log_joint_positions(positions=positions, timestamp=timestamp)
            nc.log_joint_target_positions(
                target_positions=positions, timestamp=timestamp
            )
            time.sleep(POINT_INTERVAL_S)
        nc.stop_recording(wait=True)
        logger.info(f"Episode {episode + 1}/{NUM_EPISODES} recorded")
    return wait_for_dataset_recording_count(dataset_name, NUM_EPISODES)


@pytest.fixture(scope="module")
def recorded_dataset() -> Generator[Dataset]:
    nc.login()
    robot_name = unique_name(prefix="compute_license_robot")
    dataset = None
    try:
        dataset = record_dataset(robot_name, unique_name(prefix="compute_license"))
        yield dataset
    finally:
        if dataset is not None:
            try:
                dataset.delete()
            except Exception:
                logger.warning(
                    f"Failed to delete dataset {dataset.name}", exc_info=True
                )
        delete_cloud_robot(robot_name)


def test_a_local_run_past_the_compute_license_cap_is_refused(
    recorded_dataset: Dataset, tmp_path: Path
) -> None:
    org_id = get_current_org()
    license_cap = compute_license_cap(org_id)
    free_licenses = license_cap - compute_licenses_in_use(org_id)
    assert free_licenses >= 1, f"No compute license of {license_cap} is free"
    name_a = unique_name(prefix="compute_license_run_a")
    name_b = unique_name(prefix="compute_license_run_b")

    with (
        filler_runs(org_id, recorded_dataset.id, count=free_licenses - 1),
        local_training_run(name_a, recorded_dataset.name, tmp_path) as run_a,
    ):
        wait_until_licenses_in_use(org_id, license_cap, run_a)

        with local_training_run(name_b, recorded_dataset.name, tmp_path) as run_b:
            exit_code_b = run_b.wait(REFUSAL_TIMEOUT_S)
            output_b = run_b.output()
            assert exit_code_b != 0, output_b
            assert "ComputeLicenseError" in output_b, output_b
            for marker in SYNCHRONIZATION_LOG_MARKERS:
                assert marker not in output_b, output_b
            assert find_training_job(name_b) is None

        assert run_a.wait(TRAINING_TIMEOUT_S) == 0, run_a.output()
        job_a = find_training_job(name_a)
        assert job_a is not None
        assert job_a["status"] == TrainingJobStatus.COMPLETED.value
