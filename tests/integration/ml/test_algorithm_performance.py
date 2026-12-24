"""Integration tests verifying per-algorithm success rates on the Transfer Cube task.

The suite is split into two phases so CI runners are not held idle during training:

  test_start_training  — submits a training job and records the job ID.
  test_evaluate        — deploys an endpoint for the completed job, runs
                         NUM_ROLLOUTS in MuJoCo, and checks the success rate
                         against the threshold in algorithm_configs.yaml.

Algorithm names, hyperparameters, and thresholds all live in algorithm_configs.yaml.
To add or remove an algorithm, edit only that file.

Each algorithm trains with input horizon 3 and stride 5. Open-loop eval records
every env tick and predicts with that strided window.

Running locally
---------------
    # Phase 1 — kick off training (job ID is printed in the log output)
    ALGORITHM_NAME=ACT pytest -k test_start_training -v <this file>

    # Phase 2 — evaluate once training is complete
    ALGORITHM_NAME=ACT TRAINING_JOB_ID=<id> pytest -k test_evaluate -v <this file>

    # Running the full file without TRAINING_JOB_ID: test_start_training runs for
    # all algorithms, test_evaluate skips cleanly for each.
"""

import logging
import os
import sys
import time
from typing import cast

import pytest
import torch
from neuracore_types import (
    BatchedDoneData,
    BatchedJointData,
    DataType,
    JointData,
    RGBCameraData,
    SynchronizedPoint,
)
from neuracore_types.training.training import GPUType

import neuracore as nc
from neuracore.core.endpoint import Policy
from neuracore.ml.utils.observation_history import ObservationHistory
from tests.integration.ml.shared.training import (
    get_training_failure_context,
    wait_for_training,
)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(THIS_DIR, "..", "..", "..", "examples"))
# ruff: noqa: E402
from common.base_env import Observation
from common.transfer_cube import (
    BOX_POSE,
    BimanualViperXTask,
    TransferCubeTask,
    make_sim_env,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Each rollout ends when the policy predicts done. A rollout that reaches
# MAX_EPISODE_STEPS (the env's 20 s time limit) without predicting done counts
# as a failure, so a policy that never stops cannot hang the run.
DONE_THRESHOLD = 0.8
MAX_EPISODE_STEPS: int = 1000
DONE_NAME = "done"
# The dataset does not log a done flag, so training synthesizes one: each
# episode is extended by this many seconds of its last frame, labelled done.
DONE_TAIL_S = 0.5
NC_CAM_NAME = "rgb_angle"
MJ_CAM_NAME = "angle"
MAX_REWARD = 4.0
ENDPOINT_NAME = "Integration Test Endpoint"
TRAINING_NAME = "Integration Test"
DATASET_NAME = "Transfer Cube VX300s Dataset"
DEFAULT_GPU_TYPE = "NVIDIA_TESLA_V100"
NUM_GPUS = 1
FREQUENCY = 50
NUM_ROLLOUTS = 20
# Training should be complete by the time Phase 2 runs; this is a safety buffer
# for jobs that finish slightly after the Phase 2 workflow starts.
TRAINING_WAIT_TIMEOUT_MINUTES = 60

JOINT_NAMES = (
    BimanualViperXTask.LEFT_ARM_JOINT_NAMES
    + BimanualViperXTask.LEFT_GRIPPER_JOINT_NAMES
    + BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
    + BimanualViperXTask.RIGHT_GRIPPER_JOINT_NAMES
)


def _indexed_names(names: list[str] | tuple[str, ...]) -> dict[int, str]:
    return {index: name for index, name in enumerate(names)}


INPUT_EMBODIMENT_DESCRIPTION = {
    DataType.RGB_IMAGES: _indexed_names([NC_CAM_NAME]),
    DataType.JOINT_POSITIONS: _indexed_names(JOINT_NAMES),
}
# Training is asked for the joint targets only; it adds the synthesized DONE
# output itself, because the dataset has no DONE stream to synchronize.
TRAINING_OUTPUT_EMBODIMENT_DESCRIPTION = {
    DataType.JOINT_TARGET_POSITIONS: _indexed_names(BimanualViperXTask.ACTION_KEYS),
}
# The trained model outputs both, so the endpoint is deployed with DONE.
OUTPUT_EMBODIMENT_DESCRIPTION = {
    **TRAINING_OUTPUT_EMBODIMENT_DESCRIPTION,
    DataType.DONE: _indexed_names([DONE_NAME]),
}


def _done_probability(predictions: dict) -> float:
    """Return the predicted done probability for the current step."""
    assert DataType.DONE in predictions, (
        f"Expected {DataType.DONE.value} in the policy output, "
        f"got: {[k.value for k in predictions]}"
    )
    done_data = cast(BatchedDoneData, predictions[DataType.DONE][DONE_NAME])
    # (B, T, 1): first batch item, current step.
    return float(done_data.done[0, 0, 0])


def _sync_point_from_observation(obs: Observation) -> SynchronizedPoint:
    """Build the policy observation for one env tick."""
    return SynchronizedPoint(
        data={
            DataType.JOINT_POSITIONS: {
                name: JointData(value=obs.qpos[name]) for name in JOINT_NAMES
            },
            DataType.RGB_IMAGES: {
                NC_CAM_NAME: RGBCameraData(frame=obs.cameras[MJ_CAM_NAME].rgb),
            },
        },
    )


def eval_model(
    policy: Policy,
    env: TransferCubeTask,
    num_rollouts: int,
    observation_horizon: int,
    observation_stride: int,
) -> float:
    """Roll out the policy and return the fraction of successful episodes.

    Records every env tick in an ``ObservationHistory`` and predicts with
    ``observation_horizon`` frames sampled ``observation_stride`` ticks apart,
    ending at the current tick. Until the buffer is full, the oldest frame is
    repeated. A prediction at a chunk boundary can see frames from inside the
    previous chunk. Episodes do not share frames.

    Args:
        policy: Deployed policy. Its observation horizon must match
            ``observation_horizon``.
        env: Transfer Cube environment.
        num_rollouts: Number of episodes to run.
        observation_horizon: Frames passed to each predict.
        observation_stride: Env ticks between neighboring frames.

    Returns:
        The success rate.
    """
    success = 0
    for episode_idx in range(num_rollouts):
        logger.info(f"Starting rollout {episode_idx + 1} / {num_rollouts}")
        BOX_POSE[0] = env.sample_box_pose()
        obs = env.reset()
        history = ObservationHistory(observation_horizon, observation_stride)
        episode_max = 0
        action_horizon = 1
        actions = []
        predicted_done = False
        for i in range(MAX_EPISODE_STEPS):
            history.append(_sync_point_from_observation(obs))
            idx_in_horizon = i % action_horizon
            if idx_in_horizon == 0:
                predictions = policy.predict(sync_points=history.window(), timeout=10)
                done_prob = _done_probability(predictions)
                if done_prob >= DONE_THRESHOLD:
                    logger.info(
                        f"Rollout {episode_idx + 1} predicted done at step {i} "
                        f"(p={done_prob:.3f})"
                    )
                    predicted_done = True
                    break
                joint_target_positions = cast(
                    dict[str, BatchedJointData],
                    predictions[DataType.JOINT_TARGET_POSITIONS],
                )

                left_arm = torch.cat(
                    [
                        joint_target_positions[n].value
                        for n in BimanualViperXTask.LEFT_ARM_JOINT_NAMES
                    ],
                    dim=2,
                )
                right_arm = torch.cat(
                    [
                        joint_target_positions[n].value
                        for n in BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
                    ],
                    dim=2,
                )
                left_gripper = joint_target_positions[
                    BimanualViperXTask.LEFT_GRIPPER_OPEN
                ].value
                right_gripper = joint_target_positions[
                    BimanualViperXTask.RIGHT_GRIPPER_OPEN
                ].value

                batched_actions = (
                    torch.cat([left_arm, left_gripper, right_arm, right_gripper], dim=2)
                    .cpu()
                    .numpy()
                )
                actions = batched_actions[0]
                action_horizon = len(actions)

            a = actions[idx_in_horizon]
            obs, reward, _done = env.step(a)
            episode_max = max(episode_max, reward)

        if not predicted_done:
            logger.info(
                f"Rollout {episode_idx + 1} reached {MAX_EPISODE_STEPS} steps without "
                "predicting done; counted as a failure"
            )
            continue
        if episode_max >= MAX_REWARD:
            success += 1

    return success / num_rollouts


class TestAlgorithmPerformance:
    def test_start_training(self, algorithm_config_entry: dict) -> None:
        """Phase 1: start a training job and record its ID.

        In CI this writes the job ID to $GITHUB_OUTPUT so the Phase 2 workflow
        can cache and forward it. Locally the ID is logged at INFO level.
        """
        algorithm_name = algorithm_config_entry["name"]

        nc.login()

        dataset = nc.get_dataset(DATASET_NAME)
        robot_ids = dataset.robot_ids
        assert len(robot_ids) == 1, f"Expected one robot in dataset, got {robot_ids}"
        robot_id = robot_ids[0]

        timestamp = int(time.time())
        gpu_type = algorithm_config_entry.get("gpu_type", DEFAULT_GPU_TYPE)
        logger.info(f"[{algorithm_name}] Starting training job...")
        job_data = nc.start_training_run(
            name=f"{TRAINING_NAME} - {algorithm_name} - {timestamp}",
            gpu_type=gpu_type,
            num_gpus=NUM_GPUS,
            frequency=FREQUENCY,
            algorithm_name=algorithm_name,
            dataset_name=DATASET_NAME,
            algorithm_config={
                **algorithm_config_entry["algorithm_config"],
                "synthesize_done_tail_s": DONE_TAIL_S,
            },
            input_cross_embodiment_description={robot_id: INPUT_EMBODIMENT_DESCRIPTION},
            output_cross_embodiment_description={
                robot_id: TRAINING_OUTPUT_EMBODIMENT_DESCRIPTION
            },
        )
        training_job_id = job_data["id"]
        logger.info(f"[{algorithm_name}] Training job started: {training_job_id}")

        github_output = os.environ.get("GITHUB_OUTPUT")
        if github_output:
            with open(github_output, "a") as f:
                f.write(f"training_job_id={training_job_id}\n")

    def test_evaluate(self, algorithm_config_entry: dict) -> None:
        """Phase 2: deploy an endpoint for a completed training job and evaluate it.

        Expects TRAINING_JOB_ID to be set in the environment (written by
        test_start_training in Phase 1 and passed through the CI cache).
        Skips gracefully when TRAINING_JOB_ID is absent so that running the
        full test file locally does not fail on this test.
        """
        training_job_id = os.environ.get("TRAINING_JOB_ID")
        if not training_job_id:
            pytest.skip(
                "TRAINING_JOB_ID not set — run test_start_training first, "
                "then re-run with TRAINING_JOB_ID=<id>"
            )

        algorithm_name = algorithm_config_entry["name"]
        min_success_rate = algorithm_config_entry["min_success_rate"]

        nc.login()

        # Training should already be complete; poll briefly as a safety buffer.
        training_job_status = wait_for_training(
            job_id=training_job_id,
            timeout_minutes=TRAINING_WAIT_TIMEOUT_MINUTES,
            poll_seconds=60,
        )
        if training_job_status != "COMPLETED":
            failure_context = get_training_failure_context(training_job_id)
            raise ValueError(
                f"[{algorithm_name}] Training job did not complete, "
                f"status: {training_job_status}\n\n{failure_context}"
            )

        timestamp = int(time.time())
        endpoint_name = f"{ENDPOINT_NAME} - {algorithm_name} - {timestamp}"
        endpoint_id = None
        try:
            endpoint_data = nc.deploy_model(
                job_id=training_job_id,
                name=endpoint_name,
                input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
                output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
                ttl=60 * 30,
                gpu_type=GPUType(
                    algorithm_config_entry.get("gpu_type", DEFAULT_GPU_TYPE)
                ),
            )
            endpoint_id = endpoint_data["id"]

            endpoint_status = nc.get_endpoint_status(endpoint_id=endpoint_id)
            while endpoint_status == "creating":
                logger.info(
                    f"[{algorithm_name}] Waiting for endpoint: "
                    f"status={endpoint_status}"
                )
                time.sleep(60)
                endpoint_status = nc.get_endpoint_status(endpoint_id=endpoint_id)

            if endpoint_status != "active":
                raise ValueError(
                    f"[{algorithm_name}] Endpoint did not become active: "
                    f"{endpoint_status}"
                )

            policy = nc.policy_remote_server(endpoint_name)
            env = make_sim_env(seed=42)
            algorithm_config = algorithm_config_entry["algorithm_config"]
            observation_horizon = int(algorithm_config["input_observation_horizon"])
            observation_stride = int(algorithm_config["input_observation_stride"])
            success_rate = eval_model(
                policy=policy,
                env=env,
                num_rollouts=NUM_ROLLOUTS,
                observation_horizon=observation_horizon,
                observation_stride=observation_stride,
            )
            policy.disconnect()
        except Exception:
            if endpoint_id is not None:
                nc.delete_endpoint(endpoint_id)
            raise

        logger.info(f"[{algorithm_name}] success_rate={success_rate:.2%}")

        # Written before the threshold check below so a run that fails its
        # threshold still reports the rate it achieved. The CI dashboard reads
        # this back off the job's ci-manifest artifact.
        github_output = os.environ.get("GITHUB_OUTPUT")
        if github_output:
            with open(github_output, "a") as f:
                f.write(f"success_rate={success_rate}\n")

        nc.delete_endpoint(endpoint_id)
        nc.delete_training_job(training_job_id)

        if success_rate < min_success_rate:
            raise ValueError(
                f"[{algorithm_name}] success rate {success_rate:.2%} is below "
                f"the minimum threshold of {min_success_rate:.2%}"
            )
