"""Local policy rollout for the VX300s rolling ball catch task.

By default the learned policy controls only the right arm. The left arm
replays the same scripted throw used during data collection.
"""

import argparse
from pathlib import Path
from typing import cast

import numpy as np
import torch
from common.base_env import BimanualViperXTask
from common.rolling_ball import BALL_POSE, BIMANUAL_VIPERX_URDF_PATH, make_sim_env
from common.rollout_utils import rollout_rolling_ball_policy
from neuracore_types import (
    BatchedJointData,
    BatchedNCData,
    DataType,
    EmbodimentDescription,
    JointData,
    RGBCameraData,
    SynchronizedPoint,
)

import neuracore as nc

TRAINING_JOB_NAME = "MyTrainingJob"
CAMERA_NAMES = ["angle"]
MAX_REWARD = 4.0
EPISODE_LENGTH = 400

RIGHT_JOINT_POSITION_NAMES = (
    BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
    + BimanualViperXTask.RIGHT_GRIPPER_JOINT_NAMES
)
LEFT_ACTION_NAMES = BimanualViperXTask.LEFT_ARM_JOINT_NAMES + [
    BimanualViperXTask.LEFT_GRIPPER_OPEN
]

INPUT_EMBODIMENT_DESCRIPTION: EmbodimentDescription = {
    DataType.JOINT_POSITIONS: {
        i: name for i, name in enumerate(RIGHT_JOINT_POSITION_NAMES)
    },
    DataType.RGB_IMAGES: {i: name for i, name in enumerate(CAMERA_NAMES)},
}

OUTPUT_EMBODIMENT_DESCRIPTION: EmbodimentDescription = {
    DataType.JOINT_TARGET_POSITIONS: {
        i: name
        for i, name in enumerate(
            BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
            + [BimanualViperXTask.RIGHT_GRIPPER_OPEN]
        )
    },
}


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int) -> None:
    """Write RGB frames to an mp4 file."""
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8)
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    finally:
        writer.close()


def _scripted_left_actions(seed: int) -> list[dict[str, float]]:
    """Roll the collection scripted policy and keep the left-arm joint targets.

    ``rollout_rolling_ball_policy`` is the same EE throw used during data
    collection. It also writes the episode's ball start pose into ``BALL_POSE``.
    """
    action_traj, _ = rollout_rolling_ball_policy(seed=seed)
    # Index 0 is the state before the first action; logged pairs start at 1.
    left_actions = [
        {name: step[name] for name in LEFT_ACTION_NAMES} for step in action_traj[1:]
    ]
    if not left_actions:
        raise RuntimeError("Scripted left-arm rollout produced no actions.")
    while len(left_actions) < EPISODE_LENGTH:
        left_actions.append(left_actions[-1])
    return left_actions


def _obs_to_sync_point(obs, timestamp: float) -> SynchronizedPoint:
    """Build a right-arm-only observation window point from the joint env."""
    return SynchronizedPoint(
        timestamp=timestamp,
        data={
            DataType.JOINT_POSITIONS: {
                name: JointData(value=float(obs.qpos[name]))
                for name in RIGHT_JOINT_POSITION_NAMES
            },
            DataType.RGB_IMAGES: {
                CAMERA_NAMES[0]: RGBCameraData(frame=obs.cameras[CAMERA_NAMES[0]].rgb),
            },
        },
    )


def _left_action_array(left_actions: list[dict[str, float]], step: int) -> np.ndarray:
    """Return the 7-dim left-arm action for a joint-control env step."""
    action = left_actions[min(step, len(left_actions) - 1)]
    return np.array(
        [action[name] for name in BimanualViperXTask.LEFT_ARM_JOINT_NAMES]
        + [action[BimanualViperXTask.LEFT_GRIPPER_OPEN]],
        dtype=np.float64,
    )


def main(args: dict):
    policy_kwargs = {
        "cache_observation_history": args["cache_observation_history"],
        "include_remote": False,
    }
    if args["model_file"]:
        policy = nc.policy(
            model_file=args["model_file"],
            input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
            output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
            robot_id="f7e3248a-9e05-48b1-8b22-d6ccdcba2a67",
            **policy_kwargs,
        )
    else:
        nc.login()
        nc.connect_robot(
            robot_name="Mujoco VX300s",
            urdf_path=str(BIMANUAL_VIPERX_URDF_PATH),
            overwrite=False,
        )
        policy = nc.policy(train_run_name=args["train_run_name"], **policy_kwargs)

    onscreen_render = args["onscreen"]
    render_cam_name = CAMERA_NAMES[0]
    num_rollouts = args["num_rollouts"]
    save_dir = Path(args["save_mp4"]) if args["save_mp4"] else None
    fps = args["fps"]
    scripted_left_arm = args["scripted_left_arm"]
    chunk_execute_steps = args["chunk_execute_steps"]
    successes = 0

    plt_img = None
    if onscreen_render:
        import matplotlib.pyplot as plt

    for episode_idx in range(num_rollouts):
        print(f"{episode_idx=}")
        policy.reset()

        left_actions: list[dict[str, float]] | None = None
        if scripted_left_arm:
            left_actions = _scripted_left_actions(seed=episode_idx)
        else:
            env_probe = make_sim_env(seed=episode_idx)
            BALL_POSE[0] = env_probe.ball_start_pose()

        env = make_sim_env(seed=episode_idx)
        obs = env.reset()
        frames: list[np.ndarray] = [obs.cameras[render_cam_name].rgb.copy()]

        if onscreen_render:
            ax = plt.subplot()
            plt_img = ax.imshow(obs.cameras[render_cam_name].rgb)
            plt.ion()

        horizon = 1
        right_chunk = None
        episode_max = 0.0
        dt = 1.0 / fps
        for i in range(EPISODE_LENGTH):
            idx_in_horizon = i % horizon
            if idx_in_horizon == 0:
                predictions: dict[DataType, dict[str, BatchedNCData]] = policy.predict(
                    sync_point=_obs_to_sync_point(obs, timestamp=i * dt),
                    timeout=5,
                )
                joint_target_positions = cast(
                    dict[str, BatchedJointData],
                    predictions[DataType.JOINT_TARGET_POSITIONS],
                )
                right_arm = torch.cat(
                    [
                        joint_target_positions[name].value
                        for name in BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
                    ],
                    dim=2,
                )
                right_open_amount = joint_target_positions[
                    BimanualViperXTask.RIGHT_GRIPPER_OPEN
                ].value
                right_chunk = (
                    torch.cat([right_arm, right_open_amount], dim=2).cpu().numpy()[0]
                )
                horizon = len(right_chunk)
                if chunk_execute_steps is not None:
                    horizon = min(horizon, chunk_execute_steps)

            right_action = right_chunk[idx_in_horizon]
            if scripted_left_arm:
                left_action = _left_action_array(left_actions, i)
            else:
                raise RuntimeError(
                    "This rollout script expects --scripted_left_arm for "
                    "right-arm-only models."
                )
            mj_action = np.concatenate([left_action, right_action])

            obs, reward, done = env.step(mj_action)
            episode_max = max(episode_max, reward)
            frames.append(obs.cameras[render_cam_name].rgb.copy())

            if onscreen_render:
                plt_img.set_data(obs.cameras[render_cam_name].rgb)
                plt.pause(0.002)

            if done:
                print(f"Episode {episode_idx} done")
                break

        if episode_max >= MAX_REWARD:
            successes += 1
            print(f"Episode {episode_idx} successful " f"(max reward {episode_max}).")
        else:
            print(f"Episode {episode_idx} failed (max reward {episode_max}).")

        if save_dir is not None:
            mp4_path = save_dir / f"rollout_{episode_idx:02d}.mp4"
            _write_mp4(mp4_path, frames, fps=fps)
            print(f"Saved {mp4_path} ({len(frames)} frames)")

        if onscreen_render:
            plt.close()

    success_rate = successes / num_rollouts if num_rollouts else 0.0
    print(f"Successes: {successes}/{num_rollouts}")
    print(f"Success rate: {success_rate:.2%}")
    policy.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_run_name", type=str, default=TRAINING_JOB_NAME)
    parser.add_argument("--model_file", type=str, default=None)
    parser.add_argument("--num_rollouts", type=int, default=10)
    parser.add_argument(
        "--cache_observation_history",
        action="store_true",
        default=True,
        help="Cache observations so H_obs>1 models assemble a window.",
    )
    parser.add_argument(
        "--no_cache_observation_history",
        action="store_false",
        dest="cache_observation_history",
    )
    parser.add_argument(
        "--scripted_left_arm",
        action="store_true",
        default=True,
        help="Drive the left arm with the collection scripted throw policy.",
    )
    parser.add_argument(
        "--learned_left_arm",
        action="store_false",
        dest="scripted_left_arm",
        help="Do not use the scripted left arm (unsupported for right-arm-only).",
    )
    parser.add_argument(
        "--save_mp4",
        type=str,
        default=None,
        help="Directory to write rollout mp4 files.",
    )
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument(
        "--chunk_execute_steps",
        type=int,
        default=None,
        help=(
            "Number of predicted actions to execute from each chunk before "
            "re-querying the policy. Default: use the full predicted horizon."
        ),
    )
    parser.add_argument("--onscreen", action="store_true", default=False)
    main(vars(parser.parse_args()))
