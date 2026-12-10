"""This example demonstrates how you can run a local policy rollout
in a VX300s environment using Neuracore."""

import argparse
from pathlib import Path
from typing import cast

import numpy as np
import torch
from common.base_env import BimanualViperXTask
from common.transfer_cube import BIMANUAL_VIPERX_URDF_PATH, BOX_POSE, make_sim_env
from neuracore_types import (
    BatchedJointData,
    BatchedNCData,
    DataType,
    EmbodimentDescription,
)

import neuracore as nc

TRAINING_JOB_NAME = "MyTrainingJob"

CAMERA_NAMES = ["angle"]

# Specification of the order that will be fed into the model
INPUT_EMBODIMENT_DESCRIPTION: EmbodimentDescription = {
    DataType.JOINT_POSITIONS: {
        i: name
        for i, name in enumerate(
            BimanualViperXTask.LEFT_ARM_JOINT_NAMES
            + BimanualViperXTask.LEFT_GRIPPER_JOINT_NAMES
            + BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
            + BimanualViperXTask.RIGHT_GRIPPER_JOINT_NAMES
        )
    },
    DataType.RGB_IMAGES: {i: name for i, name in enumerate(CAMERA_NAMES)},
}

OUTPUT_EMBODIMENT_DESCRIPTION: EmbodimentDescription = {
    DataType.JOINT_TARGET_POSITIONS: {
        i: name
        for i, name in enumerate(
            BimanualViperXTask.LEFT_ARM_JOINT_NAMES
            + [BimanualViperXTask.LEFT_GRIPPER_OPEN]
            + BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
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


def main(args: dict):
    nc.login()
    nc.connect_robot(
        robot_name="Mujoco VX300s",
        urdf_path=str(BIMANUAL_VIPERX_URDF_PATH),
        overwrite=False,
    )
    policy_kwargs = {
        "cache_observation_history": args["cache_observation_history"],
    }
    if args["model_file"]:
        policy = nc.policy(model_file=args["model_file"], **policy_kwargs)
    else:
        policy = nc.policy(train_run_name=args["train_run_name"], **policy_kwargs)

    onscreen_render = args["onscreen"]
    render_cam_name = CAMERA_NAMES[0]
    num_rollouts = args["num_rollouts"]
    save_dir = Path(args["save_mp4"]) if args["save_mp4"] else None
    fps = args["fps"]

    plt_img = None
    if onscreen_render:
        import matplotlib.pyplot as plt

    for episode_idx in range(num_rollouts):
        print(f"{episode_idx=}")
        policy.reset()

        env = make_sim_env()
        BOX_POSE[0] = env.sample_box_pose()
        obs = env.reset()
        frames: list[np.ndarray] = [obs.cameras[render_cam_name].rgb.copy()]

        if onscreen_render:
            ax = plt.subplot()
            plt_img = ax.imshow(obs.cameras[render_cam_name].rgb)
            plt.ion()

        horizon = 1
        mj_action = None
        for i in range(400):
            nc.log_joint_positions(positions=obs.qpos)
            for key, value in obs.cameras.items():
                if key in CAMERA_NAMES:
                    nc.log_rgb(key, value.rgb)

            idx_in_horizon = i % horizon
            if idx_in_horizon == 0:
                predictions: dict[DataType, dict[str, BatchedNCData]] = policy.predict(
                    timeout=5
                )
                joint_target_positions = cast(
                    dict[str, BatchedJointData],
                    predictions[DataType.JOINT_TARGET_POSITIONS],
                )
                left_arm = torch.cat(
                    [
                        joint_target_positions[name].value
                        for name in BimanualViperXTask.LEFT_ARM_JOINT_NAMES
                    ],
                    dim=2,
                )
                right_arm = torch.cat(
                    [
                        joint_target_positions[name].value
                        for name in BimanualViperXTask.RIGHT_ARM_JOINT_NAMES
                    ],
                    dim=2,
                )
                left_open_amount = joint_target_positions[
                    BimanualViperXTask.LEFT_GRIPPER_OPEN
                ].value
                right_open_amount = joint_target_positions[
                    BimanualViperXTask.RIGHT_GRIPPER_OPEN
                ].value
                batched_action = (
                    torch.cat(
                        [left_arm, left_open_amount, right_arm, right_open_amount],
                        dim=2,
                    )
                    .cpu()
                    .numpy()
                )
                mj_action = batched_action[0]
                horizon = len(mj_action)

            obs, reward, done = env.step(mj_action[idx_in_horizon])
            frames.append(obs.cameras[render_cam_name].rgb.copy())

            if onscreen_render:
                plt_img.set_data(obs.cameras[render_cam_name].rgb)
                plt.pause(0.002)

            if done:
                print(f"Episode {episode_idx} done")
                break
        if reward == 4:
            print(f"Episode {episode_idx} successful.")
        else:
            print(f"Episode {episode_idx} failed.")

        if save_dir is not None:
            mp4_path = save_dir / f"rollout_{episode_idx:02d}.mp4"
            _write_mp4(mp4_path, frames, fps=fps)
            print(f"Saved {mp4_path} ({len(frames)} frames)")

        if onscreen_render:
            plt.close()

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
        "--save_mp4",
        type=str,
        default=None,
        help="Directory to write rollout mp4 files.",
    )
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--onscreen", action="store_true", default=False)
    main(vars(parser.parse_args()))
