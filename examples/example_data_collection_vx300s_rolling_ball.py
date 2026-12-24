"""This example demonstrates how you can collect data from a VX300s environment
where the left arm rolls a red ball across the table and the right arm
catches it while it is still moving, and record it to Neuracore."""

import argparse
import time

from common.base_env import Observation
from common.rolling_ball import BIMANUAL_VIPERX_URDF_PATH
from common.rollout_utils import rollout_rolling_ball_policy

import neuracore as nc

INSTRUCTION = "Roll the ball across the table and catch it with the other arm"
CAM_NAME = "angle"


class EpisodeLogger:
    """Logs each simulated step of an episode to Neuracore."""

    def __init__(self, timestamp: float, dt: float = 0.02) -> None:
        """Initialize the logger.

        Args:
            timestamp: Timestamp of the first logged step.
            dt: Simulation timestep in seconds.
        """
        self.timestamp = timestamp
        self.dt = dt

    def __call__(self, obs: Observation, action: dict[str, float]) -> None:
        """Log one simulation step.

        Args:
            obs: Observation at this step.
            action: Joint target positions that follow this observation.
        """
        t = self.timestamp
        nc.log_joint_positions(positions=obs.qpos, timestamp=t)
        nc.log_joint_velocities(velocities=obs.qvel, timestamp=t)
        nc.log_joint_target_positions(target_positions=action, timestamp=t)
        nc.log_language(name="instruction", language=INSTRUCTION, timestamp=t)
        nc.log_rgb(name=CAM_NAME, rgb=obs.cameras[CAM_NAME].rgb, timestamp=t)
        self.timestamp = t + self.dt


def main(args):
    """Main function for running the rolling ball demo and logging it."""

    # Initialize neuracore
    nc.login()
    nc.connect_robot(
        robot_name="Mujoco VX300s",
        urdf_path=str(BIMANUAL_VIPERX_URDF_PATH),
        overwrite=False,
    )

    # Setup parameters
    record = args["record"]
    num_episodes = args["num_episodes"]

    if record:
        nc.set_video_encoding_options(codec=args["codec"])
        if args["reuse_dataset"]:
            nc.get_dataset(name=args["dataset_name"])
            print(
                f"Reusing Dataset {args['dataset_name']!r} "
                f"(video codec {args['codec']})..."
            )
        else:
            nc.create_dataset(
                name=args["dataset_name"],
                description=args["dataset_description"],
            )
            print(
                f"Created Dataset {args['dataset_name']!r} "
                f"(video codec {args['codec']})..."
            )

    try:
        for episode_idx in range(num_episodes):
            print(f"Starting episode {episode_idx}")

            if record:
                nc.start_recording()

            # The episode is logged as it is simulated: the ball is in motion
            # when it is grasped, so the trajectory cannot be replayed open
            # loop without the catch drifting out of sync.
            log_step = EpisodeLogger(time.time())

            # Each episode gets its own throw direction and speed, so the ball
            # rolls differently every time.
            _, reward = rollout_rolling_ball_policy(
                seed=args["seed"] + episode_idx, step_callback=log_step
            )

            if record:
                print("Finishing recording...")
                nc.stop_recording()
                print("Finished recording!")

            if reward < 4:
                print(
                    f"Episode {episode_idx}: the ball was not lifted "
                    f"(reward {reward})"
                )
            print(f"Episode {episode_idx} done")
            pause = args["episode_pause"]
            if pause > 0 and episode_idx + 1 < num_episodes:
                time.sleep(pause)
    except KeyboardInterrupt:
        if record:
            nc.cancel_recording()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--num_episodes",
        type=int,
        help="Number of episodes to run",
        default=50,
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed of the first episode; later episodes increment it",
        default=0,
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Whether to record with neuracore",
        default=False,
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="My Rolling Ball Dataset",
        help="Name of the dataset created when --record is set",
    )
    parser.add_argument(
        "--dataset_description",
        type=str,
        default="Bimanual throw and catch of a rolling ball",
        help="Description of the dataset created when --record is set",
    )
    parser.add_argument(
        "--codec",
        type=str,
        default=nc.Codec.H264_FAST.value,
        help="RGB video codec. Lossy options: h264_fast, h264_medium. "
        "Lossless: h264_lossless.",
    )
    parser.add_argument(
        "--reuse_dataset",
        action="store_true",
        help=(
            "Record into an existing dataset named --dataset_name "
            "instead of creating one"
        ),
    )
    parser.add_argument(
        "--episode_pause",
        type=float,
        default=0.0,
        help="Seconds to wait after each recorded episode so uploads can catch up",
    )

    main(vars(parser.parse_args()))
