"""Utilities for rolling out policies and collecting trajectories."""

from collections.abc import Callable

from .base_env import BimanualViperXTask, Observation
from .scripted_policy import PickAndTransferPolicy
from .transfer_cube import BOX_POSE, make_ee_sim_env


def rollout_policy(
    inject_noise: bool = False,
    onscreen_render: bool = False,
    render_cam_name: str = "angle",
) -> list[dict[str, float]]:
    """Roll out the pick and transfer policy and return action trajectory.

    Args:
        inject_noise: Whether to inject noise into policy actions.
        onscreen_render: Whether to render episode onscreen.
        render_cam_name: Camera name for rendering.

    Returns:
        List of action dictionaries for each timestep.
    """
    # Setup environment and policy
    env = make_ee_sim_env()
    obs = env.reset()
    episode = [obs]
    policy = PickAndTransferPolicy(inject_noise)

    # Setup visualization if requested
    plt_img = None
    if onscreen_render:
        import matplotlib.pyplot as plt

        ax = plt.subplot()
        plt_img = ax.imshow(obs.cameras[render_cam_name].rgb)
        plt.ion()

    # Execute policy for full episode
    for step in range(BimanualViperXTask.EPISODE_LENGTH):
        # Create timestep-like object for policy
        ts = type("TimeStep", (), {"observation": obs.model_dump()})()
        action = policy(ts)

        obs, reward, done = env.step(action)
        obs.reward = reward
        episode.append(obs)

        # Update visualization
        if onscreen_render and plt_img is not None:
            plt_img.set_data(obs.cameras[render_cam_name].rgb)
            plt.pause(0.002)

        if done:
            break

    # Clean up visualization
    if onscreen_render:
        plt.close()

    # Extract action trajectory
    action_traj = []
    for obs in episode:
        if hasattr(obs, "qpos") and hasattr(obs, "gripper_ctrl"):
            joint_action = _extract_joint_action(obs)
            action_traj.append(joint_action)

    # Store initial environment state globally
    if episode:
        BOX_POSE[0] = episode[0].env_state.copy()

    return action_traj


def _extract_joint_action(obs) -> dict[str, float]:
    """Extract joint action dictionary from observation.

    Args:
        obs: Observation containing joint positions and gripper control.

    Returns:
        Dictionary mapping joint names to action values.
    """
    joint_dict = obs.qpos.copy()
    ctrl = obs.gripper_ctrl

    # Split into left and right joint actions
    joint_items = list(joint_dict.items())
    left_joint_actions = {k: v for k, v in joint_items[:6]}
    right_joint_actions = {k: v for k, v in joint_items[8:14]}  # Skip gripper joints

    # Create complete action dictionary
    joint_action = {}
    joint_action.update(left_joint_actions)
    joint_action["vx300s_left/gripper_open"] = (
        BimanualViperXTask.normalize_gripper_position(ctrl[0])
    )
    joint_action.update(right_joint_actions)
    joint_action["vx300s_right/gripper_open"] = (
        BimanualViperXTask.normalize_gripper_position(ctrl[2])
    )

    return joint_action


def rollout_rolling_ball_policy(
    inject_noise: bool = False,
    onscreen_render: bool = False,
    render_cam_name: str = "angle",
    seed: int | None = None,
    step_callback: Callable[[Observation, dict[str, float]], None] | None = None,
) -> tuple[list[dict[str, float]], float]:
    """Roll out the throw and catch policy on the rolling ball task.

    The left arm picks the red ball up, rolls it across the table and lets go
    of it, and the right arm grasps it while it is still moving. The direction
    and speed of the roll vary from episode to episode.

    Unlike the transfer cube task, the outcome here depends on the ball's
    momentum, which an open loop joint replay does not reproduce faithfully.
    The episode is therefore logged as it is rolled out, through
    ``step_callback``, which is called once per step with the observation and
    the joint action that follows it.

    Args:
        inject_noise: Whether to inject noise into policy actions.
        onscreen_render: Whether to render episode onscreen.
        render_cam_name: Camera name for rendering.
        seed: Optional seed for the ball placement and the throw parameters.
        step_callback: Called with ``(observation, joint_action)`` per step.

    Returns:
        Tuple of (action trajectory, final reward).
    """
    from .rolling_ball import BALL_POSE, make_ee_sim_env
    from .rolling_ball_policy import ThrowAndCatchPolicy

    env = make_ee_sim_env(seed=seed)
    obs = env.reset()
    policy = ThrowAndCatchPolicy(inject_noise, seed=seed)

    plt_img = None
    if onscreen_render:
        import matplotlib.pyplot as plt

        ax = plt.subplot()
        plt_img = ax.imshow(obs.cameras[render_cam_name].rgb)
        plt.ion()

    # Store the ball start pose so that the task can be reproduced.
    BALL_POSE[0] = obs.env_state.copy()[:7]

    action_traj = [_extract_joint_action(obs)]
    reward = 0.0
    for _ in range(BimanualViperXTask.EPISODE_LENGTH):
        ts = type("TimeStep", (), {"observation": obs.model_dump()})()
        action = policy(ts)

        prev_obs = obs
        obs, reward, done = env.step(action)
        obs.reward = reward

        joint_action = _extract_joint_action(obs)
        action_traj.append(joint_action)
        if step_callback is not None:
            step_callback(prev_obs, joint_action)

        if onscreen_render and plt_img is not None:
            plt_img.set_data(obs.cameras[render_cam_name].rgb)
            plt.pause(0.002)

        if done:
            break

    if onscreen_render:
        plt.close()

    return action_traj, reward
