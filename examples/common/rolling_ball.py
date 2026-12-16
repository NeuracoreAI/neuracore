"""Rolling ball catch task with joint and end-effector control modes.

The left arm rolls a red ball across the table, and the right arm has to
grasp the ball while it is still moving.
"""

from pathlib import Path

import mujoco
import numpy as np

from .base_env import BimanualViperXTask, Observation

# Global variable for ball state coordination between the end-effector
# rollout and the joint-control replay.
BALL_POSE: list[np.ndarray | None] = [None]

THIS_DIR = Path(__file__).parent.resolve()
ROBOT_ASSETS = THIS_DIR / "assets" / "robots"
VX300S_DIR = ROBOT_ASSETS / "vx300s"
BIMANUAL_VIPERX_MJCF_PATH = VX300S_DIR / "bimanual_viperx_rolling_ball.xml"
BIMANUAL_EE_VIPERX_MJCF_PATH = VX300S_DIR / "bimanual_viperx_ee_rolling_ball.xml"
BIMANUAL_VIPERX_URDF_PATH = VX300S_DIR / "bimanual_viperx_transfer_cube.urdf"

BALL_RADIUS: float = 0.025
# Fixed ball start, in front of the left arm and well inside its reach. The
# ball always starts here so that nothing the arms do before the left gripper
# closes on it varies from episode to episode; the variation across episodes
# is entirely in the direction and speed of the roll.
BALL_START_XY: tuple[float, float] = (-0.29, 0.50)
BALL_GEOM = "red_ball"
LEFT_FINGER_GEOMS = (
    "vx300s_left/10_left_gripper_finger",
    "vx300s_left/10_right_gripper_finger",
)
RIGHT_FINGER_GEOMS = (
    "vx300s_right/10_left_gripper_finger",
    "vx300s_right/10_right_gripper_finger",
)

# Ball is considered to be rolling above this planar speed (m/s).
ROLLING_SPEED_THRESHOLD: float = 0.03
# Centre height of a ball sitting on the table. The table surface is at z=0.
BALL_REST_Z: float = BALL_RADIUS
# A lift has to clear the table by this much. A one-step contact separation
# is a fraction of a millimetre, so this ignores grazes that merely break
# the table contact.
LIFT_CLEARANCE_M: float = 0.015
# How long the gripper must keep the ball above that height before the
# episode counts as a catch. One control step is 0.02 s.
LIFT_HOLD_S: float = 0.2


class _BallTaskMixin:
    """Shared ball bookkeeping for both control modes."""

    def _reset_ball_tracking(self) -> None:
        """Reset the per-episode flags used by the reward."""
        self._left_arm_touched = False
        self._ball_was_rolling = False
        self._caught_while_rolling = False
        self._lift_hold_steps = 0
        self._lift_latched = False

    @property
    def ball_qpos_adr(self) -> int:
        """Index of the ball free joint inside ``data.qpos``."""
        joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_ball_joint"
        )
        return int(self.model.jnt_qposadr[joint_id])

    @property
    def ball_qvel_adr(self) -> int:
        """Index of the ball free joint inside ``data.qvel``."""
        joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_ball_joint"
        )
        return int(self.model.jnt_dofadr[joint_id])

    def get_ball_position(self) -> np.ndarray:
        """Get the ball centre position.

        Returns:
            3-element xyz position of the ball.
        """
        adr = self.ball_qpos_adr
        return self.data.qpos[adr : adr + 3].copy()

    def get_ball_velocity(self) -> np.ndarray:
        """Get the ball linear velocity.

        Returns:
            3-element linear velocity of the ball.
        """
        adr = self.ball_qvel_adr
        return self.data.qvel[adr : adr + 3].copy()

    def get_env_state(self) -> np.ndarray:
        """Get the ball pose and velocity as environment state.

        Returns:
            13-element array holding the ball position, orientation,
            linear velocity and angular velocity.
        """
        qpos_start = self.ball_qpos_adr
        qvel_start = self.ball_qvel_adr
        return np.concatenate([
            self.data.qpos[qpos_start : qpos_start + 7].copy(),
            self.data.qvel[qvel_start : qvel_start + 6].copy(),
        ])

    def ball_start_pose(self) -> np.ndarray:
        """Ball start pose in front of the left arm.

        The pose is the same in every episode, so that the approach of either
        arm cannot betray where the ball is about to be rolled.

        Returns:
            Ball pose array (position + quaternion).
        """
        position = np.array([BALL_START_XY[0], BALL_START_XY[1], BALL_RADIUS])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        return np.concatenate([position, quat])

    def _get_all_contact_pairs(self) -> list[tuple[str, str]]:
        """Get all current contact pairs in simulation.

        Returns:
            List of (geom1_name, geom2_name) contact pairs.
        """
        contact_pairs = []
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1
            )
            geom2_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2
            )
            if geom1_name and geom2_name:
                contact_pairs.append((geom1_name, geom2_name))
        return contact_pairs

    def get_reward(self) -> float:
        """Calculate reward based on throw, roll and catch progress.

        Returns:
            Reward value:
                0: nothing happened yet.
                1: the left arm has hold of the ball.
                2: the ball is rolling.
                3: the right gripper touched the ball.
                4: the right gripper held the ball clearly above the table
                   for ``LIFT_HOLD_S`` seconds. Stays at 4 for the rest of
                   the episode once that hold has happened.
        """
        if not hasattr(self, "_left_arm_touched"):
            self._reset_ball_tracking()

        contact_pairs = {
            frozenset((geom_a, geom_b))
            for geom_a, geom_b in self._get_all_contact_pairs()
        }
        touch_left_gripper = self._fingers_touch(contact_pairs, LEFT_FINGER_GEOMS)
        touch_right_gripper = self._fingers_touch(contact_pairs, RIGHT_FINGER_GEOMS)

        planar_speed = float(np.linalg.norm(self.get_ball_velocity()[:2]))
        rolling = planar_speed > ROLLING_SPEED_THRESHOLD

        self._left_arm_touched |= touch_left_gripper
        self._ball_was_rolling |= rolling
        if touch_right_gripper and rolling:
            self._caught_while_rolling = True

        lifted = (
            touch_right_gripper
            and float(self.get_ball_position()[2]) > BALL_REST_Z + LIFT_CLEARANCE_M
        )
        if lifted:
            self._lift_hold_steps += 1
        else:
            self._lift_hold_steps = 0
        hold_steps = max(1, int(round(LIFT_HOLD_S / self.dt)))
        if self._lift_hold_steps >= hold_steps:
            self._lift_latched = True

        if self._lift_latched:  # Held off the table
            return 4
        elif touch_right_gripper:  # Reached the ball
            return 3
        elif self._ball_was_rolling:  # Ball set rolling by the left arm
            return 2
        elif self._left_arm_touched:  # Left arm made contact
            return 1
        return 0

    @staticmethod
    def _fingers_touch(
        contact_pairs: set[frozenset[str]], finger_geoms: tuple[str, ...]
    ) -> bool:
        """Whether the ball is touching any of these finger geoms.

        MuJoCo does not order the two geoms in a contact, so the pair is
        stored as a set.
        """
        return any(
            frozenset((BALL_GEOM, name)) in contact_pairs for name in finger_geoms
        )

    @property
    def caught_while_rolling(self) -> bool:
        """Whether the right gripper reached the ball while it was moving."""
        return bool(getattr(self, "_caught_while_rolling", False))


class RollingBallTask(_BallTaskMixin, BimanualViperXTask):
    """Rolling ball catch task with joint position control.

    Use this environment to evaluate a policy in closed loop. The catch
    depends on the ball's momentum, so replaying a recorded action sequence
    open loop in this environment does not reproduce the scripted catch: the
    joint controller lags the welded end-effector rollout and the ball ends up
    somewhere else by the time the right arm closes.
    """

    def __init__(self, seed: int | None = None) -> None:
        """Initialize joint control rolling ball task.

        Args:
            seed: Optional random seed for reproducibility.
        """
        super().__init__(
            str(BIMANUAL_VIPERX_MJCF_PATH), random=np.random.default_rng(seed)
        )

    def before_step(self, action: np.ndarray) -> None:
        """Process joint control action before stepping.

        Args:
            action: 14-element action array
                [left_arm(6), left_grip(1), right_arm(6), right_grip(1)].
        """
        left_arm_action = action[:6]
        right_arm_action = action[7:13]

        left_gripper = self.unnormalize_gripper_position(action[6])
        right_gripper = self.unnormalize_gripper_position(action[13])

        self.data.ctrl[:] = np.concatenate([
            left_arm_action,
            [left_gripper, -left_gripper],
            right_arm_action,
            [right_gripper, -right_gripper],
        ])

    def initialize_episode(self) -> None:
        """Initialize episode with robot and ball placement."""
        self._reset_ball_tracking()

        self.data.qpos[:16] = self.START_ARM_POSE
        self.data.ctrl[:] = self.START_ARM_POSE

        # Replay the ball start pose recorded during the scripted rollout.
        ball_pose = BALL_POSE[0]
        if ball_pose is None:
            ball_pose = self.ball_start_pose()
        adr = self.ball_qpos_adr
        self.data.qpos[adr : adr + 7] = np.asarray(ball_pose)[:7]

        for _ in range(100):
            mujoco.mj_step(self.model, self.data)


class RollingBallEETask(_BallTaskMixin, BimanualViperXTask):
    """Rolling ball catch task with end-effector mocap control."""

    def __init__(self, seed: int | None = None) -> None:
        """Initialize end-effector control rolling ball task.

        Args:
            seed: Optional random seed for reproducibility.
        """
        super().__init__(
            str(BIMANUAL_EE_VIPERX_MJCF_PATH), random=np.random.default_rng(seed)
        )

    def before_step(self, action: np.ndarray) -> None:
        """Process mocap control action before stepping.

        Args:
            action: 16-element action array
                [left_pose(7), left_grip(1), right_pose(7), right_grip(1)].
        """
        a_len = len(action) // 2
        action_left = action[:a_len]
        action_right = action[a_len:]

        self.data.mocap_pos[0] = action_left[:3]
        self.data.mocap_quat[0] = action_left[3:7]
        self.data.mocap_pos[1] = action_right[:3]
        self.data.mocap_quat[1] = action_right[3:7]

        g_left_ctrl = self.unnormalize_gripper_position(action_left[7])
        g_right_ctrl = self.unnormalize_gripper_position(action_right[7])
        self.data.ctrl[:] = np.array(
            [g_left_ctrl, -g_left_ctrl, g_right_ctrl, -g_right_ctrl]
        )

    def initialize_robots(self) -> None:
        """Initialize robot positions and mocap targets."""
        self.data.qpos[:16] = self.START_ARM_POSE

        self.data.mocap_pos[0] = [-0.31718881, 0.5, 0.29525084]
        self.data.mocap_quat[0] = [1, 0, 0, 0]
        self.data.mocap_pos[1] = [0.31718881, 0.49999888, 0.29525084]
        self.data.mocap_quat[1] = [1, 0, 0, 0]

        close_gripper_control = np.array([
            self.GRIPPER_POSITION_CLOSE,
            -self.GRIPPER_POSITION_CLOSE,
            self.GRIPPER_POSITION_CLOSE,
            -self.GRIPPER_POSITION_CLOSE,
        ])
        self.data.ctrl[:] = close_gripper_control

        for _ in range(100):
            mujoco.mj_step(self.model, self.data)

    def initialize_episode(self) -> None:
        """Initialize episode with a randomized ball placement."""
        self._reset_ball_tracking()
        self.initialize_robots()

        ball_pose = self.ball_start_pose()
        adr = self.ball_qpos_adr
        self.data.qpos[adr : adr + 7] = ball_pose
        qvel_start = self.ball_qvel_adr
        self.data.qvel[qvel_start : qvel_start + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_observation(self) -> Observation:
        """Get observation including mocap poses and gripper controls.

        Returns:
            Enhanced observation with mocap and gripper data.
        """
        obs = super().get_observation()
        obs.mocap_pose_left = np.concatenate(
            [self.data.mocap_pos[0].copy(), self.data.mocap_quat[0].copy()]
        )
        obs.mocap_pose_right = np.concatenate(
            [self.data.mocap_pos[1].copy(), self.data.mocap_quat[1].copy()]
        )
        obs.gripper_ctrl = self.data.ctrl.copy()
        return obs


def make_sim_env(seed: int | None = None) -> RollingBallTask:
    """Create joint control rolling ball environment.

    Args:
        seed: Optional random seed for reproducibility.

    Returns:
        Configured RollingBallTask instance.
    """
    return RollingBallTask(seed=seed)


def make_ee_sim_env(seed: int | None = None) -> RollingBallEETask:
    """Create end-effector control rolling ball environment.

    Args:
        seed: Optional random seed for reproducibility.

    Returns:
        Configured RollingBallEETask instance.
    """
    return RollingBallEETask(seed=seed)
