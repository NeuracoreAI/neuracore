"""Scripted policy for the rolling ball catch task.

The left arm picks the ball up, rolls it across the table with a per-episode
direction and speed, and lets go of it; the right arm intercepts the moving
ball and lifts it off the table.
"""

import numpy as np
from pyquaternion import Quaternion

from .rolling_ball import BALL_START_XY
from .scripted_policy import BasePolicy, TimeStep, Waypoint

# Throw phase timing (in environment steps of 0.02 s). The left arm grasps the
# ball, accelerates it along the table and opens the gripper while still
# moving, so that the ball leaves at the speed of the stroke.
#
# The ball is not simply shoved along the table: the fingers of this gripper
# taper to a wedge that cannot reach below the centre of the ball without
# scraping the table, so a pushed ball is struck on its upper half, climbs the
# wedge and ends up underneath the fingers. Carrying it and letting go gives a
# clean, repeatable launch.
GRASP_APPROACH_STEP: int = 40
GRASP_DESCEND_STEP: int = 75
GRASP_CLOSE_STEP: int = 95
ROLL_START_STEP: int = 110
ROLL_STEPS: int = 25
RELEASE_STEPS: int = 10
RETREAT_STEPS: int = 35

# Step at which the right arm plans its interception from the observed ball
# motion, once the ball is rolling freely and clear of the left gripper.
REPLAN_STEP: int = ROLL_START_STEP + ROLL_STEPS + RELEASE_STEPS + 10

# Speed of the throwing stroke, in m/s. The ball leaves at roughly two thirds
# of this, the rest being lost as it settles into a roll. The range is kept
# narrow so the ball always reaches the right arm without rolling off the far
# edge of the table before it can be caught.
ROLL_SPEED_RANGE: tuple[float, float] = (0.24, 0.32)
# Heading of the throw relative to the +x axis, in degrees.
ROLL_ANGLE_RANGE_DEG: tuple[float, float] = (-6.0, 6.0)

# Geometry of the grasp and the throwing stroke.
GRASP_HOVER_HEIGHT: float = 0.12
CARRY_CLEARANCE: float = 0.004  # Ball clearance above the table while carried.
RETREAT_HEIGHT: float = 0.25

# Everything the arms do before the left gripper closes on the ball is fixed,
# so that the approach cannot betray this episode's throw. The ball starts in
# the same place every episode, both arms stage over that place, and the wrist
# does not turn towards the throw heading until it holds the ball.
GRASP_STAGE_XY: tuple[float, float] = BALL_START_XY
CATCH_STAGE_Y: float = BALL_START_XY[1]

# Interception geometry. With the gripper pointing straight down, the right
# arm can only grasp inside an annulus around its base, so the interception
# point is picked where the ball's path crosses that annulus.
RIGHT_BASE_XY: tuple[float, float] = (0.469, 0.5)
CATCH_REACH_LIMITS: tuple[float, float] = (0.15, 0.21)
CATCH_REACH_PREFERRED: float = 0.19
CATCH_READY_HEIGHT: float = 0.18
CATCH_HOVER_HEIGHT: float = 0.12
CATCH_DESCEND_HEIGHT: float = 0.05
CATCH_GRASP_HEIGHT: float = 0.025  # Ball centre height.
CATCH_CLOSE_STEPS: int = 15  # Steps spent closing around the ball.
CATCH_WAIT_STEPS: int = 20  # Steps the open gripper waits in the ball's path.
CATCH_DRIFT: float = 0.02  # Distance the gripper drifts along while closing.
# The welded arm lags its commanded pose; aim this far down-track of the ball.
CATCH_LAG_COMPENSATION: float = 0.015
CATCH_LIFT_STEPS: int = 45
CATCH_LIFT_HEIGHT: float = 0.20
MIN_CATCH_LEAD: int = 45  # Minimum steps needed to get the arm in position.
MAX_CATCH_LEAD: int = 140

# Linear deceleration of the rolling ball, in m/s^2, measured from the model.
BALL_DECELERATION: float = 0.0112

EPISODE_LENGTH: int = 400


class ThrowAndCatchPolicy(BasePolicy):
    """Left arm rolls the ball away; the right arm catches it while it moves."""

    def __init__(
        self,
        inject_noise: bool = False,
        seed: int | None = None,
    ) -> None:
        """Initialize the throw and catch policy.

        Args:
            inject_noise: Whether to inject noise into actions.
            seed: Optional seed controlling the per-episode throw direction
                and speed.
        """
        super().__init__(inject_noise)
        self._rng = np.random.default_rng(seed)
        self.roll_speed: float = 0.0
        self.roll_angle_deg: float = 0.0
        self.catch_step: int = 0
        self._replanned = False
        self._init_right_quat = np.array([1.0, 0.0, 0.0, 0.0])

    def __call__(self, ts: TimeStep) -> np.ndarray:
        """Execute the policy, replanning the catch once the ball rolls.

        Args:
            ts: Current timestep.

        Returns:
            Action array for both arms.
        """
        if self.step_count == REPLAN_STEP and not self._replanned:
            self._plan_interception(ts)
            self._replanned = True
        return super().__call__(ts)

    def generate_trajectory(self, ts_first: TimeStep) -> None:
        """Generate the throwing stroke and a holding right-arm trajectory.

        Args:
            ts_first: Initial timestep with observation data.
        """
        obs = ts_first.observation
        init_left = np.asarray(obs["mocap_pose_left"])
        init_right = np.asarray(obs["mocap_pose_right"])
        ball_xyz = np.asarray(obs["env_state"])[:3]
        self._init_right_quat = np.asarray(init_right[3:])

        # Sample this episode's throw direction and speed.
        self.roll_speed = float(self._rng.uniform(*ROLL_SPEED_RANGE))
        self.roll_angle_deg = float(self._rng.uniform(*ROLL_ANGLE_RANGE_DEG))
        forward = _heading(self.roll_angle_deg)

        # Approach with the gripper pointing straight down in a fixed
        # orientation, then, once the ball is held, turn the wrist so the
        # fingers close across the throw direction and open clear of the ball.
        grasp_quat = (
            Quaternion(init_left[3:]) * Quaternion(axis=[0.0, 1.0, 0.0], degrees=90.0)
        ).elements
        throw_quat = (
            Quaternion(axis=[0.0, 0.0, 1.0], degrees=self.roll_angle_deg)
            * Quaternion(grasp_quat)
        ).elements

        grasp_xyz = np.array([ball_xyz[0], ball_xyz[1], CATCH_GRASP_HEIGHT])
        stage_xyz = np.array([
            GRASP_STAGE_XY[0],
            GRASP_STAGE_XY[1],
            CATCH_GRASP_HEIGHT + GRASP_HOVER_HEIGHT,
        ])
        carry_xyz = grasp_xyz + np.array([0.0, 0.0, CARRY_CLEARANCE])
        stroke = self.roll_speed * ROLL_STEPS * 0.02
        release_xyz = carry_xyz + forward * stroke
        follow_xyz = release_xyz + forward * self.roll_speed * RELEASE_STEPS * 0.02
        release_step = ROLL_START_STEP + ROLL_STEPS
        open_step = release_step + RELEASE_STEPS

        self.left_trajectory = [
            Waypoint(t=0, xyz=init_left[:3], quat=init_left[3:], gripper=0),
            Waypoint(  # Stage over a fixed point, gripper open
                t=GRASP_APPROACH_STEP,
                xyz=stage_xyz,
                quat=grasp_quat,
                gripper=1,
            ),
            Waypoint(  # Drop around the ball
                t=GRASP_DESCEND_STEP, xyz=grasp_xyz, quat=grasp_quat, gripper=1
            ),
            Waypoint(  # Close on the ball
                t=GRASP_CLOSE_STEP, xyz=grasp_xyz, quat=grasp_quat, gripper=0
            ),
            Waypoint(  # Lift it clear of the table and turn into the throw
                t=ROLL_START_STEP, xyz=carry_xyz, quat=throw_quat, gripper=0
            ),
            Waypoint(  # Accelerate along the throw direction
                t=release_step, xyz=release_xyz, quat=throw_quat, gripper=0
            ),
            Waypoint(  # Open while still moving, so the ball keeps the speed
                t=open_step, xyz=follow_xyz, quat=throw_quat, gripper=1
            ),
            Waypoint(  # Lift away from the rolling ball
                t=open_step + RETREAT_STEPS,
                xyz=follow_xyz - forward * 0.12 + np.array([0.0, 0.0, RETREAT_HEIGHT]),
                quat=throw_quat,
                gripper=1,
            ),
            Waypoint(
                t=EPISODE_LENGTH,
                xyz=follow_xyz - forward * 0.12 + np.array([0.0, 0.0, RETREAT_HEIGHT]),
                quat=throw_quat,
                gripper=1,
            ),
        ]

        # The right arm moves to a ready pose above the interception area,
        # gripper open and pointing down, so that it only has to drop onto the
        # ball once the roll has been measured. Replaced at REPLAN_STEP.
        ready_quat = (
            Quaternion(init_right[3:]) * Quaternion(axis=[0.0, 1.0, 0.0], degrees=-90.0)
        ).elements
        ready_xyz = np.array([
            RIGHT_BASE_XY[0] - CATCH_REACH_PREFERRED,
            CATCH_STAGE_Y,
            CATCH_READY_HEIGHT,
        ])
        self.right_trajectory = [
            Waypoint(t=0, xyz=init_right[:3], quat=init_right[3:], gripper=0),
            Waypoint(
                t=GRASP_APPROACH_STEP,
                xyz=ready_xyz + np.array([0.0, 0.0, 0.1]),
                quat=ready_quat,
                gripper=1,
            ),
            Waypoint(t=GRASP_CLOSE_STEP, xyz=ready_xyz, quat=ready_quat, gripper=1),
            Waypoint(t=EPISODE_LENGTH, xyz=ready_xyz, quat=ready_quat, gripper=1),
        ]

    def _plan_interception(self, ts: TimeStep) -> None:
        """Replan the right arm from the measured ball motion.

        Args:
            ts: Timestep whose observation holds the current ball state.
        """
        obs = ts.observation
        env_state = np.asarray(obs["env_state"])
        ball_xyz = env_state[:3]
        ball_vel = env_state[7:10]
        mocap_right = np.asarray(obs["mocap_pose_right"])

        speed = float(np.linalg.norm(ball_vel[:2]))
        direction = ball_vel[:2] / speed if speed > 1e-6 else np.array([1.0, 0.0])

        def predict(step: int) -> np.ndarray:
            """Predict the ball centre at an absolute episode step."""
            dt = max(step - self.step_count, 0) * 0.02
            travel = max(speed * dt - 0.5 * BALL_DECELERATION * dt * dt, 0.0)
            if speed > 1e-6:
                travel = min(travel, 0.5 * speed * speed / BALL_DECELERATION)
            xy = ball_xyz[:2] + direction * travel
            return np.array([xy[0], xy[1], CATCH_GRASP_HEIGHT])

        def reach(step: int) -> float:
            """Distance from the right arm's base to the predicted ball."""
            return float(np.linalg.norm(predict(step)[:2] - np.array(RIGHT_BASE_XY)))

        # Intercept the ball where its path crosses the arm's reachable
        # annulus, leaving the arm enough time to get there and the ball enough
        # table to roll on. If the ball never enters the annulus, aim for the
        # closest approach instead.
        last_step = min(
            self.step_count + MAX_CATCH_LEAD,
            EPISODE_LENGTH - CATCH_CLOSE_STEPS - CATCH_LIFT_STEPS - 5,
        )
        steps = range(self.step_count + MIN_CATCH_LEAD, last_step + 1)
        reachable = [step for step in steps if reach(step) <= CATCH_REACH_LIMITS[1]]
        if reachable:
            # Prefer the first reachable moment that is not too close in.
            comfortable = [
                step for step in reachable if reach(step) >= CATCH_REACH_LIMITS[0]
            ]
            catch_step = comfortable[0] if comfortable else reachable[0]
        else:
            catch_step = min(
                steps, key=lambda step: abs(reach(step) - CATCH_REACH_PREFERRED)
            )
        self.catch_step = catch_step

        lag_offset = np.array([direction[0], direction[1], 0.0]) * (
            CATCH_LAG_COMPENSATION
        )
        catch_xyz = predict(catch_step) + lag_offset
        release_step = catch_step + CATCH_CLOSE_STEPS
        release_xyz = catch_xyz + np.array([direction[0], direction[1], 0.0]) * (
            CATCH_DRIFT
        )

        # Point the right gripper down, fingers closing across the roll
        # direction so the rolling ball is trapped between them.
        roll_deg = float(np.degrees(np.arctan2(direction[1], direction[0])))
        catch_quat = (
            Quaternion(axis=[0.0, 0.0, 1.0], degrees=roll_deg)
            * Quaternion(self._init_right_quat)
            * Quaternion(axis=[0.0, 1.0, 0.0], degrees=-90.0)
        ).elements

        lift_xyz = release_xyz + np.array([0.0, 0.0, CATCH_LIFT_HEIGHT])
        lead = catch_step - self.step_count
        hover_step = catch_step - max(int(0.7 * lead), CATCH_WAIT_STEPS + 8)
        arrive_step = catch_step - CATCH_WAIT_STEPS

        self.right_trajectory = [
            Waypoint(
                t=self.step_count,
                xyz=mocap_right[:3],
                quat=mocap_right[3:],
                gripper=1,
            ),
            Waypoint(  # Move above the interception point
                t=hover_step,
                xyz=catch_xyz + np.array([0.0, 0.0, CATCH_HOVER_HEIGHT]),
                quat=catch_quat,
                gripper=1,
            ),
            Waypoint(  # Drop into the ball's path, open, and wait there
                t=arrive_step, xyz=catch_xyz, quat=catch_quat, gripper=1
            ),
            Waypoint(  # The rolling ball arrives between the fingers
                t=catch_step, xyz=catch_xyz, quat=catch_quat, gripper=1
            ),
            Waypoint(  # Close while drifting along with the ball
                t=release_step, xyz=release_xyz, quat=catch_quat, gripper=0
            ),
            Waypoint(  # Lift the ball off the table
                t=release_step + CATCH_LIFT_STEPS,
                xyz=lift_xyz,
                quat=catch_quat,
                gripper=0,
            ),
            Waypoint(t=EPISODE_LENGTH, xyz=lift_xyz, quat=catch_quat, gripper=0),
        ]

        # ``BasePolicy`` pops the waypoint whose time matches the current step.
        self.curr_right_waypoint = None


def _heading(angle_deg: float) -> np.ndarray:
    """Unit heading vector in the table plane.

    Args:
        angle_deg: Heading relative to the +x axis, in degrees.

    Returns:
        3-element unit vector.
    """
    angle = np.deg2rad(angle_deg)
    return np.array([np.cos(angle), np.sin(angle), 0.0])
