"""Scripted waypoint expert for PickPlace4x4.

The expert moves the gripper (the TCP, between the fingertips) through a fixed
sequence of waypoints: above the cube, down, close, up, above the zone, down,
open, up. Every waypoint-to-waypoint segment is a straight line whose motion
profile comes from `ruckig`, so the gripper's speed, acceleration and jerk stay
within the limits in `MotionLimits`. Varying those limits per demo is how the
dataset gets its execution style.

Actions are for the `pd_ee_pose` controller: an absolute TCP pose in the
robot-base frame as [x, y, z, roll, pitch, yaw] (XYZ Euler angles), followed by
the gripper command in [-1, 1] (-1 closed, 1 open). Build them with
`ee_pose_action`, which the recorder and the deployed policy should share so
both talk to the controller the same way.

Each step is tagged with the phase it belongs to (see `Phase`), so later code
can measure speed and jerk during, for example, the carry only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np
import torch
from mani_skill.utils.geometry.rotation_conversions import euler_angles_to_matrix, matrix_to_euler_angles
from ruckig import InputParameter, OutputParameter, Result, Ruckig

from .intents import Intent

GRIPPER_OPEN = 1.0
GRIPPER_CLOSED = -1.0


class Phase(str, Enum):
    """Phase of each control step. The recorded index is the order below (0-8)."""

    APPROACH = "approach"  # from the start pose to above the cube
    DESCEND = "descend"  # down to the grasp height
    GRASP = "grasp"  # gripper closing, arm still
    LIFT = "lift"  # up to the carry height
    CARRY = "carry"  # across to above the zone
    LOWER = "lower"  # down to the release height
    RELEASE = "release"  # gripper opening, arm still
    RETREAT = "retreat"  # back up, clear of the cube
    REDIRECT = "redirect"  # across to a new zone after the destination changed (redirect.py)


PHASE_INDEX = {phase: i for i, phase in enumerate(Phase)}


@dataclass(frozen=True)
class MotionLimits:
    """Limits on the gripper's motion along each straight-line segment.

    Speed, acceleration and jerk are for the TCP position (m/s, m/s^2, m/s^3).
    Yaw limits only matter while the gripper turns to match the cube.
    """

    max_speed: float = 0.25
    max_accel: float = 1.0
    max_jerk: float = 10.0
    max_yaw_rate: float = 1.5  # rad/s
    max_yaw_accel: float = 6.0  # rad/s^2
    max_yaw_jerk: float = 60.0  # rad/s^3


@dataclass(frozen=True)
class ExpertConfig:
    limits: MotionLimits = field(default_factory=MotionLimits)
    # TCP heights above the table surface (m). The cube's center is at its half size.
    hover_height: float = 0.12
    grasp_depth_below_center: float = 0.0
    release_above_table: float = 0.03  # TCP height when the gripper opens, ~1 cm drop
    # Gripper actions take time to finish while the arm holds still (control steps).
    close_steps: int = 15
    open_steps: int = 10
    # After a segment, hold the final target until the TCP is this close (m),
    # for at most `max_settle_steps`, so tracking lag doesn't cut corners.
    # Hold steps keep the segment's phase tag.
    settle_tolerance: float = 0.004
    max_settle_steps: int = 25


@dataclass
class ExpertRollout:
    actions: np.ndarray  # (T, 7) pd_ee_pose action + gripper
    phases: list[Phase]  # (T,) phase of each step
    obs: np.ndarray  # (T+1, 61) env state observation, world frame; row t is before action t
    tcp_pos: np.ndarray  # (T+1, 3) measured TCP position, base frame
    tcp_yaw: np.ndarray  # (T+1,) measured gripper yaw (rad)
    success: bool  # task success at the end of the rollout
    completed: bool  # every waypoint ran (the step limit didn't cut the rollout short)
    first_success_step: int | None  # first step where info["success"] was true
    planned_steps: int  # steps the plan needed before any settle steps
    settle_timeouts: int  # segments whose settle hold ran out before reaching tolerance
    final_info: dict = field(default_factory=dict)  # env info at the last step, plain Python
    noise_events: list[dict] = field(default_factory=list)  # filled by noise.NoisyExpert
    # Camera frames, one (T+1, H, W, 3) uint8 array per camera, aligned with `obs`.
    # Empty unless the env was made with obs_mode="rgb+state".
    images: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return len(self.actions)

    @property
    def coherent(self) -> bool:
        """Only the intended cube moved, and it ended released in a zone (env's evaluate())."""
        return bool(self.final_info.get("coherent", False))

    @property
    def usable(self) -> bool:
        """A demo worth keeping: the task succeeded, nothing else was disturbed, and
        the full motion was recorded."""
        return self.success and self.coherent and self.completed


class PlanTooLongError(ValueError):
    """The planned motion can't fit in the episode's step limit."""


def tcp_rotation(yaw: float) -> torch.Tensor:
    """Rotation of a gripper pointing straight down, turned by `yaw` about the base z axis.

    In XYZ Euler angles this is (-pi, 0, -yaw) for |yaw| < pi/2, which covers
    every grasp the expert makes (see `wrap_quarter_turn`).
    """
    pointing_down = euler_angles_to_matrix(torch.tensor([np.pi, 0.0, 0.0]), "XYZ")
    turn = euler_angles_to_matrix(torch.tensor([0.0, 0.0, float(yaw)]), "XYZ")
    return turn @ pointing_down


def tcp_yaw(rotation: torch.Tensor) -> float:
    """Inverse of `tcp_rotation` for a downward-pointing gripper: its yaw about base z."""
    return float(torch.atan2(rotation[1, 0], rotation[0, 0]))


def ee_pose_action(position: np.ndarray, yaw: float, gripper: float) -> np.ndarray:
    """The 7-number `pd_ee_pose` action for a downward gripper at `position` (base frame, m)
    with the given yaw (rad) and gripper command (1 open, -1 closed)."""
    euler = matrix_to_euler_angles(tcp_rotation(yaw), "XYZ").numpy()
    return np.concatenate([np.asarray(position, dtype=np.float64), euler, [gripper]]).astype(np.float32)


def wrap_quarter_turn(angle: float) -> float:
    """Canonical grasp yaw in [-pi/4, pi/4). A cube looks the same every quarter
    turn, so any yaw in that range lines the fingers up with its faces."""
    return (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4


def plan_segment(
    start: np.ndarray, goal: np.ndarray, start_yaw: float, goal_yaw: float, limits: MotionLimits, dt: float
) -> list[tuple[np.ndarray, float]]:
    """Time-optimal, jerk-limited straight-line motion from rest to rest.

    Plans two synchronized degrees of freedom with ruckig: distance along the
    line (so `max_speed` is the actual TCP speed, not a per-axis limit) and yaw.
    Returns one (position, yaw) target per control step, ending at the goal.
    """
    length = float(np.linalg.norm(goal - start))
    if length < 1e-6 and abs(goal_yaw - start_yaw) < 1e-6:
        return []
    direction = (goal - start) / length if length >= 1e-6 else np.zeros(3)

    otg = Ruckig(2, dt)
    inp, out = InputParameter(2), OutputParameter(2)
    inp.current_position = [0.0, start_yaw]
    inp.current_velocity = [0.0, 0.0]
    inp.current_acceleration = [0.0, 0.0]
    inp.target_position = [length, goal_yaw]
    inp.target_velocity = [0.0, 0.0]
    inp.target_acceleration = [0.0, 0.0]
    inp.max_velocity = [limits.max_speed, limits.max_yaw_rate]
    inp.max_acceleration = [limits.max_accel, limits.max_yaw_accel]
    inp.max_jerk = [limits.max_jerk, limits.max_yaw_jerk]

    targets = []
    result = Result.Working
    while result == Result.Working:
        result = otg.update(inp, out)
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(f"ruckig failed with {result} planning {start} -> {goal}")
        distance, yaw = out.new_position
        targets.append((start + direction * distance, yaw))
        out.pass_to_input(inp)
    return targets


@dataclass
class _Segment:
    phase: Phase
    targets: list[tuple[np.ndarray, float]]  # per-step (position, yaw) along the segment
    goal: np.ndarray
    goal_yaw: float


class ScriptedExpert:
    """Runs one pick-and-place episode from the env's current state.

    Usage:
        env = gym.make(ilr_env.ENV_ID, obs_mode="state", control_mode="pd_ee_pose",
                       max_episode_steps=600)
        env.reset(seed=0, options={"intent": "red->green"})
        rollout = ScriptedExpert(env).run()

    The env must use `control_mode="pd_ee_pose"` and a single env (num_envs=1).
    The whole motion is planned before the first step; if it can't fit in the
    env's step limit, `run` raises `PlanTooLongError` instead of recording a
    cut-off demo.
    """

    def __init__(self, env, config: ExpertConfig = ExpertConfig()):
        self.env = env
        self.base = env.unwrapped
        self.config = config
        if self.base.control_mode != "pd_ee_pose":
            raise ValueError(f"the expert needs control_mode='pd_ee_pose', got {self.base.control_mode!r}")
        if self.base.num_envs != 1:
            raise ValueError("the expert drives a single env (num_envs=1)")
        self.dt = 1.0 / self.base.control_freq

    # -- geometry ---------------------------------------------------------

    def _to_base(self, world_xyz: np.ndarray) -> np.ndarray:
        """World (table) frame to robot-base frame. The base is translated, not rotated."""
        base_p = self.base.agent.robot.pose.p[0].cpu().numpy()
        return world_xyz - base_p

    def _tcp_at_base(self) -> tuple[np.ndarray, float]:
        pose = self.base.agent.controller.controllers["arm"].ee_pose_at_base
        position = pose.p[0].cpu().numpy()
        rotation = pose.to_transformation_matrix()[0, :3, :3].cpu()
        return position, tcp_yaw(rotation)

    def _waypoints(self, intent: Intent) -> tuple[list[tuple[Phase, np.ndarray]], float]:
        """TCP targets (base frame) for each moving phase, and the grasp yaw."""
        cfg, layout = self.config, self.base.layouts[0]
        half = self.base.cube_half_size
        cube = self._to_base(np.r_[layout.cube_xy[intent.cube], 0.0])
        zone = self._to_base(np.r_[layout.zone_xy[intent.zone], 0.0])
        hover = np.array([0.0, 0.0, cfg.hover_height])  # heights are above the table
        grasp_z = half - cfg.grasp_depth_below_center
        waypoints = [
            (Phase.APPROACH, cube + hover),
            (Phase.DESCEND, cube + [0.0, 0.0, grasp_z]),
            (Phase.LIFT, cube + hover),
            (Phase.CARRY, zone + hover),
            (Phase.LOWER, zone + [0.0, 0.0, cfg.release_above_table]),
            (Phase.RETREAT, zone + hover),
        ]
        return waypoints, wrap_quarter_turn(float(layout.cube_yaw[intent.cube]))

    def plan(self) -> list[_Segment]:
        """Plans every segment from the current TCP pose, without stepping the env."""
        waypoints, grasp_yaw = self._waypoints(self.base.intents[0])
        position, yaw = self._tcp_at_base()
        segments = []
        for phase, goal in waypoints:
            goal_yaw = grasp_yaw if phase is Phase.APPROACH else yaw
            targets = plan_segment(position, goal, yaw, goal_yaw, self.config.limits, self.dt)
            segments.append(_Segment(phase, targets, goal, goal_yaw))
            position, yaw = goal, goal_yaw
        return segments

    def _step_limit(self) -> int | None:
        """The episode step limit. ManiSkill's TimeLimitWrapper stores it as
        `_max_episode_steps` (env.spec.max_episode_steps stays None), so walk the wrappers."""
        env = self.env
        while env is not None:
            limit = getattr(env, "_max_episode_steps", None)
            if limit is None:
                limit = getattr(getattr(env, "spec", None), "max_episode_steps", None)
            if limit is not None:
                return int(limit)
            env = getattr(env, "env", None)
        return None

    # -- execution --------------------------------------------------------

    def run(self) -> ExpertRollout:
        segments = self.plan()
        planned = sum(len(s.targets) for s in segments) + self.config.close_steps + self.config.open_steps
        limit = self._step_limit()
        if limit is not None and planned > limit:
            raise PlanTooLongError(
                f"the plan needs {planned} steps but the episode limit is {limit}; "
                "raise max_episode_steps or use faster MotionLimits"
            )

        rec = _Recorder(self.env, measure_tcp=self._tcp_at_base)
        gripper = GRIPPER_OPEN
        settle_timeouts = 0
        for segment in segments:
            for target, target_yaw in segment.targets:
                rec.step(target, target_yaw, gripper, segment.phase)
            if not self._settle(rec, segment.goal, segment.goal_yaw, gripper, segment.phase):
                settle_timeouts += 1

            if segment.phase is Phase.DESCEND:
                gripper = GRIPPER_CLOSED
                for _ in range(self.config.close_steps):
                    rec.step(segment.goal, segment.goal_yaw, gripper, Phase.GRASP)
            elif segment.phase is Phase.LOWER:
                gripper = GRIPPER_OPEN
                for _ in range(self.config.open_steps):
                    rec.step(segment.goal, segment.goal_yaw, gripper, Phase.RELEASE)
            if rec.truncated:
                break
        return rec.finish(planned_steps=planned, settle_timeouts=settle_timeouts)

    def _settle(self, rec: "_Recorder", position: np.ndarray, yaw: float, gripper: float, phase: Phase) -> bool:
        """Holds the target until the TCP is within tolerance. Returns False on timeout."""
        for _ in range(self.config.max_settle_steps):
            if np.linalg.norm(self._tcp_at_base()[0] - position) <= self.config.settle_tolerance:
                return True
            rec.step(position, yaw, gripper, phase)
        return np.linalg.norm(self._tcp_at_base()[0] - position) <= self.config.settle_tolerance


class _Recorder:
    """Steps the env with pd_ee_pose actions and keeps the per-step record."""

    def __init__(self, env, measure_tcp: Callable[[], tuple[np.ndarray, float]]):
        self.env = env
        self.measure_tcp = measure_tcp
        self.actions: list[np.ndarray] = []
        self.phases: list[Phase] = []
        position, yaw = measure_tcp()
        self.tcp_pos: list[np.ndarray] = [position]
        self.tcp_yaw: list[float] = [yaw]
        self.obs: list[np.ndarray] = []
        self.images: dict[str, list[np.ndarray]] = {}
        self._keep_obs(env.unwrapped.get_obs())
        self.first_success_step: int | None = None
        self.truncated = False
        self.info: dict = {}

    def _keep_obs(self, obs) -> None:
        """Stores env 0's state vector and, in obs_mode="rgb+state", every camera's frame.

        obs_mode="state" gives a flat tensor; "rgb+state" gives a dict with the
        same vector under "state" and images under "sensor_data".
        """
        state = obs["state"] if isinstance(obs, dict) else obs
        if not torch.is_tensor(state):
            raise ValueError("the expert records obs_mode 'state' or 'rgb+state' only")
        self.obs.append(state[0].cpu().numpy().astype(np.float32))
        if isinstance(obs, dict):
            for camera, data in obs.get("sensor_data", {}).items():
                self.images.setdefault(camera, []).append(data["rgb"][0].cpu().numpy())

    def step(self, position: np.ndarray, yaw: float, gripper: float, phase: Phase) -> None:
        if self.truncated:
            return
        action = ee_pose_action(position, yaw, gripper)
        obs, _, _, truncated, info = self.env.step(torch.from_numpy(action)[None])
        self.actions.append(action)
        self.phases.append(phase)
        self._keep_obs(obs)
        position, yaw = self.measure_tcp()
        self.tcp_pos.append(position)
        self.tcp_yaw.append(yaw)
        self.info = info
        if self.first_success_step is None and bool(info["success"][0]):
            self.first_success_step = len(self.actions) - 1
        self.truncated = bool(truncated[0]) if torch.is_tensor(truncated) else bool(truncated)

    def finish(self, planned_steps: int, settle_timeouts: int) -> ExpertRollout:
        # Drop the batch dimension (num_envs=1) and convert tensors to plain Python.
        info = {k: v[0].tolist() if torch.is_tensor(v) else v for k, v in self.info.items()}
        return ExpertRollout(
            actions=np.stack(self.actions) if self.actions else np.zeros((0, 7), np.float32),
            phases=self.phases,
            obs=np.stack(self.obs),
            tcp_pos=np.stack(self.tcp_pos),
            tcp_yaw=np.asarray(self.tcp_yaw),
            success=bool(info.get("success", False)),
            completed=not self.truncated,
            first_success_step=self.first_success_step,
            planned_steps=planned_steps,
            settle_timeouts=settle_timeouts,
            final_info=info,
            images={camera: np.stack(frames) for camera, frames in self.images.items()},
        )
