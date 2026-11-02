"""Noisy demonstrations: a "sloppy operator" version of the scripted expert.

Real teleoperated demos from less skilled or distracted operators finish the
task, but not cleanly. This module imitates the behaviours seen in such data
instead of adding artificial noise:

  drift       the hand wanders a little while moving (smooth, not a regular sine)
  overshoot   arrives a few cm off the cube or zone, then corrects
  pause       stops to think above the cube or above the zone
  missed      first grasp is misaligned and closes on nothing; reopen and retry
  fiddle      small hesitant adjustments above the zone before lowering
  detour      carries along an indirect path

One `skill` level per demo (0 = clean, 1 = very sloppy) sets how likely each
behaviour is and how strong it is. `sample_noise_plan` decides everything up
front from the demo's random generator, so a noisy demo is reproducible from
its seed, and `NoisyExpert` logs every injected event with its exact steps.
A noisy demo still has the correct intent and must still succeed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .expert import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    ExpertConfig,
    ExpertRollout,
    Phase,
    ScriptedExpert,
    _Recorder,
    plan_segment,
    wrap_quarter_turn,
)
from .frames import quat_yaw


@dataclass(frozen=True)
class NoiseConfig:
    """Strengths of the sloppy-operator behaviours.

    Skill sets how likely each behaviour is. Drift, overshoot and detour sizes
    also scale with skill (the values below are at skill = 1); pause, missed
    grasp and fiddle sizes are drawn from their ranges regardless of skill.
    """

    skill_range: tuple[float, float] = (0.3, 1.0)  # skill drawn uniformly per noisy demo
    drift_amplitude: float = 0.012  # m, peak wander of the hand mid-segment
    # Hand wander is slow; faster components would read as tremor and inflate measured jerk.
    drift_frequencies: tuple[float, float] = (0.3, 1.0)  # Hz, range of the wander components
    overshoot_distance: float = 0.04  # m, how far off the target the hand first arrives
    pause_seconds: tuple[float, float] = (0.4, 1.5)  # duration range of one pause
    # Offset along the finger pads for a grasp that closes on nothing. The cube's
    # half size (2 cm) plus the pad's half width (~1 cm) is 3 cm; at 3.0-3.2 cm the
    # pads still clipped the cube in tests, so keep at least 6 mm of clearance.
    missed_grasp_offset: tuple[float, float] = (0.036, 0.045)  # m
    fiddle_moves: tuple[int, int] = (2, 4)  # number of small adjustment moves
    fiddle_distance: float = 0.015  # m, size of each adjustment
    detour_offset: float = 0.10  # m, sideways offset of the carry's via point


@dataclass
class NoisePlan:
    """Which behaviours happen in one demo and their parameters (decided before running)."""

    skill: float
    drift_amplitude: float = 0.0
    drift_seed: int = 0
    overshoot: dict[str, list[float]] = field(default_factory=dict)  # phase -> offset (m, base frame)
    pauses: dict[str, int] = field(default_factory=dict)  # phase it follows -> steps
    missed_grasp_offset: float = 0.0  # m along the gripper x axis; 0 = grasp normally
    fiddle: list[list[float]] = field(default_factory=list)  # xy offsets above the zone
    detour: float = 0.0  # m, signed sideways offset of the carry's via point

    def to_dict(self) -> dict:
        return asdict(self)


def sample_noise_plan(rng: np.random.RandomState, control_freq: float, config: NoiseConfig = NoiseConfig()) -> NoisePlan:
    """Draws one demo's noise. Each behaviour happens with probability `skill`
    (drift, the most common in real data, with probability max(skill, 0.5))."""
    skill = float(rng.uniform(*config.skill_range))
    plan = NoisePlan(skill=skill, drift_seed=int(rng.randint(2**31 - 1)))
    if rng.rand() < max(skill, 0.5):
        plan.drift_amplitude = skill * config.drift_amplitude
    for phase in (Phase.APPROACH, Phase.CARRY):
        if rng.rand() < skill:
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction)
            plan.overshoot[phase.value] = [*(skill * config.overshoot_distance * direction), 0.0]
        if rng.rand() < skill:
            plan.pauses[phase.value] = int(rng.uniform(*config.pause_seconds) * control_freq)
    if rng.rand() < skill:
        plan.missed_grasp_offset = float(rng.uniform(*config.missed_grasp_offset) * rng.choice([-1, 1]))
    if rng.rand() < skill:
        n = rng.randint(config.fiddle_moves[0], config.fiddle_moves[1] + 1)
        plan.fiddle = [list(rng.uniform(-1, 1, size=2) * config.fiddle_distance) for _ in range(n)]
    if rng.rand() < skill:
        plan.detour = float(rng.uniform(0.5, 1.0) * skill * config.detour_offset * rng.choice([-1, 1]))
    return plan


def smooth_drift(num_steps: int, amplitude: float, dt: float, rng: np.random.RandomState,
                 frequencies: tuple[float, float]) -> np.ndarray:
    """A smooth random wander (num_steps, 3) that is zero at both ends of a segment.

    Each axis is a sum of three sinusoids with random frequencies and phases,
    scaled by a sin^2 window: zero value and zero slope at both ends, so the
    segment starts and ends on target without a velocity jump. Vertical wander is
    a third of the horizontal.
    """
    if num_steps == 0 or amplitude == 0:
        return np.zeros((num_steps, 3))
    t = np.arange(num_steps) * dt
    wander = np.zeros((num_steps, 3))
    for axis in range(3):
        for _ in range(3):
            f = rng.uniform(*frequencies)
            wander[:, axis] += np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    wander /= np.abs(wander).max(axis=0, keepdims=True) + 1e-9
    window = (np.sin(np.pi * np.linspace(0, 1, num_steps)) ** 2)[:, None]
    return amplitude * wander * window * np.array([1.0, 1.0, 1 / 3])


class NoisyExpert(ScriptedExpert):
    """The scripted expert driven by a `NoisePlan`. Same interface: `run()` returns an
    `ExpertRollout`, with the injected events in `rollout.noise_events`."""

    def __init__(self, env, plan: NoisePlan, config: ExpertConfig = ExpertConfig(),
                 noise_config: NoiseConfig = NoiseConfig()):
        super().__init__(env, config)
        self.plan = plan
        self.noise_config = noise_config
        self._drift_rng = np.random.RandomState(plan.drift_seed)
        self.events: list[dict] = []
        self._settle_timeouts = 0

    # -- building blocks ----------------------------------------------------

    def _move(self, rec: _Recorder, phase: Phase, goal: np.ndarray, goal_yaw: float, gripper: float,
              drift: bool = True) -> None:
        position, yaw = self._target
        targets = plan_segment(position, goal, yaw, goal_yaw, self.config.limits, self.dt)
        wander = smooth_drift(len(targets), self.plan.drift_amplitude if drift else 0.0, self.dt,
                              self._drift_rng, self.noise_config.drift_frequencies)
        for (target, target_yaw), offset in zip(targets, wander):
            rec.step(target + offset, target_yaw, gripper, phase)
        self._target = (goal, goal_yaw)
        if not self._settle(rec, goal, goal_yaw, gripper, phase):
            self._settle_timeouts += 1

    def _hold(self, rec: _Recorder, phase: Phase, steps: int, gripper: float) -> None:
        position, yaw = self._target
        for _ in range(steps):
            rec.step(position, yaw, gripper, phase)

    def _event(self, kind: str, phase: Phase, start: int, rec: _Recorder, **params) -> None:
        self.events.append({"type": kind, "phase": phase.value, "start_step": start,
                            "end_step": len(rec.actions), **params})

    def _cube_at_base(self, cube: int) -> np.ndarray:
        """Where the cube actually is now (it may have been nudged)."""
        return self._to_base(self.base.cubes[cube].pose.p[0].cpu().numpy())

    def _cube_grasp_yaw(self, cube: int) -> float:
        """Grasp yaw for the cube as it is now (it may have been turned)."""
        return wrap_quarter_turn(float(quat_yaw(self.base.cubes[cube].pose.q[0].cpu().numpy())))

    def _holding(self, cube: int) -> bool:
        return bool(self.base.agent.is_grasping(self.base.cubes[cube])[0])

    # -- the noisy pick-and-place -------------------------------------------

    def run(self) -> ExpertRollout:
        cfg, plan = self.config, self.plan
        intent = self.base.intents[0]
        waypoints, grasp_yaw = self._waypoints(intent)
        goals = dict(waypoints)
        rec = _Recorder(self.env, measure_tcp=self._tcp_at_base)
        self._target = self._tcp_at_base()
        hover = np.array([0.0, 0.0, cfg.hover_height])

        # Approach, maybe overshooting, maybe pausing above the cube.
        self._overshoot(rec, Phase.APPROACH, goals[Phase.APPROACH], grasp_yaw, GRIPPER_OPEN)
        self._move(rec, Phase.APPROACH, goals[Phase.APPROACH], grasp_yaw, GRIPPER_OPEN)
        self._pause(rec, Phase.APPROACH, GRIPPER_OPEN)

        # Grasp: maybe a misaligned first try that closes on nothing, then a retry.
        if plan.missed_grasp_offset:
            start = len(rec.actions)
            x_axis = np.array([np.cos(grasp_yaw), np.sin(grasp_yaw), 0.0])  # along the finger pads
            missed = goals[Phase.DESCEND] + plan.missed_grasp_offset * x_axis
            self._move(rec, Phase.DESCEND, missed, grasp_yaw, GRIPPER_OPEN, drift=False)
            self._hold(rec, Phase.GRASP, cfg.close_steps, GRIPPER_CLOSED)
            self._move(rec, Phase.LIFT, missed + [0.0, 0.0, cfg.hover_height - missed[2]], grasp_yaw, GRIPPER_CLOSED)
            held = self._holding(intent.cube)
            if not held:
                self._hold(rec, Phase.RELEASE, cfg.open_steps, GRIPPER_OPEN)
                cube = self._cube_at_base(intent.cube)
                grasp_yaw = self._cube_grasp_yaw(intent.cube)
                self._move(rec, Phase.APPROACH, np.r_[cube[:2], cfg.hover_height], grasp_yaw, GRIPPER_OPEN)
            self._event("missed_grasp", Phase.DESCEND, start, rec, offset=plan.missed_grasp_offset, held_anyway=held)
            if held:
                return self._finish_from_lift(rec, intent, grasp_yaw)
        cube = self._cube_at_base(intent.cube)
        self._move(rec, Phase.DESCEND, np.r_[cube[:2], goals[Phase.DESCEND][2]], grasp_yaw, GRIPPER_OPEN, drift=False)
        self._hold(rec, Phase.GRASP, cfg.close_steps, GRIPPER_CLOSED)
        self._move(rec, Phase.LIFT, np.r_[cube[:2], cfg.hover_height], grasp_yaw, GRIPPER_CLOSED)
        return self._finish_from_lift(rec, intent, grasp_yaw)

    def _finish_from_lift(self, rec: _Recorder, intent, yaw: float) -> ExpertRollout:
        cfg, plan = self.config, self.plan
        waypoints, _ = self._waypoints(intent)
        goals = dict(waypoints)
        above_zone = goals[Phase.CARRY]

        if plan.detour:
            start = len(rec.actions)
            here = self._target[0]
            line = above_zone - here
            sideways = np.array([-line[1], line[0], 0.0]) / (np.linalg.norm(line[:2]) + 1e-9)
            via = (here + above_zone) / 2 + plan.detour * sideways
            self._move(rec, Phase.CARRY, via, yaw, GRIPPER_CLOSED)
            self._event("detour", Phase.CARRY, start, rec, offset=plan.detour)
        self._overshoot(rec, Phase.CARRY, above_zone, yaw, GRIPPER_CLOSED)
        self._move(rec, Phase.CARRY, above_zone, yaw, GRIPPER_CLOSED)
        self._pause(rec, Phase.CARRY, GRIPPER_CLOSED)

        if plan.fiddle:
            start = len(rec.actions)
            for dx, dy in plan.fiddle:
                self._move(rec, Phase.CARRY, above_zone + [dx, dy, -0.03], yaw, GRIPPER_CLOSED, drift=False)
            self._move(rec, Phase.CARRY, above_zone, yaw, GRIPPER_CLOSED, drift=False)
            self._event("fiddle", Phase.CARRY, start, rec, moves=len(plan.fiddle))

        self._move(rec, Phase.LOWER, goals[Phase.LOWER], yaw, GRIPPER_CLOSED, drift=False)
        self._hold(rec, Phase.RELEASE, cfg.open_steps, GRIPPER_OPEN)
        self._move(rec, Phase.RETREAT, goals[Phase.RETREAT], yaw, GRIPPER_OPEN)
        if plan.drift_amplitude:  # drift runs through every moving segment except the precise ones
            self.events.insert(0, {"type": "drift", "phase": "all", "start_step": 0,
                                   "end_step": len(rec.actions), "amplitude": plan.drift_amplitude})
        # A noisy rollout isn't planned up front (the retry depends on what happens), so planned_steps is 0.
        rollout = rec.finish(planned_steps=0, settle_timeouts=self._settle_timeouts)
        rollout.noise_events = self.events
        return rollout

    def _overshoot(self, rec: _Recorder, phase: Phase, goal: np.ndarray, yaw: float, gripper: float) -> None:
        offset = self.plan.overshoot.get(phase.value)
        if offset:
            start = len(rec.actions)
            self._move(rec, phase, goal + np.asarray(offset), yaw, gripper)
            self._event("overshoot", phase, start, rec, offset=offset)

    def _pause(self, rec: _Recorder, phase: Phase, gripper: float) -> None:
        steps = self.plan.pauses.get(phase.value, 0)
        if steps:
            start = len(rec.actions)
            self._hold(rec, phase, steps, gripper)
            self._event("pause", phase, start, rec, steps=steps)
