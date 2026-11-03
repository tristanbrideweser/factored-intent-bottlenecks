"""The causal test: overwrite one intent block mid-rollout and see where the cube lands.

A policy reads a named intent latent at every step. Halfway through the carry
this harness overwrites the destination block, once, and the test asks whether
the robot follows the edit. The simulator's own intent is left alone: the result
comes from where the cube actually ended up (`placed_zone` in the env's info).

Everything runs on the state observation. The policy gets the measured poses of
the gripper, all four cubes and all four zones (`frames.obs_to_base`) and answers
with an end-effector target and a gripper command, which `ee_pose_action` hands
to the `pd_ee_pose` controller. No camera is involved.

`LatentFollower` and `FrozenLatent` are the test's controls: the first must be
redirected and the second must not, so a pass or fail means something.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from .expert import GRIPPER_CLOSED, GRIPPER_OPEN, ExpertConfig, ee_pose_action, wrap_quarter_turn
from .frames import obs_to_base
from .intents import NUM_ZONES, Intent, intents
from .layout import Layout

Latent = dict[str, int]  # named intent blocks: {"source": cube index, "destination": zone index}

LIFTED_HEIGHT = 0.06  # m, cube center above the table; a resting cube sits at 0.02
SETTLED_STEPS = 10  # consecutive steps the cube must rest in a zone to end the rollout


class Policy(Protocol):
    def reset(self) -> None: ...

    def act(self, obs: np.ndarray, latent: Latent) -> tuple[np.ndarray, float, float]:
        """Maps one (61,) state observation and the latent to (position, yaw, gripper):
        the same three inputs `ee_pose_action` takes (base frame, 1 open, -1 closed)."""
        ...


@dataclass(frozen=True)
class Intervention:
    """Overwrites the destination block once the carried cube has covered `fraction`
    of the horizontal distance from where it started to the original zone."""

    destination: int
    fraction: float = 0.5


@dataclass
class Rollout:
    intent: str
    new_destination: int | None  # None: no intervention was requested
    switch_step: int | None  # None: the cube never got far enough to intervene
    final_zone: int  # zone the intended cube rests in, -1 if none
    coherent: bool  # exactly one cube moved and it rests, released, in a zone
    num_steps: int
    original_zone: int

    @property
    def outcome(self) -> str:
        if self.new_destination is not None and self.switch_step is None:
            return "never_carried"
        if not self.coherent or self.final_zone < 0:
            return "failed"
        if self.final_zone == self.new_destination:
            return "redirected"
        return "original_zone" if self.final_zone == self.original_zone else "other_zone"


def carried_fraction(obs: np.ndarray, cube: int, start_xy: np.ndarray, zone_xy: np.ndarray) -> float:
    """How far along the carry the cube is, from state alone. 0 until it has been lifted."""
    position = obs_to_base(obs).cube_pos[0, cube]
    if position[2] < LIFTED_HEIGHT:
        return 0.0
    return float(np.linalg.norm(position[:2] - start_xy) / np.linalg.norm(zone_xy - start_xy))


def run_rollout(env, policy: Policy, layout: Layout, intent: Intent, seed: int,
                intervention: Intervention | None = None, max_steps: int = 1200) -> Rollout:
    obs, _ = env.reset(seed=seed, options={"layout": layout.to_dict(), "intent": intent.name})
    obs = obs[0].cpu().numpy()
    base = obs_to_base(obs)
    start_xy, zone_xy = base.cube_pos[0, intent.cube, :2], base.zone_pos[0, intent.zone]
    latent = {"source": intent.cube, "destination": intent.zone}
    policy.reset()

    switch_step, settled, step = None, 0, 0
    info: dict = {}
    while step < max_steps and settled < SETTLED_STEPS:
        if intervention and switch_step is None:
            if carried_fraction(obs, intent.cube, start_xy, zone_xy) >= intervention.fraction:
                latent["destination"] = intervention.destination
                switch_step = step
        position, yaw, gripper = policy.act(obs, latent)
        action = ee_pose_action(position, yaw, gripper)
        next_obs, _, _, _, info = env.step(torch.from_numpy(action)[None])
        obs = next_obs[0].cpu().numpy()
        step += 1
        settled = settled + 1 if bool(info["coherent"][0]) else 0

    return Rollout(
        intent=intent.name,
        new_destination=intervention.destination if intervention else None,
        switch_step=switch_step,
        final_zone=int(info["placed_zone"][0, intent.cube]),
        coherent=bool(info["coherent"][0]),
        num_steps=step,
        original_zone=intent.zone,
    )


def trials(kind: str, layout_index: int = 0) -> list[tuple[Intent, int]]:
    """(starting intent, new destination) for every training intent.

    "held_out": the edit produces a pair never seen in training, the causal test
    proper. "seen": it produces another training pair, for comparison.
    """
    pairs = []
    for intent in intents("train"):
        zones = [z for z in range(NUM_ZONES) if z != intent.zone]
        if kind == "held_out":
            pairs.append((intent, next(z for z in zones if Intent(intent.cube, z).held_out)))
        elif kind == "seen":
            options = [z for z in zones if not Intent(intent.cube, z).held_out]
            pairs.append((intent, options[layout_index % len(options)]))
        else:
            raise ValueError(f"unknown trial kind {kind!r}")
    return pairs


def summarize(rollouts: list[Rollout]) -> dict[str, float]:
    """Fraction of rollouts with each outcome."""
    counts = Counter(r.outcome for r in rollouts)
    return {k: v / len(rollouts) for k, v in counts.items()}


class LatentFollower:
    """Positive control: a pick-and-place controller that re-reads the poses and the
    latent at every step, so an overwrite has to redirect it. Its target moves at a
    fixed speed toward the current stage's goal, so a new destination bends the path
    instead of jumping it. It proves the test can pass, not that a learned policy will.
    """

    def __init__(self, control_freq: float = 50.0, speed: float = 0.2, tolerance: float = 0.005,
                 cube_half_size: float = 0.02, config: ExpertConfig = ExpertConfig()):
        self.step_size = speed / control_freq
        self.yaw_step = config.limits.max_yaw_rate / control_freq
        self.tolerance = tolerance
        self.cube_half_size = cube_half_size
        self.config = config

    def reset(self) -> None:
        self.stage = "above_cube"
        self.target: np.ndarray | None = None
        self.yaw: float | None = None
        self.wait = 0

    def _goal(self, base, latent: Latent) -> np.ndarray:
        cfg = self.config
        cube = base.cube_pos[0, latent["source"]]
        zone = np.r_[base.zone_pos[0, latent["destination"]], 0.0]
        return {
            "above_cube": np.r_[cube[:2], cfg.hover_height],
            "down": np.r_[cube[:2], self.cube_half_size],
            "up": np.r_[self.target[:2], cfg.hover_height],
            "carry": zone + [0.0, 0.0, cfg.hover_height],
            "lower": zone + [0.0, 0.0, cfg.release_above_table],
            "retreat": zone + [0.0, 0.0, cfg.hover_height],
        }[self.stage]

    def act(self, obs: np.ndarray, latent: Latent) -> tuple[np.ndarray, float, float]:
        cfg, base = self.config, obs_to_base(obs)
        if self.target is None:
            self.target, self.yaw = base.tcp_pos[0].astype(np.float64), float(base.tcp_yaw[0])
        gripper = GRIPPER_OPEN if self.stage in ("above_cube", "down", "open", "retreat") else GRIPPER_CLOSED

        if self.stage in ("close", "open"):
            self.wait -= 1
            if self.wait <= 0:
                self.stage = "up" if self.stage == "close" else "retreat"
            return self.target, self.yaw, gripper

        if self.stage in ("above_cube", "down"):
            grasp_yaw = wrap_quarter_turn(float(base.cube_yaw[0, latent["source"]]))
            self.yaw += float(np.clip(grasp_yaw - self.yaw, -self.yaw_step, self.yaw_step))
        goal = self._goal(base, latent)
        offset = goal - self.target
        distance = float(np.linalg.norm(offset))
        self.target = goal.copy() if distance <= self.step_size else self.target + offset / distance * self.step_size
        if distance <= self.step_size and np.linalg.norm(base.tcp_pos[0] - goal) <= self.tolerance:
            if self.stage == "down":
                self.stage, self.wait = "close", cfg.close_steps
            elif self.stage == "lower":
                self.stage, self.wait = "open", cfg.open_steps
            elif self.stage != "retreat":
                self.stage = {"above_cube": "down", "up": "carry", "carry": "lower"}[self.stage]
        return self.target, self.yaw, gripper


class FrozenLatent:
    """Negative control: the wrapped policy keeps the latent it first read and never
    sees an overwrite, like a model that carries the intent somewhere other than the
    named block. The test must report it as not redirected."""

    def __init__(self, policy: Policy):
        self.policy = policy

    def reset(self) -> None:
        self.policy.reset()
        self.latent: Latent | None = None

    def act(self, obs: np.ndarray, latent: Latent) -> tuple[np.ndarray, float, float]:
        if self.latent is None:
            self.latent = dict(latent)
        return self.policy.act(obs, self.latent)
