from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ilr_env.dataset import DemoMeta, load_demo, load_manifest
from ilr_env.frames import BaseFrameObs, obs_to_base
from ilr_env.intents import NUM_CUBES, NUM_ZONES

POSITION_SCALE = 10.0
GRIPPER_WIDTH_SCALE = 10.0
LOOKAHEAD = 10
HISTORY_STRIDE = 5
DEMO_TOKENS = 64
ON_ZONE_SCALE = 0.04
RESTING_HEIGHT = 0.03
CONTROL_FREQ = 50.0

ROBOT_DIM = 5
CUBE_DIM = 4
ZONE_DIM = 2
ACTION_DIM = 5
TOKEN_DIM = 3 + ACTION_DIM + 1 + NUM_CUBES + NUM_ZONES
MOVED_START = 3 + ACTION_DIM + 1
EVIDENCE = {"source": slice(MOVED_START, MOVED_START + NUM_CUBES),
            "destination": slice(MOVED_START + NUM_CUBES, MOVED_START + NUM_CUBES + NUM_ZONES)}

KINDS = ("clean", "conflicting", "noisy")


def robot_features(base: BaseFrameObs) -> np.ndarray:
    return np.concatenate([base.tcp_pos * POSITION_SCALE, base.tcp_yaw[:, None],
                           base.gripper_width[:, None] * GRIPPER_WIDTH_SCALE], axis=1).astype(np.float32)


def cube_features(base: BaseFrameObs) -> np.ndarray:
    relative = (base.cube_pos - base.tcp_pos[:, None]) * POSITION_SCALE
    return np.concatenate([relative, base.cube_yaw[..., None]], axis=2).astype(np.float32)


def zone_features(base: BaseFrameObs) -> np.ndarray:
    return ((base.zone_pos - base.tcp_pos[:, None, :2]) * POSITION_SCALE).astype(np.float32)


def action_targets(base: BaseFrameObs, action: np.ndarray) -> np.ndarray:
    steps = len(action)
    ahead = action[np.minimum(np.arange(steps) + LOOKAHEAD, steps - 1), :3]
    return np.concatenate([(ahead - base.tcp_pos[:steps]) * POSITION_SCALE,
                           -action[:, [5]], action[:, [6]]], axis=1).astype(np.float32)


def demo_tokens(base: BaseFrameObs, targets: np.ndarray) -> np.ndarray:
    rows = np.linspace(0, len(targets) - 1, DEMO_TOKENS).round().astype(int)
    moved = np.linalg.norm(base.cube_pos[rows] - base.cube_pos[0], axis=-1) * POSITION_SCALE
    gap = np.linalg.norm(base.cube_pos[rows, :, None, :2] - base.zone_pos[rows, None], axis=-1)
    resting = base.cube_pos[rows, :, None, 2] < RESTING_HEIGHT
    occupied = (np.exp(-(gap / ON_ZONE_SCALE) ** 2) * resting).max(axis=1)
    return np.concatenate([
        base.tcp_pos[rows, 2:] * POSITION_SCALE,
        base.tcp_yaw[rows, None],
        base.gripper_width[rows, None] * GRIPPER_WIDTH_SCALE,
        targets[rows],
        rows[:, None] / CONTROL_FREQ / 10.0,
        moved,
        occupied,
    ], axis=1).astype(np.float32)


@dataclass
class Demo:
    meta: DemoMeta
    layout: str
    tokens: np.ndarray
    robot: np.ndarray
    cubes: np.ndarray
    zones: np.ndarray
    targets: np.ndarray
    commands: np.ndarray
    tcp: np.ndarray


def load_demos(paths: list[Path], split: str) -> list[Demo]:
    demos = []
    for path in paths:
        for meta in load_manifest(path):
            if meta.split != split or meta.redirect:
                continue
            if meta.held_out and split != "test":
                raise ValueError(f"held-out intent {meta.intent} in the {split} split: {meta.demo_id}")
            arrays = load_demo(path, meta.demo_id)
            base = obs_to_base(arrays["obs"])
            targets = action_targets(base, arrays["action"])
            demos.append(Demo(
                meta=meta,
                layout=f"{Path(path).name}/{meta.layout_id}",
                tokens=demo_tokens(base, targets),
                robot=robot_features(base)[:-1],
                cubes=cube_features(base)[:-1],
                zones=zone_features(base)[:-1],
                targets=targets,
                commands=np.concatenate([arrays["action"][:, :3], -arrays["action"][:, [5]],
                                         arrays["action"][:, [6]]], axis=1).astype(np.float32),
                tcp=base.tcp_pos[:-1].astype(np.float32),
            ))
    return demos


def style_stats(demos: list[Demo]) -> dict[str, tuple[float, float]]:
    stats = {}
    for name in ("speed", "jerk"):
        values = np.log([getattr(d.meta, f"{name}_label") for d in demos if not d.meta.noisy])
        stats[name] = (float(values.mean()), float(values.std()))
    return stats


def chunk_targets(demo: Demo, steps: np.ndarray, chunk: int) -> np.ndarray:
    rows = np.minimum(steps[:, None] + np.arange(chunk), len(demo.commands) - 1)
    commands = demo.commands[rows].copy()
    commands[..., :3] = (commands[..., :3] - demo.tcp[steps, None]) * POSITION_SCALE
    return commands.astype(np.float32)


def history_rows(steps: np.ndarray, history: int) -> np.ndarray:
    back = HISTORY_STRIDE * np.arange(history - 1, -1, -1)
    return np.maximum(steps[:, None] - back, 0)


class EpisodeSampler:
    def __init__(self, demos: list[Demo], context_size: int, timesteps: int, history: int, chunk: int,
                 stats: dict[str, tuple[float, float]], seed: int = 0):
        self.k, self.timesteps, self.history, self.chunk, self.stats = context_size, timesteps, history, chunk, stats
        self.rng = np.random.default_rng(seed)
        self.layouts: dict[str, dict[str, dict[str, list[Demo]]]] = {}
        self.intents: dict[str, dict[str, list[Demo]]] = {}
        for demo in demos:
            kind = "noisy" if demo.meta.noisy else "clean"
            self.layouts.setdefault(demo.layout, {}).setdefault(demo.meta.intent, {"clean": [], "noisy": []})[kind].append(demo)
            self.intents.setdefault(demo.meta.intent, {"clean": [], "noisy": []})[kind].append(demo)
        self.targets = [demo for group in self.intents.values() if len(group["clean"]) > context_size
                        for demo in group["clean"]]
        if len(self.intents) < 2 or not self.targets:
            raise ValueError(f"need 2+ intents, one with {context_size + 1}+ clean demos")

    def draw_kinds(self, noisy_available: int) -> list[str]:
        while True:
            bad = [str(kind) for kind in self.rng.choice(KINDS[1:], self.rng.integers(0, self.k // 2 + 1))]
            same_intent = self.k - len(bad) + bad.count("noisy")
            if bad.count("conflicting") < same_intent and bad.count("noisy") <= noisy_available:
                kinds = ["clean"] * (self.k - len(bad)) + bad
                self.rng.shuffle(kinds)
                return kinds

    def pick(self, pool: list[Demo], count: int) -> list[Demo]:
        return [pool[i] for i in self.rng.choice(len(pool), count, replace=False)]

    def context_demos(self, intent: str, kinds: list[str], exclude: Demo | None = None) -> list[Demo]:
        group = self.intents[intent]
        others = [d for name, g in self.intents.items() if name != intent for d in g["clean"]]
        picks = {
            "clean": self.pick([d for d in group["clean"] if d is not exclude], kinds.count("clean")),
            "noisy": self.pick(group["noisy"], kinds.count("noisy")),
            "conflicting": self.pick(others, kinds.count("conflicting")),
        }
        return [picks[kind].pop() for kind in kinds]

    def context_arrays(self, demos: list[Demo], kinds: list[str], target: DemoMeta) -> dict[str, np.ndarray]:
        def style(name: str) -> np.ndarray:
            mean, spread = self.stats[name]
            values = np.log([getattr(d.meta, f"{name}_label") for d in demos], dtype=np.float32)
            return ((values - mean) / spread).astype(np.float32)

        quality = [1.0 - d.meta.noise["skill"] if kind == "noisy" else 1.0 for d, kind in zip(demos, kinds)]
        return {
            "context_tokens": np.stack([d.tokens for d in demos]),
            "source": np.array([d.meta.source for d in demos]),
            "destination": np.array([d.meta.destination for d in demos]),
            "speed": style("speed"),
            "jerk": style("jerk"),
            "style_mask": np.array([not d.meta.noisy for d in demos], dtype=np.float32),
            "quality": np.array(quality, dtype=np.float32),
            "kinds": np.array([KINDS.index(kind) for kind in kinds]),
            "target_source": np.array(target.source),
            "target_destination": np.array(target.destination),
        }

    def episode(self) -> dict[str, np.ndarray]:
        target = self.targets[self.rng.integers(len(self.targets))]
        intent = target.meta.intent
        kinds = self.draw_kinds(len(self.intents[intent]["noisy"]))
        demos = self.context_demos(intent, kinds, exclude=target)
        steps = self.rng.integers(0, target.meta.num_steps, self.timesteps)
        return {
            **self.context_arrays(demos, kinds, target.meta),
            "robot": target.robot[history_rows(steps, self.history)],
            "cubes": target.cubes[steps],
            "zones": target.zones[steps],
            "action": chunk_targets(target, steps, self.chunk),
        }

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        episodes = [self.episode() for _ in range(batch_size)]
        return {key: torch.from_numpy(np.stack([e[key] for e in episodes])) for key in episodes[0]}
