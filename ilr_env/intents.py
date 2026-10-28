"""Intent factors for the 4x4 pick-and-place task.

An intent is a (cube, zone) pair: pick up one of four cubes and place it on one
of four colored target zones. Identity is by index, so an intent stays meaningful
no matter where the layout puts each item.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Union

import numpy as np

# Colors are chosen to stay distinct from each other and from the wood table
# texture, in case the policy ever moves to camera observations.
CUBE_NAMES = ("red", "yellow", "magenta", "white")
ZONE_NAMES = ("blue", "green", "black", "cyan")

CUBE_RGBA = (
    (0.85, 0.10, 0.10, 1.0),
    (1.00, 0.85, 0.05, 1.0),
    (0.85, 0.10, 0.75, 1.0),
    (0.95, 0.95, 0.95, 1.0),
)
ZONE_RGBA = (
    (0.10, 0.30, 0.90, 1.0),
    (0.10, 0.65, 0.15, 1.0),
    (0.05, 0.05, 0.05, 1.0),
    (0.10, 0.85, 0.90, 1.0),
)

NUM_CUBES = len(CUBE_NAMES)
NUM_ZONES = len(ZONE_NAMES)

# A Latin-square holdout (the diagonal): every cube and every zone is held out
# exactly once, so each still appears in training with the other three partners.
# These combinations must never appear anywhere in training data, including as
# conflicting context demonstrations.
HELD_OUT = frozenset({(0, 0), (1, 1), (2, 2), (3, 3)})

Split = Literal["train", "test", "all"]


@dataclass(frozen=True)
class Intent:
    cube: int
    zone: int

    def __post_init__(self):
        if not (0 <= self.cube < NUM_CUBES and 0 <= self.zone < NUM_ZONES):
            raise ValueError(f"intent out of range: cube={self.cube}, zone={self.zone}")

    @property
    def name(self) -> str:
        return f"{CUBE_NAMES[self.cube]}->{ZONE_NAMES[self.zone]}"

    @property
    def held_out(self) -> bool:
        return (self.cube, self.zone) in HELD_OUT

    def __str__(self) -> str:
        return self.name

    @classmethod
    def parse(cls, value: Union["Intent", str, Iterable[int]]) -> "Intent":
        """Accepts an Intent, a "red->blue" string, or a (cube, zone) pair."""
        if isinstance(value, Intent):
            return value
        if isinstance(value, str):
            cube_name, sep, zone_name = value.replace(" ", "").partition("->")
            if not sep:
                raise ValueError(f"expected 'cube->zone', got {value!r}")
            return cls(CUBE_NAMES.index(cube_name), ZONE_NAMES.index(zone_name))
        cube, zone = value
        return cls(int(cube), int(zone))


def intents(split: Split = "all") -> list[Intent]:
    every = [Intent(c, z) for c in range(NUM_CUBES) for z in range(NUM_ZONES)]
    if split == "all":
        return every
    if split == "train":
        return [i for i in every if not i.held_out]
    if split == "test":
        return [i for i in every if i.held_out]
    raise ValueError(f"unknown split {split!r}")


def sample_intent(rng: np.random.RandomState, split: Split = "train") -> Intent:
    pool = intents(split)
    return pool[rng.randint(len(pool))]
