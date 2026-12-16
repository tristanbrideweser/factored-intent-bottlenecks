"""Redirect demonstrations: the destination changes partway through the carry.

A fallback that the final model did not need: if a trained policy ignored an
overwritten destination block, it could be retrained on what the expert does when
the destination really changes. The arm carries the cube toward one zone,
comes to rest, then carries it to another and places it there. The second leg is
tagged `Phase.REDIRECT`, so its first step is the moment the destination changes.

None are in the final dataset. `collect.py --redirect` records them, and they
belong in a dataset of their own: training on them would teach the behaviour the
causal test is meant to find out about.
"""

from __future__ import annotations

import numpy as np

from .expert import ExpertConfig, Phase, ScriptedExpert, _Segment, plan_segment
from .intents import NUM_ZONES, Intent

REDIRECT_FRACTION = (0.3, 0.7)  # how far along the carry the destination changes, drawn per demo


def redirect_zones(intent: Intent) -> list[int]:
    """Zones a carry of `intent` can change to without producing a held-out pair."""
    return [z for z in range(NUM_ZONES) if z != intent.zone and not Intent(intent.cube, z).held_out]


class RedirectExpert(ScriptedExpert):
    """The scripted expert with one change of destination. Same interface: the env's
    intent is the final one, and the carry first heads for `start_zone`, turning
    once it has covered `fraction` of the way there."""

    def __init__(self, env, start_zone: int, fraction: float, config: ExpertConfig = ExpertConfig()):
        super().__init__(env, config)
        self.start_zone = start_zone
        self.fraction = fraction

    def plan(self) -> list[_Segment]:
        segments = super().plan()
        index = next(i for i, s in enumerate(segments) if s.phase is Phase.CARRY)
        start, carry = segments[index - 1].goal, segments[index]
        first_zone = self._to_base(np.r_[self.base.layouts[0].zone_xy[self.start_zone], self.config.hover_height])
        turn = start + self.fraction * (first_zone - start)
        yaw, limits = carry.goal_yaw, self.config.limits
        segments[index : index + 1] = [
            _Segment(Phase.CARRY, plan_segment(start, turn, yaw, yaw, limits, self.dt), turn, yaw),
            _Segment(Phase.REDIRECT, plan_segment(turn, carry.goal, yaw, yaw, limits, self.dt), carry.goal, yaw),
        ]
        return segments
