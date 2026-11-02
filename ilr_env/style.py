"""Execution style: how it is sampled per demo and how it is measured.

Each demo gets its own motion limits (max TCP speed, acceleration and jerk),
drawn by `sample_limits`. The labels the model learns from are not those
commanded limits but the *measured* motion: `measure_motion` turns the recorded
TCP positions into per-step speed and jerk, and `motion_labels` reduces them to
one number per demo.

The label definition lives only in `motion_labels`, so it can change (for
example after the model team's review) without re-recording any data: every
demo stores its full per-step TCP positions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.signal import savgol_filter

from .expert import MotionLimits, Phase

# Savitzky-Golay smoothing for derivatives of the 50 Hz TCP positions: a cubic
# fit over 9 samples (0.18 s). Wide enough to keep the third derivative stable,
# short enough to keep the shape of a ~1 s segment.
SAVGOL_WINDOW = 9
SAVGOL_POLYORDER = 3


@dataclass(frozen=True)
class StyleRanges:
    """Ranges the per-demo motion limits are drawn from (log-uniform, independent).

    In a 200-demo check the longest clean demo took 650 control steps; noisy
    demos are longer, so collection uses max_episode_steps=1500.

    The arm's controller can't follow very sharp jerk: commanded jerk of 2-20
    m/s^3 measures as about 2-7 m/s^3 (see docs/data_spec.md, section 4).
    """

    speed: tuple[float, float] = (0.1, 0.4)  # m/s
    accel: tuple[float, float] = (0.5, 2.0)  # m/s^2
    jerk: tuple[float, float] = (2.0, 20.0)  # m/s^3


def _log_uniform(rng: np.random.RandomState, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def sample_limits(rng: np.random.RandomState, ranges: StyleRanges = StyleRanges()) -> MotionLimits:
    """Draws one demo's motion limits. Yaw limits keep their defaults: style is in the TCP's motion."""
    return MotionLimits(
        max_speed=_log_uniform(rng, *ranges.speed),
        max_accel=_log_uniform(rng, *ranges.accel),
        max_jerk=_log_uniform(rng, *ranges.jerk),
    )


def measure_motion(tcp_pos: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample TCP speed (m/s) and jerk magnitude (m/s^3) from positions sampled every `dt` s.

    `tcp_pos` is (N, 3), e.g. `ExpertRollout.tcp_pos`. Returns two (N,) arrays.
    """
    if len(tcp_pos) < SAVGOL_WINDOW:
        raise ValueError(f"need at least {SAVGOL_WINDOW} samples, got {len(tcp_pos)}")
    smooth = dict(window_length=SAVGOL_WINDOW, polyorder=SAVGOL_POLYORDER, delta=dt, axis=0, mode="interp")
    velocity = savgol_filter(tcp_pos, deriv=1, **smooth)
    jerk = savgol_filter(tcp_pos, deriv=3, **smooth)
    return np.linalg.norm(velocity, axis=1), np.linalg.norm(jerk, axis=1)


def motion_labels(
    speed: np.ndarray,
    jerk: np.ndarray,
    phases: Sequence[Phase],
    window: Sequence[Phase] = (Phase.CARRY,),
    percentile: float = 95.0,
) -> dict[str, float]:
    """One speed and one jerk label per demo, from the per-sample measurements.

    `speed` and `jerk` have one sample per recorded TCP position (T+1); `phases`
    has one entry per action (T). Sample t+1 is the position reached after
    action t, so it belongs to that action's phase.

    The labels are the `percentile` over the `window` phases. A high percentile
    rather than the mean: the mean depends on how far the carry is, because
    short carries spend most of their time speeding up and slowing down.
    """
    in_window = np.array([p in window for p in phases])
    if not in_window.any():
        raise ValueError(f"no steps in phases {[p.value for p in window]}")
    s, j = speed[1:][in_window], jerk[1:][in_window]
    return {
        "speed_label": float(np.percentile(s, percentile)),
        "jerk_label": float(np.percentile(j, percentile)),
        "speed_mean": float(s.mean()),
    }
