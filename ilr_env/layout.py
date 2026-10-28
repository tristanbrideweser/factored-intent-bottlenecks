"""Mixed tabletop layouts: 4 cubes and 4 flat target zones sharing one region.

Coordinates are in the ManiSkill table frame: the table surface is z = 0, the
Franka base sits at (-0.615, 0), and +x points away from the robot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .intents import NUM_CUBES, NUM_ZONES


@dataclass(frozen=True)
class LayoutConfig:
    x_range: tuple[float, float] = (-0.20, 0.12)
    y_range: tuple[float, float] = (-0.25, 0.25)
    robot_base_xy: tuple[float, float] = (-0.615, 0.0)
    # Distance from the robot base, keeping top-down grasps inside the Franka's
    # comfortable workspace (verified with IK in scripts/smoke_test.py).
    reach_range: tuple[float, float] = (0.40, 0.74)
    cube_half_size: float = 0.02
    zone_half_size: float = 0.04
    # Minimum center-to-center distances. Zone-cube keeps every cube fully off
    # every zone at any yaw; cube-cube leaves room for open gripper fingers.
    min_zone_zone: float = 0.125
    min_zone_cube: float = 0.095
    min_cube_cube: float = 0.09
    max_tries_per_item: int = 200
    max_restarts: int = 100


@dataclass
class Layout:
    cube_xy: np.ndarray  # (4, 2)
    cube_yaw: np.ndarray  # (4,)
    zone_xy: np.ndarray  # (4, 2)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.cube_xy = np.asarray(self.cube_xy, dtype=np.float64).reshape(NUM_CUBES, 2)
        self.cube_yaw = np.asarray(self.cube_yaw, dtype=np.float64).reshape(NUM_CUBES)
        self.zone_xy = np.asarray(self.zone_xy, dtype=np.float64).reshape(NUM_ZONES, 2)

    def to_array(self) -> np.ndarray:
        """Flat (20,) vector: cube xy (8), cube yaw (4), zone xy (8)."""
        return np.concatenate([self.cube_xy.ravel(), self.cube_yaw, self.zone_xy.ravel()])

    @classmethod
    def from_array(cls, arr) -> "Layout":
        arr = np.asarray(arr, dtype=np.float64).ravel()
        n_xy, n_yaw = NUM_CUBES * 2, NUM_CUBES
        return cls(arr[:n_xy], arr[n_xy : n_xy + n_yaw], arr[n_xy + n_yaw :])

    def to_dict(self) -> dict:
        return {
            "cube_xy": self.cube_xy.tolist(),
            "cube_yaw": self.cube_yaw.tolist(),
            "zone_xy": self.zone_xy.tolist(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Layout":
        return cls(d["cube_xy"], d["cube_yaw"], d["zone_xy"], d.get("meta", {}))


def _in_region(xy: np.ndarray, cfg: LayoutConfig) -> bool:
    (x0, x1), (y0, y1) = cfg.x_range, cfg.y_range
    if not (x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1):
        return False
    r = np.linalg.norm(xy - np.asarray(cfg.robot_base_xy))
    return cfg.reach_range[0] <= r <= cfg.reach_range[1]


def _sample_point(rng: np.random.RandomState, cfg: LayoutConfig, others, min_dists) -> np.ndarray | None:
    (x0, x1), (y0, y1) = cfg.x_range, cfg.y_range
    for _ in range(cfg.max_tries_per_item):
        xy = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        if not _in_region(xy, cfg):
            continue
        if all(np.linalg.norm(xy - o) >= d for o, d in zip(others, min_dists)):
            return xy
    return None


def sample_layout(rng: np.random.RandomState, cfg: LayoutConfig = LayoutConfig()) -> Layout:
    """Rejection-samples a mixed layout. Zones go first since they need the most room."""
    for restart in range(cfg.max_restarts):
        zones: list[np.ndarray] = []
        cubes: list[np.ndarray] = []
        ok = True
        for _ in range(NUM_ZONES):
            xy = _sample_point(rng, cfg, zones, [cfg.min_zone_zone] * len(zones))
            if xy is None:
                ok = False
                break
            zones.append(xy)
        if ok:
            for _ in range(NUM_CUBES):
                others = zones + cubes
                dists = [cfg.min_zone_cube] * len(zones) + [cfg.min_cube_cube] * len(cubes)
                xy = _sample_point(rng, cfg, others, dists)
                if xy is None:
                    ok = False
                    break
                cubes.append(xy)
        if ok:
            yaw = rng.uniform(-np.pi / 4, np.pi / 4, size=NUM_CUBES)
            return Layout(np.stack(cubes), yaw, np.stack(zones), meta={"restarts": restart})
    raise RuntimeError("could not sample a layout; loosen LayoutConfig spacing or enlarge the region")


def check_layout(layout: Layout, cfg: LayoutConfig = LayoutConfig()) -> list[str]:
    """Returns a list of constraint violations (empty if the layout is valid)."""
    problems = []
    named = [(f"zone{j}", xy, "zone") for j, xy in enumerate(layout.zone_xy)]
    named += [(f"cube{i}", xy, "cube") for i, xy in enumerate(layout.cube_xy)]
    min_d = {
        ("zone", "zone"): cfg.min_zone_zone,
        ("zone", "cube"): cfg.min_zone_cube,
        ("cube", "zone"): cfg.min_zone_cube,
        ("cube", "cube"): cfg.min_cube_cube,
    }
    for name, xy, _ in named:
        if not _in_region(xy, cfg):
            problems.append(f"{name} at {np.round(xy, 3).tolist()} is outside the workspace")
    for a in range(len(named)):
        for b in range(a + 1, len(named)):
            (na, xa, ka), (nb, xb, kb) = named[a], named[b]
            d = float(np.linalg.norm(xa - xb))
            if d < min_d[(ka, kb)] - 1e-9:
                problems.append(f"{na}-{nb} distance {d:.3f} < {min_d[(ka, kb)]:.3f}")
    return problems
