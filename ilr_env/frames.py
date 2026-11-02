"""Reads the env's state observation and expresses it in the robot-base frame.

`PickPlace4x4-v1` observations (obs_mode="state", 61 numbers) are in the world
(table) frame. Actions, labels and most recorded arrays are in the robot-base
frame, which is the world frame shifted by the base position (the base is not
rotated). Both the recorder and the deployed policy should use `split_obs` and
`obs_to_base` so the conversion is defined in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .intents import NUM_CUBES, NUM_ZONES
from .layout import LayoutConfig

OBS_DIM = 61
# Slices of the flat state observation, in the order ManiSkill flattens it:
# agent (qpos, qvel), then the env's extra observations (tcp pose, cube poses, zone centers).
OBS_SLICES = {
    "qpos": slice(0, 9),  # 7 arm joints + 2 finger joints (rad, m)
    "qvel": slice(9, 18),
    "tcp_pose": slice(18, 25),  # xyz + quaternion wxyz
    "cube_pose": slice(25, 25 + 7 * NUM_CUBES),  # per cube: xyz + quaternion wxyz
    "zone_pos": slice(53, 53 + 2 * NUM_ZONES),  # per zone: xy
}
ROBOT_BASE_XYZ = np.array([*LayoutConfig().robot_base_xy, 0.0])  # world position of the robot base


@dataclass
class BaseFrameObs:
    """The parts of an observation the policy needs, in the robot-base frame.

    Every array has a leading time (or batch) dimension N.
    """

    tcp_pos: np.ndarray  # (N, 3) m
    tcp_yaw: np.ndarray  # (N,) rad, yaw of the downward-pointing gripper
    gripper_width: np.ndarray  # (N,) m, distance between the fingers
    cube_pos: np.ndarray  # (N, 4, 3) m, cube order from intents.CUBE_NAMES
    cube_yaw: np.ndarray  # (N, 4) rad
    zone_pos: np.ndarray  # (N, 4, 2) m, zone order from intents.ZONE_NAMES


def split_obs(obs: np.ndarray) -> dict[str, np.ndarray]:
    """Splits flat (N, 61) observations into named parts (world frame)."""
    obs = np.asarray(obs)
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"expected {OBS_DIM}-dim state observations, got {obs.shape}")
    return {name: obs[..., s] for name, s in OBS_SLICES.items()}


def quat_yaw(quat_wxyz: np.ndarray) -> np.ndarray:
    """Yaw about +z of rotations given as wxyz quaternions (..., 4)."""
    w, x, y, z = np.moveaxis(np.asarray(quat_wxyz), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def downward_tcp_yaw(quat_wxyz: np.ndarray) -> np.ndarray:
    """Yaw of a downward-pointing gripper, matching `expert.tcp_yaw`: the angle of
    the gripper's x axis in the base xy plane."""
    w, x, y, z = np.moveaxis(np.asarray(quat_wxyz), -1, 0)
    r00 = 1 - 2 * (y * y + z * z)
    r10 = 2 * (x * y + w * z)
    return np.arctan2(r10, r00)


def obs_to_base(obs: np.ndarray) -> BaseFrameObs:
    """Converts flat (N, 61) world-frame observations to base-frame arrays."""
    parts = split_obs(np.atleast_2d(obs))
    n = parts["qpos"].shape[0]
    cubes = parts["cube_pose"].reshape(n, NUM_CUBES, 7)
    return BaseFrameObs(
        tcp_pos=parts["tcp_pose"][:, :3] - ROBOT_BASE_XYZ,
        tcp_yaw=downward_tcp_yaw(parts["tcp_pose"][:, 3:]),
        gripper_width=parts["qpos"][:, 7] + parts["qpos"][:, 8],
        cube_pos=cubes[:, :, :3] - ROBOT_BASE_XYZ,
        cube_yaw=quat_yaw(cubes[:, :, 3:]),
        zone_pos=parts["zone_pos"].reshape(n, NUM_ZONES, 2) - ROBOT_BASE_XYZ[:2],
    )
