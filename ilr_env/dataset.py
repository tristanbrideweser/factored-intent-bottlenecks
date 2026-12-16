"""On-disk format for recorded demonstrations (see scripts/README.md, section 4).

A dataset is a directory:

    <dataset>/
      info.json          how it was generated (settings, counts, format version);
                         "status" is "complete" only after collection finished
      manifest.jsonl     one JSON line of metadata per demo
      demos/<demo_id>.npz           per-step arrays for one demo
      demos/<demo_id>.<camera>.mp4  one video per camera, frame t = obs[t]; only with `collect.py --images`

`write_demo` is used by scripts/collect.py; `load_manifest`, `load_demo` and
`load_video` are what a training loader needs. Nothing else should read or
write these files directly, so the format is defined here only.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import imageio.v2 as imageio
import numpy as np

from .expert import PHASE_INDEX, ExpertRollout
from .frames import obs_to_base
from .style import measure_motion, motion_labels

FORMAT_VERSION = 3  # 2: camera videos (manifest field `cameras`); 3: source_pos, destination_pos

# Camera videos: H.264 at the control rate. yuv444p keeps full colour resolution,
# which matters for telling the small coloured cubes apart at 128x128.
VIDEO_FPS = 50
VIDEO_CRF = 18  # x264 quality: 0 = lossless, 18 = visually lossless, higher = smaller

# Per-step arrays in every .npz and their per-row shapes. T = number of actions.
STEP_ARRAYS = {
    # name: (rows, per-row shape, dtype)
    "obs": ("T+1", (61,), np.float32),  # env state observation, world frame
    "action": ("T", (7,), np.float32),  # pd_ee_pose action sent (base frame)
    "phase": ("T", (), np.int8),  # expert phase index (expert.Phase order)
    "tcp_pos": ("T+1", (3,), np.float32),  # base frame, m
    "tcp_yaw": ("T+1", (), np.float32),  # rad
    "tcp_speed": ("T+1", (), np.float32),  # m/s, measured
    "tcp_jerk": ("T+1", (), np.float32),  # m/s^3, measured
    "gripper_width": ("T+1", (), np.float32),  # m
    "cube_pos": ("T+1", (4, 3), np.float32),  # base frame, m
    "zone_pos": ("1", (4, 2), np.float32),  # base frame, m (zones never move)
    "source_pos": ("T+1", (3,), np.float32),  # base frame, m: the cube being moved, cube_pos[:, source]
    "destination_pos": ("T", (2,), np.float32),  # base frame, m: centre of the zone being headed for
}
ADDED_IN = {"source_pos": 3, "destination_pos": 3}  # format version that introduced an array


def step_arrays(version: int) -> dict[str, tuple]:
    """The STEP_ARRAYS a dataset of this format version has."""
    return {name: spec for name, spec in STEP_ARRAYS.items() if ADDED_IN.get(name, 1) <= version}


@dataclass
class DemoMeta:
    """One line of manifest.jsonl."""

    demo_id: str
    split: str  # "train", "val" or "test"
    layout_id: str  # demos with the same layout_id share one table layout
    seed: int  # episode seed passed to env.reset
    layout: list[float]  # Layout.to_array(), world frame (20)
    intent: str  # e.g. "red->green"
    source: int  # cube index (intents.CUBE_NAMES)
    destination: int  # zone index (intents.ZONE_NAMES)
    held_out: bool
    commanded_limits: dict[str, float]  # max speed / accel / jerk given to the planner
    speed_label: float  # measured, see style.motion_labels
    jerk_label: float
    speed_mean: float
    noisy: bool = False
    noise: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    coherent: bool = True
    num_steps: int = 0
    cameras: list[str] = field(default_factory=list)  # one demos/<demo_id>.<camera>.mp4 each
    redirect: dict[str, Any] = field(default_factory=dict)  # redirect demos only; see destination_per_step


def destination_per_step(meta: DemoMeta) -> np.ndarray:
    """The destination in force at each of the T steps. `meta.destination` is where the
    cube ended up; a redirect demo was heading elsewhere until `switch_step`."""
    destination = np.full(meta.num_steps, meta.destination)
    if meta.redirect:
        destination[: meta.redirect["switch_step"]] = meta.redirect["start_destination"]
    return destination


def demo_arrays(rollout: ExpertRollout, dt: float, source: int, destinations: np.ndarray) -> dict[str, np.ndarray]:
    """All per-step arrays for one rollout, in the STEP_ARRAYS format. `destinations` is
    the zone being headed for at each of the T steps; it changes once in a redirect demo."""
    base = obs_to_base(rollout.obs)
    speed, jerk = measure_motion(rollout.tcp_pos, dt)
    return {
        "obs": rollout.obs.astype(np.float32),
        "action": rollout.actions.astype(np.float32),
        "phase": np.array([PHASE_INDEX[p] for p in rollout.phases], dtype=np.int8),
        "tcp_pos": rollout.tcp_pos.astype(np.float32),
        "tcp_yaw": rollout.tcp_yaw.astype(np.float32),
        "tcp_speed": speed.astype(np.float32),
        "tcp_jerk": jerk.astype(np.float32),
        "gripper_width": base.gripper_width.astype(np.float32),
        "cube_pos": base.cube_pos.astype(np.float32),
        "zone_pos": base.zone_pos[:1].astype(np.float32),
        "source_pos": base.cube_pos[:, source].astype(np.float32),
        "destination_pos": base.zone_pos[0, destinations].astype(np.float32),
    }


def labels_for(arrays: dict[str, np.ndarray], rollout: ExpertRollout) -> dict[str, float]:
    return motion_labels(arrays["tcp_speed"], arrays["tcp_jerk"], rollout.phases)


def video_path(dataset_dir: Path, demo_id: str, camera: str) -> Path:
    return Path(dataset_dir) / "demos" / f"{demo_id}.{camera}.mp4"


def write_video(path: Path, frames: np.ndarray) -> None:
    """Writes (N, H, W, 3) uint8 frames as an H.264 video, crash-safe (temp file + rename)."""
    partial = path.with_name(path.stem + ".partial.mp4")
    with imageio.get_writer(partial, fps=VIDEO_FPS, codec="libx264", macro_block_size=1,
                            pixelformat="yuv444p", ffmpeg_params=["-crf", str(VIDEO_CRF)]) as writer:
        for frame in frames:
            writer.append_data(frame)
    os.replace(partial, path)


def write_demo(dataset_dir: Path, meta: DemoMeta, arrays: dict[str, np.ndarray],
               images: dict[str, np.ndarray] | None = None, manifest: str = "manifest.jsonl") -> None:
    """Saves one demo's arrays and camera videos, then appends its metadata line.

    Crash-safe ordering: each file is written to a temporary name and renamed
    into place, and only then is the manifest line written and flushed to disk.
    So a manifest entry never points at a missing or half-written file.
    Parallel recording gives each worker its own `manifest` file, merged at the end.
    """
    demos = Path(dataset_dir) / "demos"
    demos.mkdir(parents=True, exist_ok=True)
    for camera, frames in (images or {}).items():
        write_video(video_path(dataset_dir, meta.demo_id, camera), frames)
    meta.cameras = sorted(images or {})
    final = demos / f"{meta.demo_id}.npz"
    partial = final.with_suffix(".npz.partial")
    with open(partial, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(partial, final)
    with open(Path(dataset_dir) / manifest, "a") as f:
        f.write(json.dumps(meta.__dict__) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_manifest(dataset_dir: Path) -> list[DemoMeta]:
    with open(Path(dataset_dir) / "manifest.jsonl") as f:
        return [DemoMeta(**json.loads(line)) for line in f if line.strip()]


def load_demo(dataset_dir: Path, demo_id: str) -> dict[str, np.ndarray]:
    with np.load(Path(dataset_dir) / "demos" / f"{demo_id}.npz") as data:
        return {k: data[k] for k in data.files}


def load_video(dataset_dir: Path, demo_id: str, camera: str) -> np.ndarray:
    """One camera's frames as a (T+1, H, W, 3) uint8 array; frame t goes with obs[t]."""
    with imageio.get_reader(video_path(dataset_dir, demo_id, camera)) as reader:
        return np.stack([frame for frame in reader])


def iter_demos(dataset_dir: Path, split: str | None = None) -> Iterator[tuple[DemoMeta, dict[str, np.ndarray]]]:
    for meta in load_manifest(dataset_dir):
        if split is None or meta.split == split:
            yield meta, load_demo(dataset_dir, meta.demo_id)
