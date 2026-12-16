"""Validates a recorded dataset and prints its statistics.

    python scripts/check_dataset.py outputs/datasets/pilot_v3

Checks (exits with code 1 if any fails):
  - collection finished (info.json status "complete")
  - every manifest entry has its .npz, ids are unique, arrays have the documented
    shapes and only finite values
  - every camera listed for a demo has a video with one 128x128 RGB frame per obs
    row (the same cameras for every demo)
  - held-out intents appear only in the test split; no layout (by seed or by
    content) appears in more than one split
  - only the intended cube moved; actions track where the arm actually went
  - every layout has 2 intents with the requested number of clean and noisy demos each
  - every demo succeeded and was coherent; noisy demos log their skill and events
  - all demos of a layout start from the same cube and zone poses, so the scene
    can't reveal the intent
  - redirect demos change destination once, mid-carry, between training intents
  - source_pos and destination_pos (format 3) are the source cube and the zone being headed for
  - base-frame arrays agree with the raw observation (frames.obs_to_base)
  - the stored speed/jerk labels can be recomputed from the stored per-step arrays
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from ilr_env.dataset import FORMAT_VERSION, destination_per_step, load_demo, load_manifest, step_arrays, video_path
from ilr_env.expert import Phase
from ilr_env.frames import OBS_SLICES, obs_to_base
from ilr_env.intents import Intent
from ilr_env.intervention import LIFTED_HEIGHT
from ilr_env.style import motion_labels

PHASES = list(Phase)
FRAME_TOLERANCE = 1e-3  # m: base-frame arrays vs. the raw observation
LABEL_TOLERANCE = 1e-4  # relative: stored vs. recomputed labels
OTHER_CUBE_TOLERANCE = 0.02  # m: other cubes may be nudged at most this much (the env's "moved" threshold)
ACTION_TRACKING_TOLERANCE = 0.08  # m: commanded TCP position vs. where the TCP is one step later
MAX_DELAY = 20  # steps searched when estimating the arm's tracking delay
DELAY_TOLERANCE = 2  # steps: a demo's delay may differ this much from the dataset's typical delay
VIDEO_FRAME_SHAPE = (128, 128, 3)
ITEMS_START = OBS_SLICES["cube_pose"].start  # obs columns from here on are cube poses and zone centers


def check_video(path: Path, expected_frames: int) -> str | None:
    """Problem with one camera video (missing, wrong frame count or size), or None."""
    if not path.exists():
        return "video missing"
    with imageio.get_reader(path) as reader:
        frames = reader.count_frames()
        first = reader.get_data(0)
    if frames != expected_frames:
        return f"{frames} frames, expected {expected_frames} (one per obs row)"
    if first.shape != VIDEO_FRAME_SHAPE:
        return f"frame shape {first.shape}, expected {VIDEO_FRAME_SHAPE}"
    return None


def tracking_delay(action: np.ndarray, tcp_pos: np.ndarray) -> int:
    """How many steps the arm lags its commanded position: the shift d (between
    -MAX_DELAY and MAX_DELAY) that best matches action[t] to tcp_pos[t + 1 + d].

    The PD controller needs a few steps to reach a target, so correctly stored
    demos all share a small positive delay; actions shifted in time stand out.
    """
    target, reached = action[:, :3], tcp_pos[1:]
    n = len(target)
    errors = {}
    for d in range(-MAX_DELAY, MAX_DELAY + 1):
        lo, hi = max(0, -d), min(n, n - d)
        errors[d] = float(np.linalg.norm(target[lo:hi] - reached[lo + d:hi + d], axis=1).mean())
    return min(errors, key=errors.get)


class Checks:
    def __init__(self):
        self.failures: list[str] = []

    def require(self, ok: bool, message: str) -> None:
        if not ok and len(self.failures) < 1000:
            self.failures.append(message)


def expected_rows(rows: str, t: int) -> int:
    return {"T": t, "T+1": t + 1, "1": 1}[rows]


def check_redirect(checks: Checks, meta, intent: Intent, arrays: dict[str, np.ndarray]) -> Intent:
    """Checks one redirect demo and returns the intent it started as."""
    start = Intent(meta.source, meta.redirect["start_destination"])
    switch = meta.redirect["switch_step"]
    checks.require(start != intent, f"{meta.demo_id}: destination never changed")
    checks.require(meta.split != "test" and not start.held_out and not intent.held_out,
                   f"{meta.demo_id}: redirect in {meta.split} from {start} to {intent}")
    redirected = arrays["phase"] == PHASES.index(Phase.REDIRECT)
    checks.require(0 < switch < meta.num_steps and redirected[switch] and not redirected[:switch].any(),
                   f"{meta.demo_id}: switch_step {switch} is not where the redirect starts")
    cube = arrays["cube_pos"][:, meta.source]
    first_zone = arrays["zone_pos"][0, start.zone]
    checks.require(cube[switch, 2] >= LIFTED_HEIGHT, f"{meta.demo_id}: cube not in the air at the switch")
    checks.require(np.linalg.norm(cube[switch, :2] - first_zone) < np.linalg.norm(cube[0, :2] - first_zone),
                   f"{meta.demo_id}: the carry never headed for {start.name} before the switch")
    return start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()

    info = json.loads((args.dataset / "info.json").read_text())
    manifest = load_manifest(args.dataset)
    checks = Checks()
    checks.require(info.get("status") == "complete",
                   f"collection did not finish (status {info.get('status')!r}); the dataset may be partial")
    version = info["format_version"]
    checks.require(version in (2, FORMAT_VERSION), f"format version {version}, expected 2 or {FORMAT_VERSION}")
    checks.require(len({m.demo_id for m in manifest}) == len(manifest), "duplicate demo ids")

    per_layout = defaultdict(Counter)
    seeds_by_split = defaultdict(set)
    layouts_by_split = defaultdict(set)  # layout content, rounded, to catch duplicates across splits
    frame_err, max_lag, max_other_move, steps = 0.0, 0.0, 0.0, []
    delays: dict[str, int] = {}  # demo_id -> arm tracking delay (steps)
    camera_sets: set[tuple[str, ...]] = set()  # every demo should list the same cameras
    start_items: dict[str, np.ndarray] = {}  # layout_id -> cube poses and zone centers at t = 0
    for meta in manifest:
        arrays = load_demo(args.dataset, meta.demo_id)
        t = meta.num_steps
        steps.append(t)
        for name, (rows, shape, dtype) in step_arrays(version).items():
            a = arrays.get(name)
            checks.require(a is not None, f"{meta.demo_id}: missing {name}")
            if a is not None:
                want = (expected_rows(rows, t), *shape)
                checks.require(a.shape == want, f"{meta.demo_id}: {name} shape {a.shape} != {want}")
                checks.require(a.dtype == dtype, f"{meta.demo_id}: {name} dtype {a.dtype} != {np.dtype(dtype)}")
                checks.require(bool(np.isfinite(a).all()), f"{meta.demo_id}: non-finite values in {name}")

        intent = Intent.parse(meta.intent)
        checks.require(intent.held_out == meta.held_out, f"{meta.demo_id}: held_out flag wrong")
        checks.require(not (intent.held_out and meta.split != "test"), f"{meta.demo_id}: held-out intent in {meta.split}")
        checks.require((meta.source, meta.destination) == (intent.cube, intent.zone), f"{meta.demo_id}: source/destination wrong")
        checks.require(meta.success and meta.coherent, f"{meta.demo_id}: not successful and coherent")
        kind = "redirect" if meta.redirect else "noisy" if meta.noisy else "clean"
        start = check_redirect(checks, meta, intent, arrays) if meta.redirect else intent
        if version >= 3 and all(arrays.get(n) is not None for n in ("source_pos", "destination_pos", "cube_pos", "zone_pos")):
            source = arrays["cube_pos"][:, meta.source]
            heading = arrays["zone_pos"][0, destination_per_step(meta)]
            checks.require(arrays["source_pos"].shape == source.shape and np.allclose(arrays["source_pos"], source),
                           f"{meta.demo_id}: source_pos is not where the source cube is")
            checks.require(arrays["destination_pos"].shape == heading.shape and np.allclose(arrays["destination_pos"], heading),
                           f"{meta.demo_id}: destination_pos is not the zone the demo is heading for")
        per_layout[(meta.split, meta.layout_id)][(start.name, kind)] += 1
        layouts_by_split[meta.split].add(tuple(np.round(meta.layout, 6)))
        items = arrays["obs"][0, ITEMS_START:]
        checks.require(np.allclose(items, start_items.setdefault(meta.layout_id, items), atol=1e-5),
                       f"{meta.demo_id}: starts from other cube or zone poses than its layout; the scene may reveal the intent")

        cube_pos, tcp_pos, action = arrays.get("cube_pos"), arrays.get("tcp_pos"), arrays.get("action")
        if cube_pos is not None and cube_pos.shape[0] == t + 1:
            others = [c for c in range(cube_pos.shape[1]) if c != meta.source]
            moved = np.linalg.norm(cube_pos[-1, others, :2] - cube_pos[0, others, :2], axis=1).max()
            max_other_move = max(max_other_move, float(moved))
            checks.require(moved <= OTHER_CUBE_TOLERANCE, f"{meta.demo_id}: another cube moved {moved * 100:.1f} cm")
        if tcp_pos is not None and action is not None and len(action) == t and len(tcp_pos) == t + 1:
            lag = float(np.linalg.norm(action[:, :3] - tcp_pos[1:], axis=1).max())
            max_lag = max(max_lag, lag)
            checks.require(lag <= ACTION_TRACKING_TOLERANCE,
                           f"{meta.demo_id}: actions and TCP positions are {lag * 100:.1f} cm apart")
            if t > 4 * MAX_DELAY:
                delays[meta.demo_id] = tracking_delay(action, tcp_pos)
        camera_sets.add(tuple(meta.cameras))
        for camera in meta.cameras:
            problem = check_video(video_path(args.dataset, meta.demo_id, camera), t + 1)
            checks.require(problem is None, f"{meta.demo_id} {camera}: {problem}")
        if meta.noisy:
            events = meta.noise.get("events", [])
            checks.require("skill" in meta.noise, f"{meta.demo_id}: noisy demo without a skill level")
            checks.require(all(0 <= e["start_step"] <= e["end_step"] <= t for e in events),
                           f"{meta.demo_id}: noise event outside the demo's steps")
        seeds_by_split[meta.split].add(meta.seed // 100)  # the layout seed

        base = obs_to_base(arrays["obs"])
        frame_err = max(frame_err, float(np.abs(base.tcp_pos - arrays["tcp_pos"]).max()),
                        float(np.abs(base.cube_pos - arrays["cube_pos"]).max()))
        labels = motion_labels(arrays["tcp_speed"], arrays["tcp_jerk"], [PHASES[i] for i in arrays["phase"]])
        for key in ("speed_label", "jerk_label", "speed_mean"):
            stored = getattr(meta, key)
            checks.require(abs(labels[key] - stored) <= LABEL_TOLERANCE * max(1.0, abs(stored)),
                           f"{meta.demo_id}: {key} {stored} != recomputed {labels[key]}")

    checks.require(frame_err <= FRAME_TOLERANCE, f"base-frame arrays differ from obs by up to {frame_err * 1000:.2f} mm")
    checks.require(len(camera_sets) <= 1, f"demos record different cameras: {sorted(camera_sets)}")
    typical_delay = int(np.median(list(delays.values()))) if delays else 0
    for demo_id, d in delays.items():
        checks.require(abs(d - typical_delay) <= DELAY_TOLERANCE,
                       f"{demo_id}: arm lags its actions by {d} steps vs typical {typical_delay}: actions misaligned in time?")
    wanted = {"clean": info["args"]["clean"], "noisy": info["args"].get("noisy", 0),
              "redirect": info["args"].get("redirect", 0)}
    for (split, layout_id), counts in per_layout.items():
        intents = {intent for intent, _ in counts}
        checks.require(len(intents) == 2, f"{layout_id}: {len(intents)} intents, expected 2")
        for intent in intents:
            for kind, n_wanted in wanted.items():
                if kind == "redirect" and split == "test":
                    continue
                n = counts[(intent, kind)]
                checks.require(n >= n_wanted, f"{layout_id} {intent}: {n} {kind} demos, expected {n_wanted}")
        if split == "test":
            checks.require(any(Intent.parse(i).held_out for i in intents), f"{layout_id}: no held-out intent")
    splits = list(seeds_by_split)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            checks.require(not (seeds_by_split[a] & seeds_by_split[b]), f"layout seeds shared by {a} and {b}")
            checks.require(not (layouts_by_split[a] & layouts_by_split[b]), f"identical layouts in {a} and {b}")

    # Statistics
    by_split = Counter(m.split for m in manifest)
    size_mb = sum(f.stat().st_size for f in (args.dataset / "demos").glob("*.npz")) / 1e6
    print(f"dataset {args.dataset}  (format v{info['format_version']}, git {info['git_revision']})")
    n_noisy = sum(m.noisy for m in manifest)
    n_redirect = sum(bool(m.redirect) for m in manifest)
    print(f"  demos: {len(manifest)} ({', '.join(f'{k} {v}' for k, v in sorted(by_split.items()))}; "
          f"{n_noisy} noisy, {n_redirect} redirect), layouts: {len(per_layout)}, "
          f"failed while recording: {info.get('counts', {}).get('failed', 'unknown')}")
    if n_noisy:
        kinds = Counter(e["type"] for m in manifest if m.noisy for e in m.noise.get("events", []))
        print(f"  noise events: {dict(sorted(kinds.items()))}")
    print(f"  steps per demo: min {min(steps)}, mean {np.mean(steps):.0f}, max {max(steps)}; disk {size_mb:.1f} MB")
    for key in ("speed_label", "jerk_label"):
        v = np.array([getattr(m, key) for m in manifest])
        print(f"  {key}: {v.min():.3f} - {v.max():.3f} (median {np.median(v):.3f})")
    print(f"  intents used: {dict(sorted(Counter(m.intent for m in manifest).items()))}")
    video_mb = sum(f.stat().st_size for f in (args.dataset / "demos").glob("*.mp4")) / 1e6
    print(f"  cameras: {', '.join(manifest[0].cameras) if manifest and manifest[0].cameras else 'none'}"
          f" ({video_mb:.1f} MB of video)")
    print(f"  max base-frame vs obs difference: {frame_err * 1000:.3f} mm; max action-to-TCP distance "
          f"{max_lag * 100:.1f} cm; largest move of a non-intended cube {max_other_move * 100:.2f} cm")
    if delays:
        spread = Counter(delays.values())
        print(f"  arm tracking delay (steps): typical {typical_delay}, distribution {dict(sorted(spread.items()))}")

    if checks.failures:
        print(f"\nFAILED: {len(checks.failures)} problems")
        for f in checks.failures[:30]:
            print("  - " + f)
        raise SystemExit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
