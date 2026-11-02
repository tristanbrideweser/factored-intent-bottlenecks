"""Records expert demonstrations into a dataset (format: ilr_env/dataset.py).

    python scripts/collect.py --name pilot --train-layouts 100 --val-layouts 10 --test-layouts 20
    python scripts/collect.py --name tiny --train-layouts 2 --val-layouts 1 --test-layouts 1 --clean 5 --noisy 2

Writes outputs/datasets/<name>/. For every layout it records 2 intents, each
with `--clean` demos in different execution styles plus `--noisy` sloppy-operator
demos (ilr_env/noise.py), so the training loader can build same-layout contexts
(clean, conflicting from the other intent, and noisy):

  train / val layouts: 2 training intents
  test layouts:        1 held-out intent + 1 training intent

Intent pairs rotate between sharing the cube, sharing the zone, and sharing
neither, and each intent is used about equally often. Held-out intents never
appear in train or val. Layout seeds are disjoint between splits.

Every demo also records all three cameras (overhead, top_down, hand_camera) as
one MP4 each; pass --no-images to record state only (faster, much smaller).

Check the result with scripts/check_dataset.py.
"""

import argparse
import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import mani_skill
import numpy as np

import ilr_env
from ilr_env.dataset import FORMAT_VERSION, VIDEO_CRF, VIDEO_FPS, DemoMeta, demo_arrays, labels_for, write_demo
from ilr_env.expert import ExpertConfig, PlanTooLongError, ScriptedExpert
from ilr_env.intents import CUBE_NAMES, ZONE_NAMES, Intent
from ilr_env.noise import NoiseConfig, NoisyExpert, sample_noise_plan
from ilr_env.style import StyleRanges, sample_limits

REPO = Path(__file__).resolve().parents[1]
SPLIT_SEED_OFFSET = {"train": 0, "val": 1_000_000, "test": 2_000_000}  # keeps layout seeds disjoint
PAIR_KINDS = ("share_cube", "share_zone", "share_neither")
DEMO_SEEDS_PER_LAYOUT = 100  # demo seed = layout seed * 100 + index, so seeds never collide
NOISY_INDEX_START = 20  # noisy demos use indices 20, 21, ... (clean ones 0, 1, ...)
RETRY_OFFSET = 50  # a retried demo uses index + 50


@dataclass(frozen=True)
class LayoutJob:
    split: str
    layout_id: str
    layout_seed: int
    intents: tuple[Intent, Intent]


def pair_kind(a: Intent, b: Intent) -> str:
    if a.cube == b.cube:
        return "share_cube"
    if a.zone == b.zone:
        return "share_zone"
    return "share_neither"


def plan_layouts(split: str, count: int, seed: int) -> list[LayoutJob]:
    """Chooses the 2 intents for each layout of a split (see the module docstring)."""
    rng = np.random.RandomState(seed + SPLIT_SEED_OFFSET[split])
    train_intents = ilr_env.intents("train")
    held_out = ilr_env.intents("test")
    usage = {i: 0 for i in ilr_env.intents("all")}
    jobs = []
    for k in range(count):
        kind = PAIR_KINDS[k % len(PAIR_KINDS)]
        if split == "test":
            firsts = [held_out[k % len(held_out)]]
        else:
            firsts = train_intents
        candidates = [
            (a, b) for a in firsts for b in train_intents if a != b and pair_kind(a, b) == kind
        ]
        least = min(usage[a] + usage[b] for a, b in candidates)
        best = [c for c in candidates if usage[c[0]] + usage[c[1]] == least]
        a, b = best[rng.randint(len(best))]
        usage[a] += 1
        usage[b] += 1
        layout_seed = seed + SPLIT_SEED_OFFSET[split] + k
        jobs.append(LayoutJob(split, f"{split}-{k:04d}", layout_seed, (a, b)))
    return jobs


def check_split_intent(split: str, intent: Intent) -> None:
    """The held-out guard: held-out intents may only be recorded in the test split."""
    if intent.held_out and split != "test":
        raise ValueError(f"held-out intent {intent} must never be recorded in the {split} split")


def intent_tag(intent: Intent) -> str:
    return f"{CUBE_NAMES[intent.cube]}-{ZONE_NAMES[intent.zone]}"


def record_demo(env, job: LayoutJob, layout, intent: Intent, index: int, ranges: StyleRanges,
                noisy: bool = False) -> tuple[DemoMeta | None, dict | None, dict | None, list[str]]:
    """Records one demo; retries once with a new seed if the first try isn't usable.

    The demo seed sets the start pose, the style and (for noisy demos) the noise
    plan, so every demo is reproducible from its manifest entry. Returns
    (meta, arrays, images, reasons): the first three are None if both tries
    failed, and reasons says why each failed try was rejected. `images` is empty
    when the env records state only.
    """
    check_split_intent(job.split, intent)
    reasons = []
    for attempt in (index, index + RETRY_OFFSET):
        demo_seed = job.layout_seed * DEMO_SEEDS_PER_LAYOUT + attempt
        rng = np.random.RandomState(demo_seed)
        limits = sample_limits(rng, ranges)
        env.reset(seed=demo_seed, options={"layout": layout.to_dict(), "intent": intent.name})
        config = ExpertConfig(limits=limits)
        plan = sample_noise_plan(rng, env.unwrapped.control_freq, NoiseConfig()) if noisy else None
        try:
            rollout = NoisyExpert(env, plan, config).run() if noisy else ScriptedExpert(env, config).run()
        except PlanTooLongError:
            reasons.append("plan too long")
            continue
        if not rollout.usable:
            reasons.append("failed" if not rollout.success else "incoherent" if not rollout.coherent else "cut off")
            continue
        arrays = demo_arrays(rollout, dt=1.0 / env.unwrapped.control_freq)
        labels = labels_for(arrays, rollout)
        meta = DemoMeta(
            demo_id=f"{job.layout_id}-{intent_tag(intent)}-{'n' if noisy else ''}{index:02d}",
            split=job.split,
            layout_id=job.layout_id,
            seed=demo_seed,
            layout=layout.to_array().tolist(),
            intent=intent.name,
            source=intent.cube,
            destination=intent.zone,
            held_out=intent.held_out,
            commanded_limits={"max_speed": limits.max_speed, "max_accel": limits.max_accel,
                              "max_jerk": limits.max_jerk},
            speed_label=labels["speed_label"],
            jerk_label=labels["jerk_label"],
            speed_mean=labels["speed_mean"],
            noisy=noisy,
            noise={"skill": plan.skill, "plan": plan.to_dict(), "events": rollout.noise_events} if noisy else {},
            success=rollout.success,
            coherent=rollout.coherent,
            num_steps=rollout.num_steps,
        )
        return meta, arrays, rollout.images, reasons
    return None, None, None, reasons


def git_revision() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        return rev + ("+uncommitted" if dirty else "")
    except OSError:
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="dataset name; written to outputs/datasets/<name>")
    parser.add_argument("--train-layouts", type=int, default=100)
    parser.add_argument("--val-layouts", type=int, default=10)
    parser.add_argument("--test-layouts", type=int, default=20)
    parser.add_argument("--clean", type=int, default=5, help="clean demos per intent per layout")
    parser.add_argument("--noisy", type=int, default=2, help="noisy demos per intent per layout")
    parser.add_argument("--seed", type=int, default=0, help="base seed for layouts and styles")
    parser.add_argument("--max-steps", type=int, default=1500,
                        help="episode step limit (50 Hz); slow styles plus noise can pass 1000")
    parser.add_argument("--no-images", action="store_true", help="record state only, without camera videos")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing dataset of this name")
    args = parser.parse_args()
    # Demo seeds are layout_seed * 100 + index; keep clean, noisy and retry indices apart.
    if args.clean > NOISY_INDEX_START or NOISY_INDEX_START + args.noisy > RETRY_OFFSET:
        raise SystemExit(f"--clean must be <= {NOISY_INDEX_START} and --noisy <= {RETRY_OFFSET - NOISY_INDEX_START}")

    out = REPO / "outputs" / "datasets" / args.name
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{out} already exists; pass --overwrite to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    ranges = StyleRanges()
    jobs = [
        job
        for split, count in (("train", args.train_layouts), ("val", args.val_layouts), ("test", args.test_layouts))
        for job in plan_layouts(split, count, args.seed)
    ]
    total = len(jobs) * 2 * (args.clean + args.noisy)
    demo_kinds = [(i, False) for i in range(args.clean)] + [(NOISY_INDEX_START + i, True) for i in range(args.noisy)]
    obs_mode = "state" if args.no_images else "rgb+state"
    env = gym.make(ilr_env.ENV_ID, obs_mode=obs_mode, control_mode="pd_ee_pose", max_episode_steps=args.max_steps)
    base = env.unwrapped
    cameras = {} if args.no_images else {
        uid: {"width": cam.config.width, "height": cam.config.height, "fov": cam.config.fov}
        for uid, cam in base.scene.sensors.items()
    }

    counts = {"recorded": 0, "failed": 0, "steps": 0}
    failures, start = [], time.time()
    info = {
        "format_version": FORMAT_VERSION,
        "status": "in_progress",  # becomes "complete" only when collection finishes
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_revision": git_revision(),
        "mani_skill_version": mani_skill.__version__,
        "args": vars(args),
        "env": {
            "env_id": ilr_env.ENV_ID, "obs_mode": obs_mode, "control_mode": "pd_ee_pose",
            "robot": base.robot_uids, "cameras": cameras,
            "video": {"fps": VIDEO_FPS, "codec": "libx264", "pixel_format": "yuv444p", "crf": VIDEO_CRF},
            "control_freq": base.control_freq, "sim_freq": base.sim_freq,
            "robot_init_qpos_noise": base.robot_init_qpos_noise, "layout_config": asdict(base.layout_config),
        },
        "seed_scheme": {
            "layout_seed": "seed + split_offset + layout index", "split_offset": SPLIT_SEED_OFFSET,
            "demo_seed": f"layout_seed * {DEMO_SEEDS_PER_LAYOUT} + index",
            "clean_index": "0, 1, ...", "noisy_index": f"{NOISY_INDEX_START}, {NOISY_INDEX_START + 1}, ...",
            "retry": f"index + {RETRY_OFFSET}",
        },
        "style_ranges": asdict(ranges),
        "noise_config": asdict(NoiseConfig()),
        "expert_config": asdict(ExpertConfig()),  # limits are replaced per demo
    }
    (out / "info.json").write_text(json.dumps(info, indent=2))

    for job in jobs:
        layout = ilr_env.sample_layout(np.random.RandomState(job.layout_seed))
        for intent in job.intents:
            for index, noisy in demo_kinds:
                meta, arrays, images, reasons = record_demo(env, job, layout, intent, index, ranges, noisy=noisy)
                if meta is None:
                    counts["failed"] += 1
                    failures.append({"layout_id": job.layout_id, "intent": intent.name, "index": index,
                                     "noisy": noisy, "reasons": reasons})
                    continue
                write_demo(out, meta, arrays, images)
                counts["recorded"] += 1
                counts["steps"] += meta.num_steps
                done = counts["recorded"] + counts["failed"]
                if done % 50 == 0:
                    rate = counts["steps"] / (time.time() - start)
                    print(f"  {done}/{total} demos, {counts['failed']} failed, {rate:.0f} steps/s")
    env.close()

    elapsed = time.time() - start
    info.update(status="complete", counts={**counts, "planned": total, "layouts": len(jobs)},
                failures=failures, wall_time_s=elapsed)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"\n{counts['recorded']}/{total} demos recorded ({counts['failed']} failed) in {elapsed:.0f} s -> {out}")


if __name__ == "__main__":
    main()
