"""Records expert demonstrations into a dataset (format: ilr_env/dataset.py).

    python scripts/collect.py --name pilot --train-layouts 100 --val-layouts 10 --test-layouts 20
    python scripts/collect.py --name tiny --train-layouts 2 --val-layouts 1 --test-layouts 1 --clean 5 --noisy 2
    python scripts/collect.py --name pilot --workers 6  # 6 simulators at once
    python scripts/collect.py --name pilot --resume     # continue an interrupted run, same settings
    python scripts/collect.py --name pilot_redirect --test-layouts 0 --clean 0 --noisy 0 --redirect 2

Writes outputs/datasets/<name>/. For every layout it records 2 intents, each
with `--clean` demos in different execution styles plus `--noisy` sloppy-operator
demos (ilr_env/noise.py). The training loader mixes demos from any layout into a
context: clean and noisy demos of the target intent, and conflicting demos of any
other intent. The 2 intents of a layout are:

  train / val layouts: 2 training intents
  test layouts:        1 held-out intent + 1 training intent

Intent pairs rotate between sharing the cube, sharing the zone, and sharing
neither, and each intent is used about equally often. Held-out intents never
appear in train or val. Layout seeds are disjoint between splits.

--redirect adds demos whose destination changes mid-carry (ilr_env/redirect.py),
on train and val layouts only and only ever between training intents. They were a
fallback that the final model did not need. If you record them, use a separate
dataset: the same --seed gives the same layouts, and the main dataset stays free
of them.

Demos are state only by default. Pass --images to also record all three cameras
(overhead, top_down, hand_camera) as one MP4 each (slower, much larger).

--workers N records with N simulators in parallel, about 1 GB of memory and one
core each. Layouts are dealt out round-robin, each worker writes its own manifest,
and they are merged in plan order at the end. Killing the main process stops the
workers after their current demo, and --resume continues as usual.

Check the result with scripts/check_dataset.py.
"""

import argparse
import json
import multiprocessing
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import mani_skill
import numpy as np
import torch

import ilr_env
from ilr_env.dataset import (
    FORMAT_VERSION,
    VIDEO_CRF,
    VIDEO_FPS,
    DemoMeta,
    demo_arrays,
    labels_for,
    write_demo,
)
from ilr_env.expert import ExpertConfig, Phase, PlanTooLongError, ScriptedExpert
from ilr_env.intents import CUBE_NAMES, ZONE_NAMES, Intent
from ilr_env.noise import NoiseConfig, NoisyExpert, sample_noise_plan
from ilr_env.redirect import REDIRECT_FRACTION, RedirectExpert, redirect_zones
from ilr_env.style import StyleRanges, sample_limits

REPO = Path(__file__).resolve().parents[1]
SPLIT_SEED_OFFSET = {"train": 0, "val": 1_000_000, "test": 2_000_000}  # keeps layout seeds disjoint
PAIR_KINDS = ("share_cube", "share_zone", "share_neither")
DEMO_SEEDS_PER_LAYOUT = 100  # demo seed = layout seed * 100 + index, so seeds never collide
NOISY_INDEX_START = 20  # noisy demos use indices 20, 21, ... (clean ones 0, 1, ...)
REDIRECT_INDEX_START = 40  # redirect demos use indices 40, 41, ...
RETRY_OFFSET = 50  # a retried demo uses index + 50
ID_PREFIX = {"clean": "", "noisy": "n", "redirect": "r"}  # by demo kind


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


def demo_id_for(job: LayoutJob, intent: Intent, index: int, kind: str) -> str:
    return f"{job.layout_id}-{intent_tag(intent)}-{ID_PREFIX[kind]}{index:02d}"


def record_demo(env, job: LayoutJob, layout, intent: Intent, index: int, ranges: StyleRanges,
                kind: str = "clean") -> tuple[DemoMeta | None, dict | None, dict | None, list[str]]:
    """Records one demo; retries once with a new seed if the first try isn't usable.

    `kind` is "clean", "noisy" or "redirect"; a redirect demo starts out as
    `intent` and ends as another training intent on the same cube. The demo seed
    sets the start pose, the style and the noise plan or redirect, so every demo
    is reproducible from its manifest entry. Returns (meta, arrays, images,
    reasons): the first three are None if both tries failed, and reasons says why
    each failed try was rejected. `images` is empty when the env records state only.
    """
    check_split_intent(job.split, intent)
    reasons = []
    for attempt in (index, index + RETRY_OFFSET):
        demo_seed = job.layout_seed * DEMO_SEEDS_PER_LAYOUT + attempt
        rng = np.random.RandomState(demo_seed)
        limits = sample_limits(rng, ranges)
        final, fraction = intent, 0.0
        if kind == "redirect":
            final = Intent(intent.cube, int(rng.choice(redirect_zones(intent))))
            check_split_intent(job.split, final)
            fraction = float(rng.uniform(*REDIRECT_FRACTION))
        env.reset(seed=demo_seed, options={"layout": layout.to_dict(), "intent": final.name})
        config = ExpertConfig(limits=limits)
        plan = sample_noise_plan(rng, env.unwrapped.control_freq, NoiseConfig()) if kind == "noisy" else None
        if kind == "noisy":
            expert = NoisyExpert(env, plan, config)
        elif kind == "redirect":
            expert = RedirectExpert(env, intent.zone, fraction, config)
        else:
            expert = ScriptedExpert(env, config)
        try:
            rollout = expert.run()
        except PlanTooLongError:
            reasons.append("plan too long")
            continue
        if not rollout.usable:
            reasons.append("failed" if not rollout.success else "incoherent" if not rollout.coherent else "cut off")
            continue
        switch = rollout.phases.index(Phase.REDIRECT) if kind == "redirect" else rollout.num_steps
        destinations = np.where(np.arange(rollout.num_steps) < switch, intent.zone, final.zone)
        arrays = demo_arrays(rollout, 1.0 / env.unwrapped.control_freq, final.cube, destinations)
        labels = labels_for(arrays, rollout)
        meta = DemoMeta(
            demo_id=demo_id_for(job, intent, index, kind),
            split=job.split,
            layout_id=job.layout_id,
            seed=demo_seed,
            layout=layout.to_array().tolist(),
            intent=final.name,
            source=final.cube,
            destination=final.zone,
            held_out=final.held_out,
            commanded_limits={"max_speed": limits.max_speed, "max_accel": limits.max_accel,
                              "max_jerk": limits.max_jerk},
            speed_label=labels["speed_label"],
            jerk_label=labels["jerk_label"],
            speed_mean=labels["speed_mean"],
            noisy=kind == "noisy",
            noise={"skill": plan.skill, "plan": plan.to_dict(), "events": rollout.noise_events} if plan else {},
            success=rollout.success,
            coherent=rollout.coherent,
            num_steps=rollout.num_steps,
            redirect={"start_destination": intent.zone, "fraction": fraction,
                      "switch_step": switch} if kind == "redirect" else {},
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


def check_resumable(previous: dict, info: dict) -> None:
    """One dataset comes from one set of settings and one version of the code."""
    settings = [{k: v for k, v in i["args"].items() if k not in ("resume", "overwrite", "workers")}
                for i in (previous, info)]
    if settings[0] != settings[1]:
        raise SystemExit(f"can't resume: settings differ from the interrupted run ({settings[0]})")
    if previous["git_revision"] != info["git_revision"]:
        raise SystemExit(f"can't resume: started at {previous['git_revision']}, code is now {info['git_revision']}")


def manifest_lines(out: Path) -> list[str]:
    """Every recorded demo's manifest line, from the merged manifest and any worker's."""
    lines = []
    for path in [out / "manifest.jsonl", *sorted(out.glob("manifest.part*.jsonl"))]:
        if path.exists():
            lines += [line for line in path.read_text().splitlines() if line.strip()]
    return lines


def merge_manifests(out: Path, order: dict[str, int]) -> None:
    """Folds the workers' manifests into manifest.jsonl, in plan order, then removes them.
    The merged file is renamed into place, so a crash here loses nothing."""
    parts = sorted(out.glob("manifest.part*.jsonl"))
    if not parts:
        return
    by_id = {}
    for line in manifest_lines(out):
        by_id.setdefault(json.loads(line)["demo_id"], line)
    partial = out / "manifest.jsonl.partial"
    with open(partial, "w") as f:
        f.write("".join(by_id[i] + "\n" for i in sorted(by_id, key=lambda i: order.get(i, len(order)))))
        f.flush()
        os.fsync(f.fileno())
    os.replace(partial, out / "manifest.jsonl")
    for path in parts:
        path.unlink()


def record_jobs(task: dict) -> dict:
    """Records a share of the layout jobs in one simulator, skipping demos already kept.

    With --workers this runs in its own process. It stops once the main process is
    gone, so killing the main process stops the whole recording.
    """
    torch.set_num_threads(1)  # one core per simulator
    env = gym.make(ilr_env.ENV_ID, obs_mode=task["obs_mode"], control_mode="pd_ee_pose",
                   max_episode_steps=task["max_steps"])
    ranges = StyleRanges()
    planned = sum(2 * len(task["kinds_for"][job.split]) for job in task["jobs"])
    counts, failures, start = {"recorded": 0, "failed": 0, "steps": 0}, [], time.time()
    for job in task["jobs"]:
        layout = ilr_env.sample_layout(np.random.RandomState(job.layout_seed))
        for intent in job.intents:
            for index, kind in task["kinds_for"][job.split]:
                if task["parent"] and os.getppid() != task["parent"]:
                    env.close()
                    return {"counts": counts, "failures": failures}
                if demo_id_for(job, intent, index, kind) in task["kept"]:
                    continue
                meta, arrays, images, reasons = record_demo(env, job, layout, intent, index, ranges, kind)
                if meta is None:
                    counts["failed"] += 1
                    failures.append({"layout_id": job.layout_id, "intent": intent.name, "index": index,
                                     "kind": kind, "reasons": reasons})
                    continue
                write_demo(task["out"], meta, arrays, images, manifest=task["manifest"])
                counts["recorded"] += 1
                counts["steps"] += meta.num_steps
                done = counts["recorded"] + counts["failed"]
                if done % 50 == 0:
                    rate = counts["steps"] / (time.time() - start)
                    print(f"  {task['prefix']}{done} of {planned} planned demos, {counts['failed']} failed, "
                          f"{rate:.0f} steps/s", flush=True)
    env.close()
    return {"counts": counts, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="dataset name; written to outputs/datasets/<name>")
    parser.add_argument("--train-layouts", type=int, default=100)
    parser.add_argument("--val-layouts", type=int, default=10)
    parser.add_argument("--test-layouts", type=int, default=20)
    parser.add_argument("--clean", type=int, default=5, help="clean demos per intent per layout")
    parser.add_argument("--noisy", type=int, default=2, help="noisy demos per intent per layout")
    parser.add_argument("--redirect", type=int, default=0,
                        help="mid-carry redirect demos per intent per train/val layout; use a separate dataset")
    parser.add_argument("--seed", type=int, default=0, help="base seed for layouts and styles")
    parser.add_argument("--max-steps", type=int, default=1500,
                        help="episode step limit (50 Hz); slow styles plus noise can pass 1000")
    parser.add_argument("--images", action="store_true", help="also record the camera videos")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing dataset of this name")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted dataset of this name")
    parser.add_argument("--workers", type=int, default=1, help="simulators recording in parallel")
    args = parser.parse_args()
    # Demo seeds are layout_seed * 100 + index; keep clean, noisy, redirect and retry indices apart.
    if (args.clean > NOISY_INDEX_START or NOISY_INDEX_START + args.noisy > REDIRECT_INDEX_START
            or REDIRECT_INDEX_START + args.redirect > RETRY_OFFSET):
        raise SystemExit(f"--clean must be <= {NOISY_INDEX_START}, --noisy <= {REDIRECT_INDEX_START - NOISY_INDEX_START} "
                         f"and --redirect <= {RETRY_OFFSET - REDIRECT_INDEX_START}")
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite can't be combined")

    out = REPO / "outputs" / "datasets" / args.name
    previous = None
    if out.exists() and any(out.iterdir()):
        if args.resume:
            previous = json.loads((out / "info.json").read_text())
        elif args.overwrite:
            shutil.rmtree(out)
        else:
            raise SystemExit(f"{out} already exists; pass --resume to continue it or --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)

    ranges = StyleRanges()
    jobs = [
        job
        for split, count in (("train", args.train_layouts), ("val", args.val_layouts), ("test", args.test_layouts))
        for job in plan_layouts(split, count, args.seed)
    ]
    demo_kinds = ([(i, "clean") for i in range(args.clean)]
                  + [(NOISY_INDEX_START + i, "noisy") for i in range(args.noisy)])
    redirect_kinds = [(REDIRECT_INDEX_START + i, "redirect") for i in range(args.redirect)]
    kinds_for = {"train": demo_kinds + redirect_kinds, "val": demo_kinds + redirect_kinds, "test": demo_kinds}
    total = sum(2 * len(kinds_for[job.split]) for job in jobs)
    order = {demo_id_for(job, intent, index, kind): n for n, (job, intent, (index, kind)) in enumerate(
        (job, intent, kind) for job in jobs for intent in job.intents for kind in kinds_for[job.split])}
    obs_mode = "rgb+state" if args.images else "state"
    env = gym.make(ilr_env.ENV_ID, obs_mode=obs_mode, control_mode="pd_ee_pose", max_episode_steps=args.max_steps)
    base = env.unwrapped  # only to describe the env in info.json; the recording makes its own
    cameras = {} if not args.images else {
        uid: {"width": cam.config.width, "height": cam.config.height, "fov": cam.config.fov}
        for uid, cam in base.scene.sensors.items()
    }

    kept = [DemoMeta(**json.loads(line)) for line in manifest_lines(out)] if previous else []
    counts = {"recorded": len(kept), "failed": 0, "steps": sum(m.num_steps for m in kept)}
    kept_ids = {m.demo_id for m in kept}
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
            "redirect_index": f"{REDIRECT_INDEX_START}, {REDIRECT_INDEX_START + 1}, ...",
            "retry": f"index + {RETRY_OFFSET}",
        },
        "style_ranges": asdict(ranges),
        "noise_config": asdict(NoiseConfig()),
        "expert_config": asdict(ExpertConfig()),  # limits are replaced per demo
    }
    if previous:
        check_resumable(previous, info)
        info["created"] = previous["created"]
        print(f"resuming: {len(kept)}/{total} demos already recorded")
    (out / "info.json").write_text(json.dumps(info, indent=2))
    env.close()

    parallel = args.workers > 1
    tasks = [{"jobs": jobs[k::args.workers], "kinds_for": kinds_for, "kept": kept_ids, "out": out,
              "manifest": f"manifest.part{k}.jsonl" if parallel else "manifest.jsonl",
              "prefix": f"[worker {k}] " if parallel else "", "parent": os.getpid() if parallel else None,
              "obs_mode": obs_mode, "max_steps": args.max_steps} for k in range(args.workers)]
    if parallel:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(record_jobs, tasks))
    else:
        results = [record_jobs(tasks[0])]
    merge_manifests(out, order)
    for result in results:
        for key, value in result["counts"].items():
            counts[key] += value
        failures += result["failures"]

    elapsed = time.time() - start
    info.update(status="complete", counts={**counts, "planned": total, "layouts": len(jobs)},
                failures=failures, wall_time_s=elapsed)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(f"\n{counts['recorded']}/{total} demos recorded ({counts['failed']} failed) in {elapsed:.0f} s -> {out}")


if __name__ == "__main__":
    main()
