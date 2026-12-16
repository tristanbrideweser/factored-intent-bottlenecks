"""Benchmarks the scripted expert: every intent in a split on N layouts.

    python scripts/run_expert.py                        # all 16 intents x 20 layouts
    python scripts/run_expert.py --split train --layouts 50
    python scripts/run_expert.py --max-speed 0.1 --max-jerk 2   # a slow, smooth style
    python scripts/run_expert.py --layouts 2 --video 4  # also save 4 rollout videos

Layout k uses seed `--seed + k`, so the same layout is reused across intents.
Writes outputs/expert/episodes.csv (one row per episode) and summary.json, and
prints success rate and episode length per intent. A demo is "usable" when the
task succeeded, only the intended cube moved, and the whole motion fit within
the step limit.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
from mani_skill.utils.wrappers.record import RecordEpisode

import ilr_env
from ilr_env.expert import ExpertConfig, MotionLimits, Phase, PlanTooLongError, ScriptedExpert

REPO = Path(__file__).resolve().parents[1]


def make_env(max_steps: int, render: bool):
    return gym.make(
        ilr_env.ENV_ID,
        obs_mode="state",
        control_mode="pd_ee_pose",
        render_mode="rgb_array" if render else None,
        intent_split="all",
        max_episode_steps=max_steps,
    )


def run_episode(env, seed: int, intent: ilr_env.Intent, config: ExpertConfig) -> dict:
    env.reset(seed=seed, options={"intent": intent.name})
    row = {"seed": seed, "intent": intent.name, "held_out": intent.held_out}
    try:
        rollout = ScriptedExpert(env, config).run()
    except PlanTooLongError as e:
        return {**row, "success": False, "completed": False, "usable": False, "coherent": False,
                "steps": 0, "planned_steps": None, "first_success_step": None, "carry_steps": 0,
                "settle_timeouts": 0, "error": str(e)}
    return {
        **row,
        "success": rollout.success,
        "completed": rollout.completed,
        "usable": rollout.usable,
        "coherent": rollout.coherent,
        "steps": rollout.num_steps,
        "planned_steps": rollout.planned_steps,
        "first_success_step": rollout.first_success_step,
        "carry_steps": sum(p is Phase.CARRY for p in rollout.phases),
        "settle_timeouts": rollout.settle_timeouts,
        "error": "",
    }


def save_videos(args, config: ExpertConfig, jobs, out_dir: Path) -> None:
    base_env = make_env(args.max_steps, render=True)
    env = RecordEpisode(
        base_env,
        output_dir=str(out_dir / "videos"),
        save_trajectory=False,
        save_video=True,
        info_on_video=False,  # True crashes inside ManiSkill on numpy 2.5
        video_fps=base_env.unwrapped.control_freq,  # real time
    )
    for seed, intent in jobs[: args.video]:
        run_episode(env, seed, intent, config)
    env.close()  # flushes the last video


def main():
    defaults = MotionLimits()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--layouts", type=int, default=20, help="layouts per intent")
    parser.add_argument("--seed", type=int, default=0, help="first layout seed")
    parser.add_argument("--max-steps", type=int, default=600, help="episode step limit (50 Hz)")
    parser.add_argument("--max-speed", type=float, default=defaults.max_speed, help="TCP speed limit (m/s)")
    parser.add_argument("--max-accel", type=float, default=defaults.max_accel, help="TCP acceleration limit (m/s^2)")
    parser.add_argument("--max-jerk", type=float, default=defaults.max_jerk, help="TCP jerk limit (m/s^3)")
    parser.add_argument("--video", type=int, default=0, help="save videos of the first N episodes")
    parser.add_argument("--out", type=str, default=str(REPO / "outputs" / "expert"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    limits = MotionLimits(max_speed=args.max_speed, max_accel=args.max_accel, max_jerk=args.max_jerk)
    config = ExpertConfig(limits=limits)
    jobs = [(args.seed + k, intent) for k in range(args.layouts) for intent in ilr_env.intents(args.split)]

    env = make_env(args.max_steps, render=False)
    rows, start = [], time.time()
    for i, (seed, intent) in enumerate(jobs):
        rows.append(run_episode(env, seed, intent, config))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(jobs)} episodes, {np.mean([r['usable'] for r in rows]):.1%} usable so far")
    env.close()
    elapsed = time.time() - start
    total_steps = sum(r["steps"] for r in rows)

    with open(out_dir / "episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_intent = defaultdict(list)
    for r in rows:
        by_intent[r["intent"]].append(r)
    print(f"\n{'intent':<18}{'usable':>8}{'success':>9}{'coherent':>10}{'mean steps':>12}")
    for name, rs in by_intent.items():
        tag = " *" if rs[0]["held_out"] else ""
        print(
            f"{name + tag:<18}{np.mean([r['usable'] for r in rs]):>8.0%}{np.mean([r['success'] for r in rs]):>9.0%}"
            f"{np.mean([r['coherent'] for r in rs]):>10.0%}{np.mean([r['steps'] for r in rs]):>12.0f}"
        )
    steps = [r["steps"] for r in rows if r["steps"]]
    summary = {
        "episodes": len(rows),
        "usable_rate": float(np.mean([r["usable"] for r in rows])),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "coherent_rate": float(np.mean([r["coherent"] for r in rows])),
        "not_completed": int(sum(not r["completed"] for r in rows)),
        "plan_too_long": int(sum(bool(r["error"]) for r in rows)),
        "settle_timeouts": int(sum(r["settle_timeouts"] for r in rows)),
        "steps_min_mean_max": [min(steps), float(np.mean(steps)), max(steps)] if steps else None,
        "steps_per_second": total_steps / elapsed,
        "wall_time_s": elapsed,
        "run": {"split": args.split, "layouts": args.layouts, "seed": args.seed, "max_steps": args.max_steps},
        "expert_config": asdict(config),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n* held out. {summary['episodes']} episodes: {summary['usable_rate']:.1%} usable "
          f"({summary['success_rate']:.1%} success, {summary['not_completed']} not completed, "
          f"{summary['plan_too_long']} plan too long), {summary['steps_per_second']:.0f} steps/s, {elapsed:.0f} s")
    print(f"wrote {out_dir / 'episodes.csv'} and {out_dir / 'summary.json'}")

    if args.video:
        save_videos(args, config, jobs, out_dir)
        print(f"wrote {args.video} videos to {out_dir / 'videos'}")


if __name__ == "__main__":
    main()
