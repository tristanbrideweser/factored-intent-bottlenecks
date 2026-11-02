"""Checks that noisy demos differ from clean ones the way sloppy operators do (Phase 4).

    python scripts/noise_check.py             # 100 clean/noisy pairs
    python scripts/noise_check.py --pairs 30

Pair i records the same layout, intent and execution style twice: once with the
clean expert and once with the sloppy-operator expert (ilr_env/noise.py). It then
compares measures of sloppiness with the speed and jerk labels. Noise should
separate clearly on the sloppiness measures, and should not simply look like a
high-jerk style. Writes:

  outputs/noise/pairs.csv         one row per demo (clean and noisy)
  outputs/noise/noise_check.png   distributions, clean vs noisy
  outputs/noise/summary.json      usable rate, medians, and AUC per measure

AUC = probability that a random noisy demo scores higher than a random clean
one (0.5 = no difference, 1.0 = perfectly separated). Nothing here is training data.
"""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

import ilr_env
from ilr_env.expert import ExpertConfig, Phase, ScriptedExpert
from ilr_env.noise import NoiseConfig, NoisyExpert, sample_noise_plan
from ilr_env.style import measure_motion, motion_labels, sample_limits

REPO = Path(__file__).resolve().parents[1]
STILL_SPEED = 0.01  # m/s: below this the TCP counts as stopped
GRIPPER_PHASES = (Phase.GRASP, Phase.RELEASE)  # stopping is expected here

MEASURES = {
    "path_ratio": "TCP path length / clean path length",
    "pause_s": "time stopped outside grasp/release (s)",
    "movements": "separate movements (start-stop count)",
    "duration_s": "demo duration (s)",
    "speed_label": "speed label (m/s)",
    "jerk_label": "jerk label (m/s^3)",
}


def sloppiness(rollout, dt: float) -> dict:
    speed, jerk = measure_motion(rollout.tcp_pos, dt)
    labels = motion_labels(speed, jerk, rollout.phases)
    moving_phase = np.array([p not in GRIPPER_PHASES for p in rollout.phases])
    step_speed = speed[1:]
    stopped = (step_speed < STILL_SPEED) & moving_phase
    moving = step_speed >= STILL_SPEED
    starts = int(np.sum(moving[1:] & ~moving[:-1]))
    path = float(np.linalg.norm(np.diff(rollout.tcp_pos, axis=0), axis=1).sum())
    return {"path": path, "pause_s": float(stopped.sum() * dt), "movements": starts,
            "duration_s": rollout.num_steps * dt, **labels}


def auc(noisy: np.ndarray, clean: np.ndarray) -> float:
    return float(mannwhitneyu(noisy, clean).statistic / (len(noisy) * len(clean)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=50_000, help="first seed (kept apart from other checks)")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--out", type=str, default=str(REPO / "outputs" / "noise"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = gym.make(ilr_env.ENV_ID, obs_mode="state", control_mode="pd_ee_pose", max_episode_steps=args.max_steps)
    dt = 1.0 / env.unwrapped.control_freq
    rows, events = [], Counter()
    for i in range(args.pairs):
        seed = args.seed + i
        rng = np.random.RandomState(seed)
        intent = ilr_env.sample_intent(rng, "train")
        config = ExpertConfig(limits=sample_limits(rng))
        plan = sample_noise_plan(rng, env.unwrapped.control_freq, NoiseConfig())

        env.reset(seed=seed, options={"intent": intent.name})
        clean = ScriptedExpert(env, config).run()
        env.reset(seed=seed, options={"intent": intent.name})
        noisy = NoisyExpert(env, plan, config).run()

        clean_m = sloppiness(clean, dt)
        for kind, rollout, m in (("clean", clean, clean_m), ("noisy", noisy, sloppiness(noisy, dt))):
            rows.append({"pair": i, "kind": kind, "intent": intent.name, "usable": rollout.usable,
                         "skill": plan.skill if kind == "noisy" else 0.0,
                         "path_ratio": m["path"] / clean_m["path"],
                         **{k: m[k] for k in ("pause_s", "movements", "duration_s", "speed_label", "jerk_label")}})
        events.update(e["type"] for e in noisy.noise_events)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{args.pairs} pairs")
    env.close()

    with open(out_dir / "pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    clean_rows = [r for r in rows if r["kind"] == "clean"]
    noisy_rows = [r for r in rows if r["kind"] == "noisy"]
    col = lambda rs, k: np.array([r[k] for r in rs], dtype=float)  # noqa: E731

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (key, label) in zip(axes.ravel(), MEASURES.items()):
        c, n = col(clean_rows, key), col(noisy_rows, key)
        bins = np.linspace(min(c.min(), n.min()), max(c.max(), n.max()), 30)
        ax.hist(c, bins=bins, alpha=0.6, label="clean")
        ax.hist(n, bins=bins, alpha=0.6, label="noisy")
        ax.set(xlabel=label, ylabel="demos", title=f"{key}  (AUC {auc(n, c):.2f})")
        ax.legend()
    fig.suptitle(f"Clean vs sloppy-operator demos ({args.pairs} pairs, same layout, intent and style)")
    fig.tight_layout()
    fig.savefig(out_dir / "noise_check.png", dpi=130)
    plt.close(fig)

    summary = {
        "pairs": args.pairs,
        "usable_rate": {"clean": float(col(clean_rows, "usable").mean()), "noisy": float(col(noisy_rows, "usable").mean())},
        "median": {k: {"clean": float(np.median(col(clean_rows, k))), "noisy": float(np.median(col(noisy_rows, k)))}
                   for k in MEASURES},
        "auc_noisy_vs_clean": {k: auc(col(noisy_rows, k), col(clean_rows, k)) for k in MEASURES},
        "noise_events": dict(events),
        "noise_config": asdict(NoiseConfig()),
        "run": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("usable_rate", "auc_noisy_vs_clean", "noise_events")}, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
