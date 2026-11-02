"""Checks that sampled styles show up in the measured motion (Phase 2 validation).

    python scripts/style_check.py                 # 200 demos
    python scripts/style_check.py --demos 50 --seed 5000

Demo i uses seed `--seed + i` for its layout, a random training intent and
random motion limits (see ilr_env.style.StyleRanges). For each demo it measures
the TCP speed and jerk labels and writes:

  outputs/style/demos.csv         one row per demo: commanded limits, labels, carry distance
  outputs/style/style_check.png   commanded vs measured speed and jerk, and the carry-distance check
  outputs/style/summary.json      rank correlations and run settings

Nothing here is training data; it only validates the style and label code.
"""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import ilr_env
from ilr_env.expert import ExpertConfig, ScriptedExpert
from ilr_env.style import StyleRanges, measure_motion, motion_labels, sample_limits

REPO = Path(__file__).resolve().parents[1]


def run_demo(env, seed: int, ranges: StyleRanges) -> dict:
    rng = np.random.RandomState(seed)
    intent = ilr_env.sample_intent(rng, "train")
    limits = sample_limits(rng, ranges)
    env.reset(seed=seed, options={"intent": intent.name})
    layout = env.unwrapped.layouts[0]
    carry_distance = float(np.linalg.norm(layout.cube_xy[intent.cube] - layout.zone_xy[intent.zone]))

    rollout = ScriptedExpert(env, ExpertConfig(limits=limits)).run()
    speed, jerk = measure_motion(rollout.tcp_pos, dt=1.0 / env.unwrapped.control_freq)
    labels = motion_labels(speed, jerk, rollout.phases)
    return {
        "seed": seed,
        "intent": intent.name,
        "cmd_speed": limits.max_speed,
        "cmd_accel": limits.max_accel,
        "cmd_jerk": limits.max_jerk,
        **labels,
        "carry_distance": carry_distance,
        "steps": rollout.num_steps,
        "usable": rollout.usable,
    }


def plot(rows: list[dict], path: Path) -> None:
    cmd_v = np.array([r["cmd_speed"] for r in rows])
    cmd_j = np.array([r["cmd_jerk"] for r in rows])
    v95 = np.array([r["speed_label"] for r in rows])
    vmean = np.array([r["speed_mean"] for r in rows])
    j95 = np.array([r["jerk_label"] for r in rows])
    dist = np.array([r["carry_distance"] for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    sc = ax.scatter(cmd_v, v95, c=dist, cmap="viridis", s=14)
    ax.plot([0, cmd_v.max()], [0, cmd_v.max()], "k--", lw=1, label="measured = commanded")
    ax.set(xlabel="commanded max TCP speed (m/s)", ylabel="measured speed label, p95 during carry (m/s)",
           title="Speed: commanded vs measured")
    ax.legend(loc="upper left")
    fig.colorbar(sc, ax=ax, label="carry distance (m)")

    ax = axes[1]
    sc = ax.scatter(cmd_j, j95, c=dist, cmap="viridis", s=14)
    ax.set(xscale="log", yscale="log", xlabel="commanded max TCP jerk (m/s^3)",
           ylabel="measured jerk label, p95 during carry (m/s^3)", title="Jerk: commanded vs measured")
    fig.colorbar(sc, ax=ax, label="carry distance (m)")

    ax = axes[2]
    ax.scatter(dist, vmean / cmd_v, s=12, label="mean speed / commanded", alpha=0.7)
    ax.scatter(dist, v95 / cmd_v, s=12, label="p95 speed / commanded", alpha=0.7)
    ax.set(xlabel="carry distance (m)", ylabel="measured / commanded speed",
           title="Why the label is p95, not the mean")
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demos", type=int, default=200)
    parser.add_argument("--seed", type=int, default=10_000, help="first seed (kept apart from run_expert's)")
    parser.add_argument("--max-steps", type=int, default=1000, help="episode step limit (50 Hz)")
    parser.add_argument("--out", type=str, default=str(REPO / "outputs" / "style"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ranges = StyleRanges()
    env = gym.make(ilr_env.ENV_ID, obs_mode="state", control_mode="pd_ee_pose", max_episode_steps=args.max_steps)
    rows = []
    for i in range(args.demos):
        rows.append(run_demo(env, args.seed + i, ranges))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.demos} demos")
    env.close()

    with open(out_dir / "demos.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, out_dir / "style_check.png")

    col = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    rho = lambda a, b: float(spearmanr(a, b).statistic)  # noqa: E731
    summary = {
        "demos": len(rows),
        "usable_rate": float(col("usable").mean()),
        "steps_max": int(col("steps").max()),
        "rank_corr": {
            "speed_label_vs_commanded_speed": rho(col("speed_label"), col("cmd_speed")),
            "jerk_label_vs_commanded_jerk": rho(col("jerk_label"), col("cmd_jerk")),
            "speed_label_vs_commanded_jerk": rho(col("speed_label"), col("cmd_jerk")),
            "jerk_label_vs_commanded_speed": rho(col("jerk_label"), col("cmd_speed")),
            "p95_ratio_vs_carry_distance": rho(col("speed_label") / col("cmd_speed"), col("carry_distance")),
            "mean_ratio_vs_carry_distance": rho(col("speed_mean") / col("cmd_speed"), col("carry_distance")),
        },
        "style_ranges": asdict(ranges),
        "run": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("demos", "usable_rate", "steps_max", "rank_corr")}, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
