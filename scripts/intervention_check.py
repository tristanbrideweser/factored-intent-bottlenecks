"""Runs the causal test (ilr_env/intervention.py) in state-only mode, with no cameras.

    python scripts/intervention_check.py                                # the test's controls
    python scripts/intervention_check.py --policy outputs/standin/h8.pt # a stand-in policy (train_standin.py)
    python scripts/intervention_check.py --layouts 2                    # quicker

Each condition runs every training intent on `--layouts` fresh layouts. With an
intervention, the destination block is overwritten halfway through the carry
with a different zone from the one it started with:

  baseline   no intervention: does the policy do the task at all?
  held_out   the edit gives a pair never seen in training (the causal test proper)
  seen       the edit gives another training pair, for comparison

The pass criterion is fixed in advance: redirected in a majority of rollouts.
Without `--policy`, the positive control must pass and the negative control must
never be redirected, otherwise the script exits with code 1.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import ilr_env
from ilr_env.intervention import FrozenLatent, Intervention, LatentFollower, run_rollout, summarize, trials
from ilr_env.layout import sample_layout

REPO = Path(__file__).resolve().parents[1]
EVAL_SEED = 3_000_000  # layouts never used by collect.py (see its SPLIT_SEED_OFFSET)
OUTCOMES = ("redirected", "original_zone", "other_zone", "failed", "never_carried")


def run_condition(env, policy, kind: str, layouts: int, max_steps: int) -> dict:
    rollouts = []
    for k in range(layouts):
        seed = EVAL_SEED + k
        layout = sample_layout(np.random.RandomState(seed))
        for intent, new_zone in trials("seen" if kind == "baseline" else kind, k):
            intervention = None if kind == "baseline" else Intervention(new_zone)
            rollouts.append(run_rollout(env, policy, layout, intent, seed, intervention, max_steps))
    rates = summarize(rollouts)
    return {"rollouts": len(rollouts), **{o: rates.get(o, 0.0) for o in OUTCOMES},
            "mean_steps": float(np.mean([r.num_steps for r in rollouts]))}


def print_row(name: str, row: dict) -> None:
    cells = "".join(f"{row[o]:>15.0%}" for o in OUTCOMES)
    print(f"{name:<28}{row['rollouts']:>9}{cells}{row['mean_steps']:>8.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, help="checkpoint from scripts/train_standin.py")
    parser.add_argument("--layouts", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=1200, help="rollout step limit (50 Hz)")
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "intervention")
    args = parser.parse_args()

    env = gym.make(ilr_env.ENV_ID, obs_mode="state", control_mode="pd_ee_pose",
                   intent_split="all", max_episode_steps=args.max_steps)
    print(f"{'condition':<28}{'rollouts':>9}" + "".join(f"{o:>15}" for o in OUTCOMES) + f"{'steps':>8}")

    results = {}
    if args.policy:
        from ilr_env.standin import StandinPolicy
        policy = StandinPolicy.load(args.policy)
        name = args.policy.stem
        for kind in ("baseline", "held_out", "seen"):
            results[f"{name} {kind}"] = run_condition(env, policy, kind, args.layouts, args.max_steps)
            print_row(f"{name} {kind}", results[f"{name} {kind}"])
        passed = results[f"{name} held_out"]["redirected"] > 0.5
        print(f"\nheld-out redirect, majority needed: {'PASS' if passed else 'FAIL'}")
    else:
        follower = LatentFollower(control_freq=env.unwrapped.control_freq)
        for name, policy, kinds in (("positive control", follower, ("baseline", "held_out", "seen")),
                                    ("negative control", FrozenLatent(follower), ("held_out",))):
            for kind in kinds:
                results[f"{name} {kind}"] = run_condition(env, policy, kind, args.layouts, args.max_steps)
                print_row(f"{name} {kind}", results[f"{name} {kind}"])
    env.close()

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.policy.stem if args.policy else 'controls'}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"wrote {path}")

    if not args.policy:
        positive = results["positive control held_out"]["redirected"]
        negative = results["negative control held_out"]["redirected"]
        if positive <= 0.5 or negative > 0:
            raise SystemExit(f"controls failed: positive {positive:.0%}, negative {negative:.0%}")
        print("controls behave as required")


if __name__ == "__main__":
    main()
