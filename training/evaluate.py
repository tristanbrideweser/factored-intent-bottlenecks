import argparse
import json
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import ilr_env
from ilr_env.expert import GRIPPER_CLOSED, GRIPPER_OPEN
from ilr_env.frames import obs_to_base
from ilr_env.intents import NUM_ZONES, Intent
from ilr_env.intervention import Intervention, Rollout, run_rollout
from ilr_env.layout import Layout

from .data import (
    HISTORY_STRIDE,
    POSITION_SCALE,
    EpisodeSampler,
    cube_features,
    load_demos,
    robot_features,
    zone_features,
)
from .metrics import TrustReport
from .model import FactoredPolicy, load_model, stated_reasons

ROLLOUT_SEED = 4_000_000
CONTEXT_CONDITIONS = (("clean", 0), ("conflicting", 1), ("noisy", 1), ("conflicting", 2), ("noisy", 2))


class ContextPolicy:
    def __init__(self, model: FactoredPolicy, device: str):
        self.model, self.device = model.eval(), device
        self.window = HISTORY_STRIDE * (model.config.history - 1) + 1

    def use_context(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = {key: torch.from_numpy(value)[None].to(self.device) for key, value in arrays.items()}

    def reset(self) -> None:
        self.context = None
        self.frames: deque[np.ndarray] = deque(maxlen=self.window)
        self.plan: deque[tuple[np.ndarray, float, float]] = deque()

    @torch.no_grad()
    def act(self, obs: np.ndarray, latent: dict[str, int]) -> tuple[np.ndarray, float, float]:
        base = obs_to_base(obs)
        tensor = lambda features: torch.from_numpy(features).to(self.device)
        if self.context is None:
            self.encoded = self.model.encode(self.arrays["context_tokens"])
            self.context = self.original = self.model.context(self.encoded)
            self.first_destination, self.edited = latent["destination"], False
        elif latent["destination"] != self.first_destination and not self.edited:
            self.context = self.model.overwrite(self.original, "destination", latent["destination"])
            self.edited = True
            self.plan.clear()

        self.frames.append(robot_features(base)[0])
        if not self.plan:
            recent = list(self.frames)
            rows = [recent[max(len(recent) - 1 - HISTORY_STRIDE * k, 0)]
                    for k in reversed(range(self.model.config.history))]
            chunk = self.model.act(self.context, tensor(np.stack(rows))[None], tensor(cube_features(base)),
                                   tensor(zone_features(base)))[0].cpu().numpy()
            for output in chunk[: self.model.config.execute]:
                self.plan.append((base.tcp_pos[0] + output[:3] / POSITION_SCALE, float(output[3]),
                                  GRIPPER_OPEN if output[4] > 0 else GRIPPER_CLOSED))
        return self.plan.popleft()


def intents_of(sampler: EpisodeSampler, layout: str) -> tuple[Intent, Intent]:
    held_out = [Intent.parse(name) for name in sampler.layouts[layout] if Intent.parse(name).held_out]
    training = [Intent.parse(name) for name in sampler.layouts[layout] if not Intent.parse(name).held_out]
    return held_out[0], training[0]


def layout_of(sampler: EpisodeSampler, layout: str) -> Layout:
    group = next(iter(sampler.layouts[layout].values()))
    return Layout.from_array(group["clean"][0].meta.layout)


def spread_demos(pool: EpisodeSampler, intent: str, kinds: list[str], avoid: str) -> list:
    used, demos = {avoid}, []
    for kind in kinds:
        if kind == "conflicting":
            candidates = [d for name, g in pool.intents.items() if name != intent for d in g["clean"]]
        else:
            candidates = pool.intents[intent][kind]
        candidates = [d for d in candidates if d.layout not in used]
        if not candidates:
            raise ValueError(f"no {kind} demo of {intent} left outside layouts {sorted(used)}")
        demo = candidates[pool.rng.integers(len(candidates))]
        used.add(demo.layout)
        demos.append(demo)
    return demos


def rollout_with(env, policy: ContextPolicy, sampler: EpisodeSampler, layout: str, intent: Intent, kinds: list[str],
                 seed: int, max_steps: int, intervention: Intervention | None = None) -> tuple[Rollout, dict]:
    pool = sampler.pool
    pool.rng = np.random.default_rng(seed)
    demos = spread_demos(pool, intent.name, kinds, avoid=layout)
    sampler.context_log.append({"rollout_layout": layout, "intent": intent.name, "seed": seed,
                                "context": [[kind, d.meta.demo_id] for kind, d in zip(kinds, demos)]})
    arrays = pool.context_arrays(demos, kinds, pool.intents[intent.name]["clean"][0].meta)
    policy.use_context(arrays)
    rollout = run_rollout(env, policy, layout_of(sampler, layout), intent, seed, intervention, max_steps)
    return rollout, policy.arrays


def run_robustness(env, policy, sampler, max_steps) -> tuple[dict, list[str]]:
    results, example = {}, []
    for kind, count in CONTEXT_CONDITIONS:
        kinds = ["clean"] * (sampler.k - count) + [kind] * count
        rollouts, report = [], TrustReport(policy.model)
        for index, layout in enumerate(sorted(sampler.layouts)):
            intent, _ = intents_of(sampler, layout)
            rollout, arrays = rollout_with(env, policy, sampler, layout, intent, kinds, ROLLOUT_SEED + index, max_steps)
            rollouts.append(rollout)
            report.add(policy.encoded, policy.original, arrays)
            if kind == "conflicting" and count == 1 and not example:
                example = stated_reasons(policy.encoded)
        name = f"{kind} {count}/{sampler.k}" if count else "clean"
        results[name] = {
            "rollouts": len(rollouts),
            "success": float(np.mean([r.outcome == "original_zone" for r in rollouts])),
            "coherent": float(np.mean([r.coherent for r in rollouts])),
            **report.summary(),
        }
        row = results[name]
        print(f"{name:<20}{row['rollouts']:>9}{row['success']:>9.0%}{row['coherent']:>10.0%}"
              f"{row.get(f'auroc_{kind}', float('nan')):>8.2f}", flush=True)
    return results, example


def run_seen(env, policy, sampler, max_steps) -> dict:
    rollouts = []
    for index, layout in enumerate(sorted(sampler.layouts)):
        _, intent = intents_of(sampler, layout)
        rollout, _ = rollout_with(env, policy, sampler, layout, intent, ["clean"] * sampler.k,
                                  ROLLOUT_SEED + 2000 + index, max_steps)
        rollouts.append(rollout)
    row = {"rollouts": len(rollouts), "success": float(np.mean([r.outcome == "original_zone" for r in rollouts])),
           "coherent": float(np.mean([r.coherent for r in rollouts]))}
    print(f"{'clean, seen pair':<20}{row['rollouts']:>9}{row['success']:>9.0%}{row['coherent']:>10.0%}", flush=True)
    return row


def run_causal(env, policy, sampler, max_steps) -> dict:
    outcomes = []
    for index, layout in enumerate(sorted(sampler.layouts)):
        _, intent = intents_of(sampler, layout)
        new_zone = next(z for z in range(NUM_ZONES) if Intent(intent.cube, z).held_out)
        rollout, _ = rollout_with(env, policy, sampler, layout, intent, ["clean"] * sampler.k,
                                  ROLLOUT_SEED + 1000 + index, max_steps, Intervention(new_zone))
        outcomes.append(rollout.outcome)
    rates = {name: outcomes.count(name) / len(outcomes) for name in sorted(set(outcomes))}
    return {"rollouts": len(outcomes), **rates, "passed": rates.get("redirected", 0.0) > 0.5}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--layouts", type=int, default=None, help="use only the first N test layouts")
    parser.add_argument("--max-steps", type=int, default=1200, help="rollout step limit (50 Hz)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = load_model(checkpoint).to(args.device)
    demos = load_demos(args.data, "test")
    sampler = EpisodeSampler(demos, checkpoint["context_size"], 1, model.config.history, model.config.chunk,
                             checkpoint["style_stats"])
    sampler.pool = EpisodeSampler(demos + load_demos(args.data, "train"), checkpoint["context_size"], 1,
                                  model.config.history, model.config.chunk, checkpoint["style_stats"])
    sampler.context_log = []
    if args.layouts:
        keep = sorted(sampler.layouts)[: args.layouts]
        sampler.layouts = {name: sampler.layouts[name] for name in keep}
    policy = ContextPolicy(model, args.device)
    env = gym.make(ilr_env.ENV_ID, obs_mode="state", control_mode="pd_ee_pose", intent_split="all",
                   max_episode_steps=args.max_steps)

    print(f"{'context':<20}{'rollouts':>9}{'success':>9}{'coherent':>10}{'auroc':>8}", flush=True)
    robustness, example = run_robustness(env, policy, sampler, args.max_steps)
    robustness["clean, seen pair"] = run_seen(env, policy, sampler, args.max_steps)
    print("\nstated reason, one conflicting demo in the context:")
    print("\n".join("  " + line for line in example))
    causal = run_causal(env, policy, sampler, args.max_steps)
    env.close()
    print(f"\ncausal test, held-out pairs: {causal}")
    print(f"majority needed: {'PASS' if causal['passed'] else 'FAIL'}")

    path = args.checkpoint.with_name("evaluation.json")
    path.write_text(json.dumps({"checkpoint": str(args.checkpoint), "step": checkpoint["step"],
                                "robustness": robustness, "causal": causal, "stated_reason": example,
                                "contexts": sampler.context_log}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
