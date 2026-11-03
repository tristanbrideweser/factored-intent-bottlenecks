import argparse
import json
import os
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import ilr_env
from ilr_env.expert import ExpertConfig, ScriptedExpert, ee_pose_action
from ilr_env.frames import obs_to_base
from ilr_env.intents import CUBE_NAMES, CUBE_RGBA, ZONE_NAMES, ZONE_RGBA, Intent
from ilr_env.layout import sample_layout
from ilr_env.noise import NoiseConfig, NoisePlan, NoisyExpert
from ilr_env.style import sample_limits

from .data import action_targets, demo_tokens, scene_features
from .evaluate import ContextPolicy
from .model import INTENT_SIZES, load_model, stated_reasons
from .record_example import AFTER_OUTCOME, VIDEO_FPS, caption

LAYOUT_SEED = 5_000_000
TRIES = 5


class Filmed(gym.Wrapper):
    def __init__(self, env, camera: str):
        super().__init__(env)
        self.camera = camera
        self.writer, self.lines, self.path = None, [], []

    def film(self, writer, lines: list[str]) -> None:
        self.writer, self.lines, self.path = writer, lines, []

    def _frame(self, obs) -> None:
        state = obs["state"] if isinstance(obs, dict) else obs
        self.path.append(state[0, 18:20].cpu().numpy())
        if self.writer is not None:
            render = self.env.render() if self.camera == "all" else self.env.unwrapped.render_rgb_array(self.camera)
            self.writer.append_data(caption(render[0].cpu().numpy(), self.lines + [f"step {len(self.path) - 1}"]))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._frame(obs)
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        self._frame(result[0])
        return result


def odd_path(rng: np.random.RandomState) -> NoisePlan:
    config = NoiseConfig()
    return NoisePlan(skill=1.0, drift_amplitude=config.drift_amplitude, drift_seed=int(rng.randint(2**31 - 1)),
                     detour=config.detour_offset * float(rng.choice([-1, 1])))


PATH_COLORS = ["tab:gray", "tab:olive", "tab:purple", "tab:red"]


def plot_paths(path: Path, panels: list[tuple[str, object, list[tuple]]]) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 6), squeeze=False)
    half = 0.04
    for ax, (title, layout, lines) in zip(axes[0], panels):
        for j, (x, y) in enumerate(layout.zone_xy):
            ax.add_patch(plt.Rectangle((x - half, y - half), 2 * half, 2 * half, color=ZONE_RGBA[j][:3], alpha=0.8))
            ax.annotate(f"{ZONE_NAMES[j]} zone", (x, y - half - 0.015), ha="center", fontsize=8)
        for i, (x, y) in enumerate(layout.cube_xy):
            ax.add_patch(plt.Rectangle((x - 0.02, y - 0.02), 0.04, 0.04, facecolor=CUBE_RGBA[i][:3], edgecolor="black"))
            ax.annotate(f"{CUBE_NAMES[i]} cube", (x, y + 0.03), ha="center", fontsize=8)
        for xy, label, color, dashed in lines:
            ax.plot(xy[:, 0], xy[:, 1], color=color, lw=2.5 if dashed else 1.5, ls="--" if dashed else "-", label=label)
            ax.plot(*xy[0], "o", color=color)
        ax.set_aspect("equal")
        ax.set_xlim(-0.24, 0.16)
        ax.set_ylim(-0.29, 0.29)
        ax.set_xlabel("x (m, away from the robot)")
        ax.set_ylabel("y (m)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Gripper paths, seen from above (dot = start)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cube", choices=CUBE_NAMES, default="yellow")
    parser.add_argument("--zone", choices=ZONE_NAMES, default="green")
    parser.add_argument("--wrong-zone", choices=ZONE_NAMES, default="blue", help="the corrupted demo's zone")
    parser.add_argument("--seed", type=int, default=0, help="picks the random scenes")
    parser.add_argument("--scenes", choices=["shared", "per-demo"], default="shared",
                        help="one scene for everything, or a new random scene for each demo and the rollout")
    parser.add_argument("--trust-other-scenes", action="store_true",
                        help="treat every demo as coming from the current scene, so none is rejected as irrelevant")
    parser.add_argument("--camera", choices=["all", "render_camera", "top_down", "overhead"], default="all")
    parser.add_argument("--max-steps", type=int, default=1200, help="the model's rollout limit (50 Hz)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: next to the checkpoint)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    intent = Intent.parse(f"{args.cube}->{args.zone}")
    wrong = Intent.parse(f"{args.cube}->{args.wrong_zone}")
    if wrong == intent:
        raise SystemExit("--wrong-zone must differ from --zone")

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = load_model(checkpoint).to(args.device)
    seed = LAYOUT_SEED + 1000 * args.seed
    scene_seeds = [seed] * 5 if args.scenes == "shared" else [seed + 100 * (k + 1) for k in range(4)] + [seed + 500]
    layouts = [sample_layout(np.random.RandomState(s)) for s in scene_seeds]
    name = f"custom_{args.cube}_{args.zone}_seed{args.seed}" + ("" if args.scenes == "shared" else "_per-demo") \
        + ("_trust-other-scenes" if args.trust_other_scenes else "")
    out = args.out or args.checkpoint.parent / name
    out.mkdir(parents=True, exist_ok=True)
    env = Filmed(gym.make(ilr_env.ENV_ID, obs_mode="state", control_mode="pd_ee_pose", intent_split="all",
                          render_mode="rgb_array", max_episode_steps=1500), args.camera)
    for k, (scene_seed, layout) in enumerate(zip(scene_seeds, layouts)):
        if k and args.scenes == "shared":
            break
        who = "every demo and the rollout" if args.scenes == "shared" else (f"demo {k + 1}" if k < 4 else "rollout")
        print(f"scene for {who} (seed {scene_seed}): {args.cube} cube at "
              f"{np.round(layout.cube_xy[intent.cube] * 100).astype(int).tolist()} cm, {args.zone} zone at "
              f"{np.round(layout.zone_xy[intent.zone] * 100).astype(int).tolist()} cm")

    plans = [("clean", intent, False), ("clean", intent, False), ("odd path", intent, True), ("corrupted", wrong, False)]
    demos, tokens, scenes = [], [], []
    for k, (label, demo_intent, odd) in enumerate(plans):
        layout, scene_seed = layouts[k], scene_seeds[k]
        for attempt in range(TRIES):
            demo_seed = seed + 10 * k + attempt
            rng = np.random.RandomState(demo_seed)
            config = ExpertConfig(limits=sample_limits(rng))
            video = out / f"demo_{k + 1}_{label.replace(' ', '_')}.mp4"
            partial = video.with_name(video.stem + ".partial.mp4")
            with imageio.get_writer(partial, fps=VIDEO_FPS, codec="libx264", macro_block_size=1) as writer:
                env.film(writer, [f"demo {k + 1} of 4  [{label}]  {demo_intent}   max speed "
                                  f"{config.limits.max_speed:.2f} m/s   scene seed {scene_seed}"])
                env.reset(seed=demo_seed, options={"layout": layout.to_dict(), "intent": demo_intent.name})
                expert = NoisyExpert(env, odd_path(rng), config) if odd else ScriptedExpert(env, config)
                rollout = expert.run()
            env.film(None, [])
            if rollout.usable:
                os.replace(partial, video)
                break
            partial.unlink()
        else:
            raise SystemExit(f"the expert couldn't record demo {k + 1} in {TRIES} tries")
        base = obs_to_base(rollout.obs)
        tokens.append(demo_tokens(base, action_targets(base, rollout.actions)))
        scenes.append(scene_features(base)[0])
        demos.append({"index": k + 1, "label": label, "intent": demo_intent.name, "seed": demo_seed,
                      "scene_seed": scene_seed, "layout": layout.to_dict(),
                      "steps": rollout.num_steps, "video": video.name, "path": rollout.obs[:, 18:20].tolist(),
                      "noise_events": [e["type"] for e in rollout.noise_events]})
        print(f"demo {k + 1} [{label}] {demo_intent}: {rollout.num_steps} steps -> {video.name}", flush=True)

    rollout_seed = seed + 999
    obs, _ = env.reset(seed=rollout_seed, options={"layout": layouts[4].to_dict(), "intent": intent.name})
    if args.trust_other_scenes:
        scenes = [scene_features(obs_to_base(obs[0].cpu().numpy()))[0]] * len(scenes)
    policy = ContextPolicy(model, args.device)
    policy.use_context({"context_tokens": np.stack(tokens), "context_scene": np.stack(scenes)})
    policy.reset()
    latent = {"source": intent.cube, "destination": intent.zone}
    position, yaw, gripper = policy.act(obs[0].cpu().numpy(), latent)
    encoded, picked = policy.encoded, model.picked(policy.context)
    reasons = stated_reasons(encoded)
    trust = [{name: float(encoded.trust[name][0, k]) for name in INTENT_SIZES} for k in range(len(demos))]
    mode = ("one shared scene" if args.scenes == "shared" else "each demo in its own scene"
            + (", told to trust other scenes" if args.trust_other_scenes else ""))
    lines = [f"model, context of 4 demos ({mode})  ->  picks {CUBE_NAMES[int(picked['source'][0])]} -> "
             f"{ZONE_NAMES[int(picked['destination'][0])]}   (target {intent}, a held-out pair: {intent.held_out})"]
    relevance = encoded.relevance[0].tolist()
    lines += [f"demo {d['index']} [{d['label']}] {d['intent']:<15} same scene {r:.2f}  trust sou {t['source']:.2f}  "
              f"des {t['destination']:.2f}  -> {reason.split(': ', 1)[1]}"
              for d, t, r, reason in zip(demos, trust, relevance, reasons)]

    video = out / "model_rollout.mp4"
    success_step = settled_step = None
    with imageio.get_writer(video, fps=VIDEO_FPS, codec="libx264", macro_block_size=1) as writer:
        env.film(writer, lines)
        env._frame(obs)
        for step in range(args.max_steps):
            if step:
                position, yaw, gripper = policy.act(obs[0].cpu().numpy(), latent)
            obs, _, _, _, info = env.step(torch.from_numpy(ee_pose_action(position, yaw, gripper))[None])
            if success_step is None and bool(info["success"][0]):
                success_step = step
            if settled_step is None and bool(info["coherent"][0]):
                settled_step = step
            decided = success_step if success_step is not None else settled_step
            if decided is not None and step >= decided + AFTER_OUTCOME:
                break
    model_path = np.asarray(env.path)
    env.film(None, [])
    env.close()

    zone = int(info["placed_zone"][0, intent.cube])
    outcome = (f"success at step {success_step}" if success_step is not None else
               f"failed: {CUBE_NAMES[intent.cube]} ended on {ZONE_NAMES[zone] if zone >= 0 else 'no zone'}")
    demo_lines = [(np.asarray(d["path"]), f"demo {d['index']}: {d['label']} ({d['intent']})", color, False)
                  for d, color in zip(demos, PATH_COLORS)]
    model_line = (model_path, f"model rollout ({intent}): {outcome.split(':')[0]}", "black", True)
    if args.scenes == "shared":
        panels = [(f"one scene (seed {seed})", layouts[0], demo_lines + [model_line])]
    else:
        panels = [(f"demo {d['index']} scene (seed {s})", layout, [line])
                  for d, s, layout, line in zip(demos, scene_seeds, layouts, demo_lines)]
        panels.append((f"model's scene (seed {scene_seeds[4]})", layouts[4], [model_line]))
    plot_paths(out / "paths_top_down.png", panels)
    summary = {"checkpoint": str(args.checkpoint), "scenes": args.scenes, "trust_other_scenes": args.trust_other_scenes,
               "rollout_scene_seed": scene_seeds[4], "rollout_layout": layouts[4].to_dict(),
               "target": intent.name, "rollout_seed": rollout_seed, "outcome": outcome,
               "picked": f"{CUBE_NAMES[int(picked['source'][0])]}->{ZONE_NAMES[int(picked['destination'][0])]}",
               "demos": [{**{k: v for k, v in d.items() if k != "path"}, "same_scene": rel, "trust": t,
                          "stated_reason": r} for d, t, rel, r in zip(demos, trust, relevance, reasons)]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))
    print(f"model rollout: {outcome}")
    print(f"wrote {out}/: 4 demo videos, model_rollout.mp4, paths_top_down.png, summary.json")


if __name__ == "__main__":
    main()
