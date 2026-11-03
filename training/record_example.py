import argparse
import json
import os
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

import ilr_env
from ilr_env.expert import ee_pose_action
from ilr_env.intents import CUBE_NAMES, ZONE_NAMES

from .data import EpisodeSampler, load_demos
from .evaluate import ROLLOUT_SEED, ContextPolicy, intents_of, layout_of
from .model import INTENT_SIZES, load_model, stated_reasons

VIDEO_FPS = 50
AFTER_OUTCOME = 50
CAPTION_LINE = 22


def caption(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    band = CAPTION_LINE * len(lines) + 12
    band += band % 2
    image = Image.new("RGB", (frame.shape[1], frame.shape[0] + band))
    image.paste(Image.fromarray(frame), (0, band))
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((10, 6 + CAPTION_LINE * i), line, fill=(255, 255, 255), font_size=17)
    return np.asarray(image)


def describe(demos, kinds, encoded) -> list[str]:
    reasons = stated_reasons(encoded)
    lines = []
    for k, (demo, kind) in enumerate(zip(demos, kinds)):
        trust = "  ".join(f"{name[:3]} {float(encoded.trust[name][0, k]):.2f}" for name in INTENT_SIZES)
        reason = reasons[k].split(": ", 1)[1]
        lines.append(f"demo {k + 1} [{kind}] {demo.meta.intent:<15} trust {trust}  -> {reason}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--kind", choices=["conflicting", "irrelevant", "noisy"], default="conflicting")
    parser.add_argument("--count", type=int, default=1, help="bad demos in the context")
    parser.add_argument("--outcome", choices=["success", "failure"], default="success", help="which rollout to keep")
    parser.add_argument("--pair", choices=["held_out", "seen"], default="held_out", help="the target intent")
    parser.add_argument("--camera", choices=["all", "render_camera", "top_down", "overhead"], default="all")
    parser.add_argument("--tries", type=int, default=20, help="test layouts to try before giving up")
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--out", type=Path, default=None, help="video path (default: next to the checkpoint)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = load_model(checkpoint).to(args.device)
    sampler = EpisodeSampler(load_demos(args.data, "test"), checkpoint["context_size"], 1, model.config.history,
                             model.config.chunk, checkpoint["style_stats"])
    if args.count >= sampler.k:
        raise SystemExit(f"--count must be below the context size {sampler.k}")
    policy = ContextPolicy(model, args.device)
    env = gym.make(ilr_env.ENV_ID, obs_mode="state", control_mode="pd_ee_pose", intent_split="all",
                   render_mode="rgb_array", max_episode_steps=args.max_steps)
    kinds = ["clean"] * (sampler.k - args.count) + [args.kind] * args.count

    for index, layout in enumerate(sorted(sampler.layouts)[: args.tries]):
        held_out, seen = intents_of(sampler, layout)
        intent = held_out if args.pair == "held_out" else seen
        seed = ROLLOUT_SEED + 3000 + index
        sampler.rng = np.random.default_rng(seed)
        demos = sampler.context_demos(layout, intent.name, kinds)
        policy.use_context(sampler.context_arrays(demos, kinds, sampler.layouts[layout][intent.name]["clean"][0].meta))
        policy.reset()
        obs, _ = env.reset(seed=seed, options={"layout": layout_of(sampler, layout).to_dict(), "intent": intent.name})
        latent = {"source": intent.cube, "destination": intent.zone}
        out = args.out or (args.checkpoint.parent / "examples"
                           / f"{args.kind}_{args.count}_{layout.split('/')[-1]}_{args.outcome}.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_name(out.stem + ".partial.mp4")

        success_step = settled_step = None
        lines: list[str] = []
        with imageio.get_writer(partial, fps=VIDEO_FPS, codec="libx264", macro_block_size=1) as writer:
            for step in range(args.max_steps):
                position, yaw, gripper = policy.act(obs[0].cpu().numpy(), latent)
                if not lines:
                    picked = model.picked(policy.context)
                    lines = [f"{layout}  target {intent} ({args.pair.replace('_', '-')} pair)  context: "
                             f"{sampler.k - args.count} clean + {args.count} {args.kind}  ->  the model picks "
                             f"{CUBE_NAMES[int(picked['source'][0])]} -> {ZONE_NAMES[int(picked['destination'][0])]}",
                             *describe(demos, kinds, policy.encoded)]
                render = env.render() if args.camera == "all" else env.unwrapped.render_rgb_array(args.camera)
                writer.append_data(caption(render[0].cpu().numpy(), lines + [f"step {step}"]))
                obs, _, _, _, info = env.step(torch.from_numpy(ee_pose_action(position, yaw, gripper))[None])
                if success_step is None and bool(info["success"][0]):
                    success_step = step
                if settled_step is None and bool(info["coherent"][0]):
                    settled_step = step
                decided = success_step if success_step is not None else settled_step
                if decided is not None and step >= decided + AFTER_OUTCOME:
                    break

        zone = int(info["placed_zone"][0, intent.cube])
        if success_step is not None:
            result = f"success at step {success_step}"
        else:
            where = ZONE_NAMES[zone] if zone >= 0 else "no zone"
            moved = info["cube_moved"][0].cpu().numpy()
            others = [CUBE_NAMES[i] for i in np.flatnonzero(moved) if i != intent.cube]
            result = (f"failed: {CUBE_NAMES[intent.cube]} ended on {where}"
                      + (f", other cubes moved: {', '.join(others)}" if others else "")
                      + ("" if bool(info["coherent"][0]) else ", not released or not settled")
                      + f", after {step + 1} steps")
        print(f"{layout} {intent}: {result}", flush=True)
        if (success_step is not None) != (args.outcome == "success"):
            partial.unlink()
            continue

        os.replace(partial, out)
        details = {"checkpoint": str(args.checkpoint), "layout": layout, "intent": intent.name, "pair": args.pair,
                   "seed": seed, "outcome": result, "context": [
                       {"kind": kind, "intent": demo.meta.intent, "demo_id": demo.meta.demo_id,
                        "trust": {name: float(policy.encoded.trust[name][0, k]) for name in INTENT_SIZES}}
                       for k, (demo, kind) in enumerate(zip(demos, kinds))],
                   "stated_reasons": stated_reasons(policy.encoded)}
        out.with_suffix(".json").write_text(json.dumps(details, indent=2))
        print("\n".join(lines))
        print(f"wrote {out} ({step + 1} frames) and {out.with_suffix('.json').name}")
        env.close()
        return
    env.close()
    raise SystemExit(f"no {args.outcome} in {args.tries} layouts")


if __name__ == "__main__":
    main()
