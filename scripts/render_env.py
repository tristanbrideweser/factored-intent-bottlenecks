"""Render PickPlace4x4 layouts, either in the interactive viewer or as image sheets.

Examples:
    # Contact sheet of 12 random layouts (top-down), intended cube and zone marked
    python scripts/render_env.py sheet --num 12

    # Same layouts from the perspective camera with the robot visible
    python scripts/render_env.py sheet --num 6 --camera render_camera --show-robot

    # The angled overhead view (one of the cameras `collect.py --images` records)
    python scripts/render_env.py sheet --num 8 --camera overhead --show-robot

    # Held-out intents only, or one fixed intent across many layouts
    python scripts/render_env.py sheet --split test
    python scripts/render_env.py sheet --intent "yellow->green"

    # Interactive SAPIEN viewer: one layout until you close the window,
    # or cycle through 10 layouts, 4 seconds each
    python scripts/render_env.py viewer --seed 3
    python scripts/render_env.py viewer --num 10 --hold 4
"""

import argparse
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw

import ilr_env
from ilr_env import CUBE_NAMES, ZONE_NAMES, Intent

REPO = Path(__file__).resolve().parents[1]


def make_env(args, render_mode):
    return gym.make(
        ilr_env.ENV_ID,
        obs_mode="state",
        control_mode="pd_joint_pos",
        render_mode=render_mode,
        intent_split=args.split,
    )


def reset_options(args):
    return {"intent": args.intent} if args.intent else {}


def describe(env, seed):
    base = env.unwrapped
    intent, layout = base.intents[0], base.layouts[0]
    tag = " (held out)" if intent.held_out else ""
    lines = [f"seed {seed}: intent {intent}{tag}"]
    for i, name in enumerate(CUBE_NAMES):
        x, y = layout.cube_xy[i]
        lines.append(f"  cube {name:<8} ({x:+.3f}, {y:+.3f})  yaw {np.degrees(layout.cube_yaw[i]):+5.1f} deg")
    for j, name in enumerate(ZONE_NAMES):
        x, y = layout.zone_xy[j]
        lines.append(f"  zone {name:<8} ({x:+.3f}, {y:+.3f})")
    return "\n".join(lines)


def hold_action(env):
    qpos = env.unwrapped.agent.robot.get_qpos()
    return torch.cat([qpos[:, :7], torch.ones(qpos.shape[0], 1)], dim=1)


def stow_robot(env):
    """Swings the arm sideways so it doesn't hide the layout from the top-down camera."""
    agent = env.unwrapped.agent
    q = torch.tensor(agent.keyframes["rest"].qpos, dtype=torch.float32)[None]
    q[0, 0] = np.pi / 2
    agent.robot.set_qpos(q)


def project(env, camera, points_xyz):
    params = env.unwrapped.scene.human_render_cameras[camera].get_params()
    extrinsic = params["extrinsic_cv"][0].cpu().numpy()
    intrinsic = params["intrinsic_cv"][0].cpu().numpy()
    homog = np.c_[points_xyz, np.ones(len(points_xyz))]
    cam = (extrinsic @ homog.T).T
    pix = (intrinsic @ cam.T).T
    return pix[:, :2] / pix[:, 2:3]


def annotate(env, camera, img, seed):
    base = env.unwrapped
    intent, layout = base.intents[0], base.layouts[0]
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    cube_xyz = np.r_[layout.cube_xy[intent.cube], base.cube_half_size]
    zone_xyz = np.r_[layout.zone_xy[intent.zone], 0.0]
    (cu, cv), (zu, zv) = project(env, camera, np.stack([cube_xyz, zone_xyz]))
    zh = base.zone_half_size
    corners = np.array([[zh, zh, 0], [-zh, zh, 0], [-zh, -zh, 0], [zh, -zh, 0]]) + zone_xyz
    zone_px = project(env, camera, corners)
    draw.line([cu, cv, zu, zv], fill=(255, 255, 255), width=3)
    r = 22
    draw.ellipse([cu - r, cv - r, cu + r, cv + r], outline=(255, 255, 255), width=4)
    draw.polygon([tuple(p) for p in zone_px], outline=(255, 255, 255), width=4)
    tag = " (held out)" if intent.held_out else ""
    label = f"seed {seed}  {intent}{tag}"
    draw.rectangle([0, 0, im.width, 28], fill=(0, 0, 0))
    draw.text((8, 6), label, fill=(255, 255, 255), font_size=18)
    return np.asarray(im)


def run_sheet(args):
    env = make_env(args, "rgb_array")
    tiles = []
    for k in range(args.num):
        seed = args.seed + k
        env.reset(seed=seed, options=reset_options(args))
        print(describe(env, seed))
        if not args.show_robot:
            stow_robot(env)
        img = env.unwrapped.render_rgb_array(args.camera)[0].cpu().numpy()
        tiles.append(annotate(env, args.camera, img, seed))
    env.close()

    cols = min(args.cols, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    h, w, _ = tiles[0].shape
    sheet = np.full((rows * h, cols * w, 3), 255, dtype=np.uint8)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = tile
    out = Path(args.out) if args.out else REPO / "outputs" / f"layouts_{args.camera}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).resize((cols * w // 2, rows * h // 2), Image.LANCZOS).save(out)
    print(f"\nwrote {out}")


def run_viewer(args):
    env = make_env(args, "human")
    for k in range(args.num):
        seed = args.seed + k
        env.reset(seed=seed, options=reset_options(args))
        print(describe(env, seed) + "\n")
        start = time.time()
        while args.hold <= 0 or time.time() - start < args.hold:
            env.step(hold_action(env))
            viewer = env.render()
            if viewer.closed:
                env.close()
                return
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["sheet", "viewer"])
    parser.add_argument("--seed", type=int, default=0, help="first seed; layout k uses seed + k")
    parser.add_argument("--num", type=int, default=None, help="number of layouts (sheet: 12, viewer: 1)")
    parser.add_argument("--split", choices=["train", "test", "all"], default="train", help="intent pool to sample from")
    parser.add_argument("--intent", type=str, default=None, help='fixed intent for every layout, e.g. "red->green"')
    parser.add_argument("--camera", choices=["top_down", "overhead", "render_camera"], default="top_down")
    parser.add_argument("--show-robot", action="store_true", help="sheet: leave the arm in its rest pose")
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--hold", type=float, default=0, help="viewer: seconds per layout (0 = until closed)")
    parser.add_argument("--out", type=str, default=None, help="sheet: output path")
    args = parser.parse_args()
    if args.intent:
        Intent.parse(args.intent)
    if args.num is None:
        args.num = 12 if args.mode == "sheet" else 1
    if args.mode == "viewer" and args.num > 1 and args.hold <= 0:
        args.hold = 4
    run_sheet(args) if args.mode == "sheet" else run_viewer(args)


if __name__ == "__main__":
    main()
