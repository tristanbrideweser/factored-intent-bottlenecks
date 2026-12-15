import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ilr_env.expert import PHASE_INDEX, Phase
from ilr_env.intents import CUBE_RGBA, ZONE_RGBA
from ilr_env.layout import LayoutConfig

CONFIG = LayoutConfig()
PANEL = 512
VIEWS = {"perspective": 0, "top": 1, "front": 2}
DPI = 300
PAD = 0.03
TABLE = "#f3ece1"
GOOD_PATH = "#222222"
BAD_PATH = "#c2412d"
MODEL_PATH = "#111111"
SWITCHED_PATH = "#2f6fde"
LIFTED = 0.035


def plot_xy(xy) -> tuple:
    xy = np.asarray(xy)
    return -xy[..., 1], xy[..., 0]


def square(ax, xy, half, yaw_deg, face, edge=None, width=0.0, style="-", alpha=1.0, z=2):
    x, y = plot_xy(xy)
    ax.add_patch(Rectangle((x - half, y - half), 2 * half, 2 * half, angle=yaw_deg, rotation_point="center",
                           facecolor=face, edgecolor=edge or "none", linewidth=width, linestyle=style,
                           alpha=alpha, zorder=z))


def scene_axes(layout: dict, outline: dict[int, str] | None = None):
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    (x0, x1), (y0, y1) = CONFIG.x_range, CONFIG.y_range
    ax.add_patch(Rectangle((-y1 - PAD, x0 - PAD), y1 - y0 + 2 * PAD, x1 - x0 + 2 * PAD, facecolor=TABLE, zorder=0))
    for j, xy in enumerate(layout["zone_xy"]):
        style = (outline or {}).get(j)
        square(ax, xy, CONFIG.zone_half_size, 0, ZONE_RGBA[j][:3], edge="black" if style else None,
               width=1.6 if style else 0, style=style or "-", z=1)
    for i, (xy, yaw) in enumerate(zip(layout["cube_xy"], layout["cube_yaw"])):
        square(ax, xy, CONFIG.cube_half_size, np.degrees(yaw), CUBE_RGBA[i][:3], edge="#333333", width=0.6, z=3)
    ax.set_xlim(-y1 - PAD, -y0 + PAD)
    ax.set_ylim(x0 - PAD, x1 + PAD)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def draw_path(ax, path, color, width=1.8, style="-", start=True):
    x, y = plot_xy(path)
    ax.plot(x, y, color=color, linewidth=width, linestyle=style, solid_capstyle="round", zorder=4)
    if start:
        ax.plot(x[0], y[0], marker="o", markersize=5, color=color, zorder=5)


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.02, transparent=False, facecolor="white")
    plt.close(fig)


def demo_keyframes(phases: list[int]) -> dict[str, int]:
    phases = np.asarray(phases)
    first = lambda phase: int(np.argmax(phases == PHASE_INDEX[phase]))
    carry = np.flatnonzero(phases == PHASE_INDEX[Phase.CARRY])
    return {"start": 0, "grasp": first(Phase.LIFT), "carry": int(carry[len(carry) // 2]),
            "place": first(Phase.RETREAT), "end": len(phases)}


def model_keyframes(model: dict) -> dict[str, int]:
    cube = np.asarray(model["cube"])
    last = len(cube) - 1
    lifted = np.flatnonzero(cube[:, 2] > LIFTED)
    grasp = int(lifted[0]) if len(lifted) else last // 3
    settled = model["settled_step"] if model["settled_step"] is not None else last
    frames = {"start": 0, "grasp": grasp}
    if model["switch_step"] is not None:
        frames["switch"] = model["switch_step"]
        frames["after_switch"] = min(model["switch_step"] + 40, last)
    else:
        frames["carry"] = (grasp + settled) // 2
    frames["place"] = min(settled + 25, last)
    frames["end"] = last
    return frames


def save_frames(video: Path, frames: dict[str, int], out: Path, prefix: str, views: list[str]) -> None:
    reader = imageio.get_reader(video)
    count = reader.count_frames()
    for name, index in frames.items():
        frame = reader.get_data(min(index, count - 1))[-PANEL:]
        for view in views:
            column = VIEWS[view] * PANEL
            imageio.imwrite(out / f"{prefix}_sim_{name}_{view}.png", frame[:, column:column + PANEL])
    reader.close()


def main():
    parser = argparse.ArgumentParser(description="Text-free figures (path plots and simulator frames) from a demo_ui run.")
    parser.add_argument("run", type=Path, help="a run folder written by training.demo_ui")
    parser.add_argument("--out", type=Path, default=None, help="default: <run>/figures")
    parser.add_argument("--views", nargs="+", choices=list(VIEWS), default=list(VIEWS))
    parser.add_argument("--no-demo-frames", action="store_true", help="skip the simulator frames of the demos")
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    trace = summary["trace"]
    out = args.out or args.run / "figures"
    out.mkdir(parents=True, exist_ok=True)

    for k, demo in enumerate(trace["demos"]):
        fig, ax = scene_axes(demo["layout"])
        draw_path(ax, demo["path"], GOOD_PATH if demo["good"] else BAD_PATH)
        save(fig, out / f"demo_{k + 1}_paths.png")
        if not args.no_demo_frames:
            save_frames(args.run / f"demo_{k + 1}.mp4", demo_keyframes(demo["phases"]), out, f"demo_{k + 1}", args.views)

    model = trace["model"]
    switch = trace["switch_zone"]
    outline = {trace["target_zone"]: "--", switch: "-"} if switch is not None else None
    fig, ax = scene_axes(model["layout"], outline)
    path = np.asarray(model["path"])
    if model["switch_step"] is not None:
        cut = model["switch_step"]
        draw_path(ax, path[: cut + 1], MODEL_PATH)
        draw_path(ax, path[cut:], SWITCHED_PATH, start=False)
        x, y = plot_xy(path[cut])
        ax.plot(x, y, marker="o", markersize=6, markerfacecolor="white", markeredgecolor=SWITCHED_PATH,
                markeredgewidth=1.8, zorder=5)
    else:
        draw_path(ax, path, MODEL_PATH)
    save(fig, out / "model_paths.png")
    save_frames(args.run / "model_rollout.mp4", model_keyframes(model), out, "model", args.views)
    print(f"wrote {len(list(out.glob('*.png')))} images to {out}")


if __name__ == "__main__":
    main()
