"""Trains the stand-in policy (ilr_env/standin.py) on state-only demos by behavior cloning.

    python scripts/collect.py --name standin --noisy 0
    python scripts/train_standin.py outputs/datasets/standin --history 1 --name h1
    python scripts/train_standin.py outputs/datasets/standin --history 8 --name h8
    python scripts/intervention_check.py --policy outputs/standin/h8.pt

Each row's target is the commanded action: position `LOOKAHEAD` steps ahead as an
offset from the measured gripper, plus yaw and gripper now. Several dataset
directories can be given. Only demos from the train split are used.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ilr_env.dataset import destination_per_step, iter_demos
from ilr_env.frames import obs_to_base
from ilr_env.standin import LOOKAHEAD, POSITION_SCALE, StandinNet, block_features, frame_features, history_frames

REPO = Path(__file__).resolve().parents[1]


def demo_rows(meta, arrays, history: int, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(frames, blocks, targets) for one demo, every `stride`-th step."""
    base = obs_to_base(arrays["obs"][:-1])
    frames = history_frames(frame_features(base), history)
    action = arrays["action"]
    ahead = action[np.minimum(np.arange(len(action)) + LOOKAHEAD, len(action) - 1), :3]
    targets = np.concatenate([(ahead - base.tcp_pos) * POSITION_SCALE, -action[:, [5]], action[:, [6]]], axis=1)
    n = len(action)
    blocks = block_features(np.full(n, meta.source), destination_per_step(meta))
    return frames[::stride], blocks[::stride], targets[::stride].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--name", required=True, help="checkpoint name; written to outputs/standin/<name>.pt")
    parser.add_argument("--history", type=int, default=1, help="observation frames the policy sees (1 = none)")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--stride", type=int, default=2, help="use every N-th step")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rows = [demo_rows(meta, arrays, args.history, args.stride)
            for path in args.datasets for meta, arrays in iter_demos(path, split="train")]
    frames, blocks, targets = (torch.from_numpy(np.concatenate(part)) for part in zip(*rows))
    print(f"{len(rows)} demos, {len(frames)} rows, {frames.shape[1]} frame features")

    net = StandinNet(args.history, args.width)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    batches = args.epochs * (len(frames) // args.batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, batches)
    loss_fn = nn.SmoothL1Loss(beta=0.1)
    for epoch in range(args.epochs):
        order, total = torch.randperm(len(frames)), 0.0
        for start in range(0, len(frames) - args.batch + 1, args.batch):
            pick = order[start : start + args.batch]
            loss = loss_fn(net(frames[pick], blocks[pick]), targets[pick])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch}: loss {total / (len(frames) // args.batch):.5f}", flush=True)

    out = REPO / "outputs" / "standin" / f"{args.name}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "history": args.history, "width": args.width}, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
