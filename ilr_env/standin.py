"""A small stand-in for the policy, used only to try the causal test on a learned model.

There is no encoder or trust step here: the intent blocks are given directly as
one-hot inputs, in place of the source and destination blocks a real context
would give. The network sees the measured poses and those blocks, and outputs an
end-effector target and a gripper command. It answered one question before the
full model was built: can a policy trained on state-only demos be steered by its
destination block? The final model is in training/model.py and runs the same test
through `ContextPolicy` in training/evaluate.py.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .expert import GRIPPER_CLOSED, GRIPPER_OPEN
from .frames import BaseFrameObs, obs_to_base
from .intents import NUM_CUBES, NUM_ZONES

POSITION_SCALE = 10.0  # 1 network unit = 10 cm
GRIPPER_WIDTH_SCALE = 10.0
LOOKAHEAD = 10  # steps: the position target is the commanded position this far ahead
HISTORY_STRIDE = 5  # steps between history frames (0.1 s at 50 Hz)
FRAME_DIM = 3 + 1 + 1 + 4 * 3 + 4 + 4 * 2  # tcp xyz, tcp yaw, gripper width, cubes, cube yaws, zones
BLOCK_DIM = NUM_CUBES + NUM_ZONES


def frame_features(base: BaseFrameObs) -> np.ndarray:
    """(N, FRAME_DIM) features: positions relative to the gripper, which makes the
    small differences that matter for grasping easy to see."""
    tcp = base.tcp_pos
    cubes = (base.cube_pos - tcp[:, None]).reshape(len(tcp), -1)
    zones = (base.zone_pos - tcp[:, None, :2]).reshape(len(tcp), -1)
    return np.concatenate([
        tcp * POSITION_SCALE,
        base.tcp_yaw[:, None],
        base.gripper_width[:, None] * GRIPPER_WIDTH_SCALE,
        cubes * POSITION_SCALE,
        base.cube_yaw,
        zones * POSITION_SCALE,
    ], axis=1).astype(np.float32)


def block_features(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """(N, BLOCK_DIM) one-hot intent blocks."""
    return np.concatenate([np.eye(NUM_CUBES, dtype=np.float32)[source],
                           np.eye(NUM_ZONES, dtype=np.float32)[destination]], axis=1)


def history_frames(frames: np.ndarray, history: int) -> np.ndarray:
    """(N, history * FRAME_DIM): each row with the frames before it, newest last.
    Rows before the start repeat the first frame."""
    index = np.arange(len(frames))
    picks = [np.maximum(index - HISTORY_STRIDE * k, 0) for k in reversed(range(history))]
    return np.concatenate([frames[p] for p in picks], axis=1)


class StandinNet(nn.Module):
    """Frames and intent blocks in; position offset, yaw and gripper out (5 numbers)."""

    def __init__(self, history: int, width: int = 512):
        super().__init__()
        self.history = history
        self.net = nn.Sequential(
            nn.Linear(history * FRAME_DIM + BLOCK_DIM, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, 5),
        )

    def forward(self, frames: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([frames, blocks], dim=-1))


class StandinPolicy:
    """Runs a trained `StandinNet` as an `intervention.Policy`."""

    def __init__(self, net: StandinNet):
        self.net = net.eval()
        self.window = HISTORY_STRIDE * (net.history - 1) + 1

    @classmethod
    def load(cls, path: Path) -> "StandinPolicy":
        checkpoint = torch.load(path, map_location="cpu")
        net = StandinNet(checkpoint["history"], checkpoint["width"])
        net.load_state_dict(checkpoint["state_dict"])
        return cls(net)

    def reset(self) -> None:
        self.frames: deque[np.ndarray] = deque(maxlen=self.window)

    @torch.no_grad()
    def act(self, obs: np.ndarray, latent: dict[str, int]) -> tuple[np.ndarray, float, float]:
        base = obs_to_base(obs)
        self.frames.append(frame_features(base)[0])
        recent = list(self.frames)
        picks = [recent[max(len(recent) - 1 - HISTORY_STRIDE * k, 0)] for k in reversed(range(self.net.history))]
        blocks = block_features(np.array([latent["source"]]), np.array([latent["destination"]]))
        output = self.net(torch.from_numpy(np.concatenate(picks)[None]), torch.from_numpy(blocks))[0].numpy()
        position = base.tcp_pos[0] + output[:3] / POSITION_SCALE
        return position, float(output[3]), GRIPPER_OPEN if output[4] > 0 else GRIPPER_CLOSED
