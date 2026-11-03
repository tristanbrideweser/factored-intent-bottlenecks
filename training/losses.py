from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data import POSITION_SCALE
from .model import INTENT_SIZES, STYLES, Encoded

CLAMP = 1e-6


@dataclass(frozen=True)
class LossWeights:
    intent: float = 1.0
    style: float = 0.2
    trust: float = 1.0


def bc_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    motion = F.l1_loss(predicted[..., :4], target[..., :4])
    gripper = F.binary_cross_entropy_with_logits(predicted[..., 4], (target[..., 4] > 0).float())
    return motion + 0.1 * gripper


def intent_loss(encoded: Encoded, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return sum(F.cross_entropy(encoded.decoded[name].flatten(0, 1), batch[name].flatten()) for name in INTENT_SIZES)


def style_loss(encoded: Encoded, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    mask = batch["style_mask"]
    return sum(((encoded.decoded[name] - batch[name]).abs() * mask).sum() / mask.sum().clamp_min(1) for name in STYLES)


def trust_target(batch: dict[str, torch.Tensor], factor: str) -> torch.Tensor:
    agrees = (batch[factor] == batch[f"target_{factor}"][:, None]).float()
    return agrees * batch["same_scene"] * batch["quality"]


def trust_loss(encoded: Encoded, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    loss = F.binary_cross_entropy(encoded.relevance.clamp(CLAMP, 1 - CLAMP), batch["same_scene"])
    for name in INTENT_SIZES:
        loss = loss + F.binary_cross_entropy(encoded.confidence[name].clamp(CLAMP, 1 - CLAMP), batch["quality"])
        loss = loss + F.binary_cross_entropy(encoded.trust[name].clamp(CLAMP, 1 - CLAMP), trust_target(batch, name))
    return loss


def total_loss(encoded: Encoded, predicted: torch.Tensor, batch: dict[str, torch.Tensor],
               weights: LossWeights) -> tuple[torch.Tensor, dict[str, float]]:
    parts = {"bc": bc_loss(predicted, batch["action"]), "intent": intent_loss(encoded, batch),
             "style": style_loss(encoded, batch), "trust": trust_loss(encoded, batch)}
    total = parts["bc"] + weights.intent * parts["intent"] + weights.style * parts["style"] + weights.trust * parts["trust"]
    return total, {name: float(value.detach()) for name, value in parts.items()}


def position_error_cm(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (predicted[..., :3] - target[..., :3]).norm(dim=-1) / POSITION_SCALE * 100
