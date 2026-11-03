from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ilr_env.intents import CUBE_NAMES, NUM_CUBES, NUM_ZONES, ZONE_NAMES

from .data import ACTION_DIM, CUBE_DIM, DEMO_TOKENS, ROBOT_DIM, SCENE_DIM, TOKEN_DIM, ZONE_DIM

INTENT_SIZES = {"source": NUM_CUBES, "destination": NUM_ZONES}
STYLES = ("speed", "jerk")
BLOCKS = (*INTENT_SIZES, *STYLES)
VALUE_NAMES = {"source": CUBE_NAMES, "destination": ZONE_NAMES}
EPS = 1e-8


@dataclass(frozen=True)
class ModelConfig:
    width: int = 128
    heads: int = 4
    encoder_layers: int = 3
    policy_layers: int = 3
    history: int = 1
    chunk: int = 16
    execute: int = 8
    style_dim: int = 2
    gumbel_tau: float = 1.0
    consensus_power: float = 4.0


def transformer(config: ModelConfig, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(config.width, config.heads, 4 * config.width, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(config.width), enable_nested_tensor=False)


def small_mlp(inputs: int, outputs: int, hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class IntentDecoder(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.residual = small_mlp(size, size)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, block: torch.Tensor) -> torch.Tensor:
        return block + self.residual(block)


class Encoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embed = nn.Linear(TOKEN_DIM, config.width)
        self.summary = nn.Parameter(torch.zeros(1, 1, config.width))
        self.position = nn.Parameter(torch.zeros(1, DEMO_TOKENS + 1, config.width))
        self.transformer = transformer(config, config.encoder_layers)
        self.intent = nn.ModuleDict({name: nn.Linear(config.width, n) for name, n in INTENT_SIZES.items()})
        self.style = nn.ModuleDict({name: nn.Linear(config.width, config.style_dim) for name in STYLES})
        self.confidence = nn.ModuleDict({name: nn.Linear(config.width, 1) for name in INTENT_SIZES})
        nn.init.normal_(self.summary, std=0.02)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, tokens: torch.Tensor) -> tuple[dict, dict, dict]:
        summary = self.summary.expand(len(tokens), -1, -1)
        x = self.transformer(torch.cat([summary, self.embed(tokens)], dim=1) + self.position)[:, 0]
        return ({name: head(x) for name, head in self.intent.items()},
                {name: head(x) for name, head in self.style.items()},
                {name: torch.sigmoid(head(x)).squeeze(-1) for name, head in self.confidence.items()})


@dataclass
class Encoded:
    codes: dict[str, torch.Tensor]
    style: dict[str, torch.Tensor]
    decoded: dict[str, torch.Tensor]
    confidence: dict[str, torch.Tensor]
    relevance: torch.Tensor
    agreement: dict[str, torch.Tensor]
    consensus: dict[str, torch.Tensor]
    trust: dict[str, torch.Tensor]


@dataclass
class Context:
    blocks: dict[str, torch.Tensor]
    totals: dict[str, torch.Tensor]

    def repeat(self, times: int) -> "Context":
        return Context({k: v.repeat_interleave(times, dim=0) for k, v in self.blocks.items()},
                       {k: v.repeat_interleave(times, dim=0) for k, v in self.totals.items()})


def compute_trust(probabilities: dict[str, torch.Tensor], confidence: dict[str, torch.Tensor],
                  relevance: torch.Tensor, power: float) -> tuple[dict, dict, dict]:
    trust, agreement, consensus = {}, {}, {}
    for factor, p in probabilities.items():
        votes = (relevance * confidence[factor]).unsqueeze(-1)
        view = (votes * p).sum(dim=1).clamp_min(EPS) ** power
        view = view / view.sum(dim=-1, keepdim=True)
        agreement[factor] = (p * view.unsqueeze(1)).sum(dim=-1)
        trust[factor] = agreement[factor] * confidence[factor] * relevance
        consensus[factor] = view
    return trust, agreement, consensus


def combine(weight: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight = weight.unsqueeze(-1)
    total = weight.sum(dim=1)
    return (weight * values).sum(dim=1) / total.clamp_min(EPS), total.squeeze(-1) / weight.shape[1]


class Policy(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        sizes = {**INTENT_SIZES, **{name: config.style_dim for name in STYLES}}
        self.block = nn.ModuleDict({name: nn.Linear(n + 1, config.width) for name, n in sizes.items()})
        self.picked_cube = nn.Linear(CUBE_DIM, config.width)
        self.picked_zone = nn.Linear(ZONE_DIM, config.width)
        self.cube = nn.Linear(CUBE_DIM, config.width)
        self.zone = nn.Linear(ZONE_DIM, config.width)
        self.robot = nn.Linear(ROBOT_DIM, config.width)
        count = len(BLOCKS) + 2 + NUM_CUBES + NUM_ZONES + config.history
        self.position = nn.Parameter(torch.zeros(1, count, config.width))
        self.transformer = transformer(config, config.policy_layers)
        self.chunk = config.chunk
        self.head = nn.Linear(config.width, config.chunk * ACTION_DIM)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(count), persistent=False)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, context: Context, robot: torch.Tensor, cubes: torch.Tensor, zones: torch.Tensor,
                picked: dict[str, torch.Tensor]) -> torch.Tensor:
        rows = torch.arange(len(cubes), device=cubes.device)
        blocks = [self.block[name](torch.cat([context.blocks[name], context.totals[name][:, None]], dim=-1))
                  for name in BLOCKS]
        targets = [self.picked_cube(cubes[rows, picked["source"]]), self.picked_zone(zones[rows, picked["destination"]])]
        tokens = torch.cat([torch.stack(blocks + targets, dim=1), self.cube(cubes), self.zone(zones),
                            self.robot(robot)], dim=1)
        out = self.head(self.transformer(tokens + self.position, mask=self.mask, is_causal=True)[:, -1])
        return out.unflatten(-1, (self.chunk, ACTION_DIM))


class FactoredPolicy(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.decoders = nn.ModuleDict({
            **{name: IntentDecoder(n) for name, n in INTENT_SIZES.items()},
            **{name: small_mlp(config.style_dim, 1) for name in STYLES},
        })
        self.relevance = small_mlp(SCENE_DIM, 1)
        self.policy = Policy(config)

    def encode(self, tokens: torch.Tensor, scenes: torch.Tensor, scene: torch.Tensor) -> Encoded:
        shape = tokens.shape[:2]
        logits, style, confidence = self.encoder(tokens.flatten(0, 1))
        logits = {name: value.unflatten(0, shape) for name, value in logits.items()}
        style = {name: value.unflatten(0, shape) for name, value in style.items()}
        confidence = {name: value.unflatten(0, shape) for name, value in confidence.items()}

        if self.training:
            codes = {name: F.gumbel_softmax(value, tau=self.config.gumbel_tau, hard=True)
                     for name, value in logits.items()}
        else:
            codes = {name: F.one_hot(value.argmax(-1), value.shape[-1]).float() for name, value in logits.items()}
        decoded = {name: self.decoders[name](value.log_softmax(-1)) for name, value in logits.items()}
        decoded.update({name: self.decoders[name](style[name]).squeeze(-1) for name in STYLES})

        gap = (scenes - scene[:, None]).abs()
        relevance = torch.sigmoid(self.relevance(gap)).squeeze(-1)
        probabilities = {name: decoded[name].softmax(-1) for name in INTENT_SIZES}
        trust, agreement, consensus = compute_trust(probabilities, confidence, relevance, self.config.consensus_power)
        return Encoded(codes, style, decoded, confidence, relevance, agreement, consensus, trust)

    def context(self, encoded: Encoded) -> Context:
        blocks, totals = {}, {}
        for name in INTENT_SIZES:
            blocks[name], totals[name] = combine(encoded.trust[name], encoded.codes[name])
        overall = torch.stack([encoded.trust[name] for name in INTENT_SIZES]).mean(dim=0)
        for name in STYLES:
            block, totals[name] = combine(overall, encoded.style[name])
            blocks[name] = block.detach()
        return Context(blocks, totals)

    def read_block(self, factor: str, block: torch.Tensor) -> torch.Tensor:
        return self.decoders[factor](block.clamp_min(EPS).log())

    def code_for(self, factor: str, value: int) -> torch.Tensor:
        codes = torch.eye(INTENT_SIZES[factor], device=self.relevance[0].weight.device)
        return codes[self.read_block(factor, codes).softmax(-1)[:, value].argmax()]

    def picked(self, context: Context) -> dict[str, torch.Tensor]:
        return {name: self.read_block(name, context.blocks[name]).argmax(-1) for name in INTENT_SIZES}

    def act(self, context: Context, robot: torch.Tensor, cubes: torch.Tensor, zones: torch.Tensor) -> torch.Tensor:
        return self.policy(context, robot, cubes, zones, self.picked(context))

    def overwrite(self, context: Context, factor: str, value: int) -> Context:
        return Context({**context.blocks, factor: self.code_for(factor, value).expand_as(context.blocks[factor])},
                       context.totals)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[Encoded, Context, torch.Tensor]:
        encoded = self.encode(batch["context_tokens"], batch["context_scene"], batch["scene"])
        context = self.context(encoded)
        shape = batch["action"].shape[:2]
        predicted = self.act(context.repeat(shape[1]), batch["robot"].flatten(0, 1),
                             batch["cubes"].flatten(0, 1), batch["zones"].flatten(0, 1))
        return encoded, context, predicted.unflatten(0, shape)


def stated_reasons(encoded: Encoded, low: float = 0.5) -> list[str]:
    reasons = []
    for k in range(encoded.relevance.shape[1]):
        if encoded.relevance[0, k] < low:
            reasons.append(f"demo {k + 1}: ignored, it comes from a different scene")
            continue
        parts = []
        for factor, names in VALUE_NAMES.items():
            own = names[int(encoded.decoded[factor][0, k].argmax())]
            agreed = names[int(encoded.consensus[factor][0].argmax())]
            if own != agreed:
                parts.append(f"ignored its {factor}: it says {own}, the others say {agreed}")
            elif encoded.agreement[factor][0, k] < low:
                parts.append(f"down-weighted its {factor}: the context is split on it")
            elif encoded.confidence[factor][0, k] < low:
                parts.append(f"down-weighted its {factor}: execution unclear")
        reasons.append(f"demo {k + 1}: " + ("; ".join(parts) or "trusted"))
    return reasons


def load_model(checkpoint: dict[str, Any]) -> FactoredPolicy:
    model = FactoredPolicy(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    return model
