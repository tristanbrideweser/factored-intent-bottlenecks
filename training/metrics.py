from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from scipy.stats import rankdata

from .data import KINDS
from .model import INTENT_SIZES, STYLES, Context, Encoded, FactoredPolicy

LOW_TRUST = 0.5


def auroc(good: np.ndarray, bad: np.ndarray) -> float:
    if len(good) == 0 or len(bad) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([good, bad]))
    return float((ranks[: len(good)].sum() - len(good) * (len(good) + 1) / 2) / (len(good) * len(bad)))


def rate(values: list[np.ndarray]) -> float:
    joined = np.concatenate(values) if values else np.zeros(0)
    return float(joined.mean()) if len(joined) else float("nan")


class TrustReport:
    def __init__(self, model: FactoredPolicy):
        self.model = model
        self.trust: dict[str, list[np.ndarray]] = defaultdict(list)
        self.rates: dict[str, list[np.ndarray]] = defaultdict(list)

    def add(self, encoded: Encoded, context: Context, batch: dict[str, torch.Tensor]) -> None:
        kinds = batch["kinds"]
        lowest = torch.stack([encoded.trust[name] for name in INTENT_SIZES]).min(dim=0).values
        for index, kind in enumerate(KINDS):
            self.trust[kind].append(lowest[kinds == index].cpu().numpy())

        conflicting = kinds == KINDS.index("conflicting")
        all_right = torch.ones(len(kinds), dtype=torch.bool, device=kinds.device)
        for name in INTENT_SIZES:
            right = (encoded.decoded[name].argmax(-1) == batch[name])
            self.rates[f"decoded_{name}"].append(right.flatten().cpu().numpy())
            agrees = batch[name] == batch[f"target_{name}"][:, None]
            trusted = encoded.trust[name] >= LOW_TRUST
            self.rates["rejected_wrong_factor"].append((~trusted)[conflicting & ~agrees].cpu().numpy())
            self.rates["kept_right_factor"].append(trusted[conflicting & agrees].cpu().numpy())
            all_right &= self.model.read_block(name, context.blocks[name]).argmax(-1) == batch[f"target_{name}"]
        for name in STYLES:
            mask = batch["style_mask"] > 0
            self.rates[f"{name}_error"].append((encoded.decoded[name] - batch[name]).abs()[mask].cpu().numpy())

        has_bad = (kinds != KINDS.index("clean")).any(dim=1)
        self.rates["context_right_all_clean"].append(all_right[~has_bad].cpu().numpy())
        self.rates["context_right_with_bad"].append(all_right[has_bad].cpu().numpy())
        for name in INTENT_SIZES:
            self.rates["total_trust_all_clean"].append(context.totals[name][~has_bad].cpu().numpy())
            self.rates["total_trust_with_bad"].append(context.totals[name][has_bad].cpu().numpy())

    def summary(self) -> dict[str, float]:
        joined = {kind: np.concatenate(values) if values else np.zeros(0) for kind, values in self.trust.items()}
        result = {f"auroc_{kind}": auroc(joined["clean"], joined[kind]) for kind in KINDS[1:]}
        result.update({f"trust_{kind}": float(joined[kind].mean()) if len(joined[kind]) else float("nan") for kind in KINDS})
        result.update({name: rate(values) for name, values in self.rates.items()})
        return result
