import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import EpisodeSampler, KINDS, load_demos, style_stats
from .losses import LossWeights, position_error_cm, total_loss
from .metrics import TrustReport
from .model import FactoredPolicy, ModelConfig

REPO = Path(__file__).resolve().parents[1]
VALIDATION_SEED = 1234


def to_device(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def validate(model: FactoredPolicy, sampler: EpisodeSampler, batches: int, batch_size: int, device: str,
             weights: LossWeights) -> dict[str, float]:
    model.eval()
    sampler.rng = np.random.default_rng(VALIDATION_SEED)
    report = TrustReport(model)
    losses, clean_error, bad_error = defaultdict(list), [], []
    for _ in range(batches):
        batch = to_device(sampler.sample(batch_size), device)
        encoded, context, predicted = model(batch)
        total, parts = total_loss(encoded, predicted, batch, weights)
        losses["loss"].append(float(total))
        for name, value in parts.items():
            losses[f"loss_{name}"].append(value)
        report.add(encoded, context, batch)
        has_bad = (batch["kinds"] != KINDS.index("clean")).any(dim=1)
        error = position_error_cm(predicted, batch["action"]).flatten(1).mean(dim=1)
        clean_error.append(error[~has_bad].cpu().numpy())
        bad_error.append(error[has_bad].cpu().numpy())
    model.train()
    return {**{name: float(np.mean(values)) for name, values in losses.items()}, **report.summary(),
            "position_error_cm_all_clean": float(np.concatenate(clean_error).mean()),
            "position_error_cm_with_bad": float(np.concatenate(bad_error).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="dataset directories")
    parser.add_argument("--name", required=True, help="run name; written to outputs/training/<name>")
    parser.add_argument("--context", type=int, default=4, help="demos per context (K)")
    parser.add_argument("--timesteps", type=int, default=8, help="policy steps trained per context")
    parser.add_argument("--batch", type=int, default=64, help="contexts per training step")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=500, help="steps of learning-rate warmup")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=1.0, help="gradient norm limit")
    parser.add_argument("--intent-weight", type=float, default=LossWeights.intent)
    parser.add_argument("--style-weight", type=float, default=LossWeights.style)
    parser.add_argument("--trust-weight", type=float, default=LossWeights.trust)
    parser.add_argument("--width", type=int, default=ModelConfig.width)
    parser.add_argument("--encoder-layers", type=int, default=ModelConfig.encoder_layers)
    parser.add_argument("--policy-layers", type=int, default=ModelConfig.policy_layers)
    parser.add_argument("--history", type=int, default=ModelConfig.history, help="policy history frames")
    parser.add_argument("--chunk", type=int, default=ModelConfig.chunk, help="actions predicted at once")
    parser.add_argument("--execute", type=int, default=ModelConfig.execute, help="of those, run before predicting again")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="continue from this run's last.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out = REPO / "outputs" / "training" / args.name
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f"{out} already exists; pass --resume to continue it or use another --name")
    out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    train_demos = load_demos(args.data, "train")
    val_demos = load_demos(args.data, "val")
    stats = style_stats(train_demos)
    config = ModelConfig(width=args.width, encoder_layers=args.encoder_layers, policy_layers=args.policy_layers,
                         history=args.history, chunk=args.chunk, execute=args.execute)
    sampler = EpisodeSampler(train_demos, args.context, args.timesteps, config.history, config.chunk, stats, args.seed)
    val_sampler = (EpisodeSampler(val_demos, args.context, args.timesteps, config.history, config.chunk, stats)
                   if val_demos else None)
    print(f"{len(train_demos)} train and {len(val_demos)} val demos loaded in {time.time() - start:.0f} s, "
          f"{len(sampler.targets)} target intents across {len(sampler.layouts)} layouts", flush=True)

    weights = LossWeights(args.intent_weight, args.style_weight, args.trust_weight)
    model = FactoredPolicy(config).to(args.device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters on {args.device}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / args.warmup, 0.5 * (
        1 + math.cos(math.pi * min(step / args.steps, 1.0)))))

    step, best = 0, float("inf")
    if args.resume and (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=args.device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        step, best = saved["step"], saved["best"]
        print(f"resumed from step {step}", flush=True)

    def save(name: str) -> None:
        torch.save({"model": model.state_dict(), "config": asdict(config), "style_stats": stats,
                    "context_size": args.context, "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "step": step, "best": best, "args": {k: str(v) for k, v in vars(args).items()}}, out / name)

    model.train()
    running, tick = defaultdict(float), time.time()
    while step < args.steps:
        batch = to_device(sampler.sample(args.batch), args.device)
        encoded, _, predicted = model(batch)
        loss, parts = total_loss(encoded, predicted, batch, weights)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        schedule.step()
        step += 1
        for name, value in parts.items():
            running[name] += value

        if step % 100 == 0:
            means = "  ".join(f"{name} {value / 100:.4f}" for name, value in running.items())
            print(f"step {step}: {means}  ({100 / (time.time() - tick):.1f} steps/s)", flush=True)
            running, tick = defaultdict(float), time.time()

        if step % args.eval_every == 0 or step == args.steps:
            row = {"step": step}
            if val_sampler:
                row.update(validate(model, val_sampler, args.eval_batches, args.batch, args.device, weights))
                print("  val " + "  ".join(f"{k} {row[k]:.3f}" for k in (
                    "loss_bc", "auroc_conflicting", "auroc_irrelevant", "auroc_noisy", "rejected_wrong_factor",
                    "kept_right_factor", "context_right_with_bad", "position_error_cm_with_bad")), flush=True)
                if row["loss_bc"] < best:
                    best = row["loss_bc"]
                    save("best.pt")
            save("last.pt")
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            tick = time.time()

    print(f"finished {step} steps -> {out}")


if __name__ == "__main__":
    main()
