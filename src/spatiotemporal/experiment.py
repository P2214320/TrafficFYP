"""Train/evaluate a reproducible isolated traffic experiment.

Run from repo root: python -m src.spatiotemporal.experiment --help
Never overwrites an existing run or the older model/frontend files.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import load_bundle
from .models import ModelConfig, build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def model_prediction(model, batch):
    return model(batch["x"], batch["past_codes"], batch["seasonal"])


def weighted_loss(pred, y, mask, std):
    """Masked MAE in original units, rescaled by a fixed training-derived mean.

    Same relative station weighting as reported MAE, unlike normalized MSE.
    """
    error = (pred - y).abs() * (std / std.mean())
    count = mask.sum()
    return (error * mask).sum() / count.clamp_min(1)


class Scores:
    """Accumulate observed-target original-unit errors by forecast step."""
    def __init__(self, horizon):
        self.abs = np.zeros(horizon, dtype=np.float64)
        self.sq = np.zeros(horizon, dtype=np.float64)
        self.count = np.zeros(horizon, dtype=np.int64)

    def add(self, pred, y, mask, std):
        err = ((pred - y) * std).double()
        self.abs += (err.abs() * mask).sum((0, 2)).cpu().numpy()
        self.sq += (err.square() * mask).sum((0, 2)).cpu().numpy()
        self.count += mask.sum((0, 2)).cpu().numpy()

    def summary(self):
        def metrics(a, s, c):
            return {"mae": float(a/c) if c else None,
                    "rmse": float(np.sqrt(s/c)) if c else None,
                    "observations": int(c)}
        result = metrics(self.abs.sum(), self.sq.sum(), self.count.sum())
        result["horizons"] = {}
        for step in sorted(set([3, 6, 12, 36, 72, len(self.abs)])):
            if step <= len(self.abs):
                # Both at exact step and averaged from issue time to that step.
                result["horizons"][str(step * 5) + "min"] = {
                    "exact": metrics(self.abs[step-1], self.sq[step-1], self.count[step-1]),
                    "cumulative": metrics(self.abs[:step].sum(), self.sq[:step].sum(),
                                          self.count[:step].sum())
                }
        return result


@torch.no_grad()
def evaluate(model, loader, device, std, horizon, baselines=False):
    model.eval()
    scores = {"model": Scores(horizon)}
    if baselines:
        scores.update({name: Scores(horizon) for name in
                       ("seasonal_naive", "persistence", "historical_average")})
    for batch in loader:
        batch = move(batch, device)
        preds = {"model": model_prediction(model, batch)}
        if baselines:
            preds.update({"seasonal_naive": batch["seasonal"],
                          "persistence": batch["x"][:, -1:, :, 0].expand_as(batch["y"]),
                          "historical_average": batch["historical"]})
        for name, pred in preds.items():
            scores[name].add(pred, batch["y"], batch["mask"], std)
    out = {name: score.summary() for name, score in scores.items()}
    if not out["model"]["observations"]:
        raise ValueError("evaluation split has no observed targets")
    return out


def train_one(model, data, *, device, batch_size, epochs, patience, lr, seed,
              run_dir, horizon, max_batches=None):
    """Validation-only checkpointing; held-out test is evaluated once after selection."""
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(data.train, batch_size=batch_size, shuffle=True, generator=generator)
    val = DataLoader(data.val, batch_size=batch_size, shuffle=False)
    test = DataLoader(data.test, batch_size=batch_size, shuffle=False)
    std = torch.as_tensor(data.std, device=device).view(1, 1, -1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                         factor=.5, patience=3)
    best = float("inf")
    stale = 0
    history = []
    checkpoint = run_dir / "best.pt"
    # Epoch zero is valid for residual learners: exactly the seasonal baseline.
    # Preserve it if learned residuals never improve on the validation metric.
    for epoch in range(epochs + 1):
        start = time.monotonic()
        loss_sum, observed_count = 0., 0
        if epoch:
            model.train()
            for i, batch in enumerate(train):
                if max_batches is not None and i >= max_batches:
                    break
                batch = move(batch, device)
                count = int(batch["mask"].sum().item())
                if not count:
                    continue
                optimizer.zero_grad(set_to_none=True)
                pred = model_prediction(model, batch)
                loss = weighted_loss(pred, batch["y"], batch["mask"], std)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                loss_sum += loss.item() * count
                observed_count += count
            if not observed_count:
                raise ValueError("training produced no observed targets")
        validation = evaluate(model, val, device, std, horizon, baselines=True)
        val_mae = validation["model"]["mae"]
        if epoch:
            scheduler.step(val_mae)
        record = {"epoch": epoch,
                  "train_weighted_mae": loss_sum / observed_count if observed_count else None,
                  "validation": validation,
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  "elapsed_seconds": time.monotonic() - start}
        history.append(record)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"epoch={epoch:03d} val_mae={val_mae:.4f} "
              f"seasonal_mae={validation['seasonal_naive']['mae']:.4f}", flush=True)
        if val_mae < best:
            best, stale = val_mae, 0
            torch.save({"model_state_dict": model.state_dict(),
                        "config": asdict(model.config), "station_ids": data.stations,
                        "mean": data.mean.tolist(), "std": data.std.tolist(),
                        "geo": data.geo.tolist(), "sem": data.sem.tolist(),
                        "best_epoch": epoch, "val_mae": best}, checkpoint)
        else:
            stale += 1
            if stale >= patience:
                break
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    metrics = evaluate(model, test, device, std, horizon, baselines=True)
    metrics["best_epoch"] = payload["best_epoch"]
    metrics["best_val_mae"] = best
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/data_processed/pems_la.csv"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--architecture", choices=["pdformer_lite", "sparse_gnn", "patch_time_only", "legacy_transformer"],
                        default="pdformer_lite")
    parser.add_argument("--history", type=int, default=288)
    parser.add_argument("--horizon", type=int, default=144)
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--patch", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--node-chunk", type=int, default=128)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--station-limit", type=int, default=32,
                        help="Contiguous corridor; use 0 for all stations")
    parser.add_argument("--freeway", default=None)
    parser.add_argument("--direction", default=None)
    parser.add_argument("--train-ratio", type=float, default=.65)
    parser.add_argument("--val-ratio", type=float, default=.15)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--direct", action="store_true",
                        help="Direct forecast instead of learned seasonal residual")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Development smoke-test cap; never report as full experiment")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if Path(args.run_name).name != args.run_name or args.run_name in (".", "..", ""):
        raise ValueError("run-name must be a simple directory name")
    if args.station_limit < 0 or min(args.epochs, args.batch_size, args.patience) <= 0:
        raise ValueError("invalid training settings")
    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("max-batches must be positive")
    cfg = ModelConfig(architecture=args.architecture, history=args.history,
                      horizon=args.horizon, patch=args.patch, hidden=args.hidden,
                      heads=args.heads, layers=args.layers, node_chunk=args.node_chunk,
                      residual=not args.direct)
    cfg.validate()
    seed_everything(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    run_dir = Path("experiments/spatiotemporal") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    data = load_bundle(args.data, input_steps=args.history, horizon=args.horizon,
                       stride=args.stride, train_ratio=args.train_ratio,
                       val_ratio=args.val_ratio, k=args.k, station_limit=args.station_limit or None,
                       freeway=args.freeway, direction=args.direction)
    a, b = data.split
    digest = hashlib.sha256()
    for array in (data.train.values, data.train.observed, data.train.codes, data.mean, data.std):
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    digest.update(json.dumps(data.stations).encode("utf-8"))
    info = {"data_fingerprint": digest.hexdigest(),
            "args": vars(args) | {"data": str(args.data)}, "model": asdict(cfg),
            "station_ids": data.stations, "station_count": len(data.stations),
            "windows": [len(data.train), len(data.val), len(data.test)],
            "origin_policy": "targets contained in split; history strictly earlier",
            "target_ranges": [[str(data.timestamps[0]), str(data.timestamps[a-1])],
                              [str(data.timestamps[a]), str(data.timestamps[b-1])],
                              [str(data.timestamps[b]), str(data.timestamps[-1])]],
            "observed_target_fraction_by_partition": data.observation_rates,
            "development_only": args.max_batches is not None,
            "evaluation_protocol": "observed-only original-unit MAE/RMSE, validation MAE selection"}
    (run_dir / "config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"device={device} stations={len(data.stations)} windows={info['windows']}", flush=True)
    model = build_model(cfg, data.geo, data.sem).to(device)
    results = train_one(model, data, device=device, batch_size=args.batch_size,
                        epochs=args.epochs, patience=args.patience, lr=args.lr, seed=args.seed,
                        run_dir=run_dir, horizon=args.horizon, max_batches=args.max_batches)
    results["development_only"] = args.max_batches is not None
    (run_dir / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
