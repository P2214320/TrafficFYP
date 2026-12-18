"""Compare only genuinely matching completed experiments."""
import argparse
import json
from pathlib import Path


def compare(paths):
    rows = []
    reference = None
    for path in paths:
        path = Path(path)
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((path / "test_metrics.json").read_text(encoding="utf-8"))
        if config.get("development_only") or metrics.get("development_only"):
            raise ValueError(f"smoke run cannot be reported: {path}")
        settings = {"data": config["data_fingerprint"], "stations": config["station_ids"],
                    "ranges": config["target_ranges"], "windows": config["windows"],
                    "protocol": config["evaluation_protocol"],
                    **{k: config["args"][k] for k in ("history", "horizon", "stride",
                                                      "train_ratio", "val_ratio")}}
        if reference is None:
            reference = settings
            for key in ("seasonal_naive", "persistence", "historical_average"):
                m = metrics[key]
                rows.append((key, m["mae"], m["rmse"], m["observations"]))
        elif settings != reference:
            raise ValueError(f"incomparable dataset or forecast settings: {path}")
        m = metrics["model"]
        rows.append((path.name, m["mae"], m["rmse"], m["observations"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print("| Experiment | MAE | RMSE | Observed targets |")
    print("|---|---:|---:|---:|")
    for name, mae, rmse, count in compare(args.runs):
        print(f"| {name} | {mae:.6f} | {rmse:.6f} | {count} |")


if __name__ == "__main__":
    main()
