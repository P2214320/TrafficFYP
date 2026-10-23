"""Export a static PeMS LA forecast snapshot for the Vue demonstration client.

This script never trains or modifies a checkpoint.  It restores the protected
time-only Transformer, runs one fixed test window, and writes the small static
files consumed by the front end.  ``--station-limit`` limits *exported* stations
only: the model still receives all 1,913 inputs, as required by its checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from ..dataset import load_pems_datasets
    from ..model import build_traffic_transformer
    from ..train import DEFAULT_DATA_PATH, PROTECTED_TIME_ONLY_PATH, resolve_device
except ImportError:  # Supports `python src/visualization/export_frontend_snapshot.py`.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dataset import load_pems_datasets
    from model import build_traffic_transformer
    from train import DEFAULT_DATA_PATH, PROTECTED_TIME_ONLY_PATH, resolve_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "src" / "client" / "public" / "pems-la"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=PROTECTED_TIME_ONLY_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--station-limit",
        type=int,
        default=None,
        help="Export only the first N station IDs for smoke testing; model inference remains full-width.",
    )
    parser.add_argument(
        "--window-index",
        type=int,
        default=-1,
        help="Fixed test-window index; -1 selects the final available test window.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help="Validation share used by the main 70/10/20 split (default: 0.10).",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    return parser.parse_args()


def resolve_window_index(index: int, length: int) -> int:
    if index < 0:
        index += length
    if index < 0 or index >= length:
        raise IndexError(f"window-index {index} is outside the test dataset of length {length}")
    return index


def as_json_values(values: np.ndarray) -> list[float]:
    """Round frontend display values while emitting standards-compliant JSON."""
    rounded = np.round(np.asarray(values, dtype=np.float64), 3)
    if not np.isfinite(rounded).all():
        raise ValueError("Snapshot contains non-finite flow values")
    return rounded.tolist()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )


def with_display_coordinates(metadata: object) -> object:
    """Fill the rare missing PeMS coordinates for map display without altering model data.

    Two District 7 records have blank latitude/longitude in both the PeMS metadata
    and processed CSV.  Their chart data remains untouched; only their map marker
    receives the nearest valid detector coordinate on the same freeway, labelled
    ``nearest_freeway_detector`` for transparent frontend display.
    """
    display_metadata = metadata.copy()
    display_metadata["coordinate_source"] = "PeMS metadata"
    missing = display_metadata["latitude"].isna() | display_metadata["longitude"].isna()
    for station_id, row in display_metadata.loc[missing].iterrows():
        candidates = display_metadata.loc[
            (display_metadata["freeway"] == row["freeway"])
            & display_metadata["latitude"].notna()
            & display_metadata["longitude"].notna()
        ]
        if candidates.empty:
            raise ValueError(f"No valid map coordinate is available for station {station_id}")
        nearest_id = (candidates["abs_pm"] - row["abs_pm"]).abs().idxmin()
        display_metadata.loc[station_id, ["latitude", "longitude"]] = display_metadata.loc[
            nearest_id, ["latitude", "longitude"]
        ]
        display_metadata.loc[station_id, "coordinate_source"] = "nearest_freeway_detector"
    return display_metadata


def load_model_and_data(args: argparse.Namespace) -> tuple[torch.nn.Module, object, dict[str, Any], torch.device]:
    if args.station_limit is not None and args.station_limit <= 0:
        raise ValueError("station-limit must be positive when provided")
    if not 0.0 < args.val_ratio < 0.80:
        raise ValueError("val-ratio must lie between 0 and 0.80")

    device = resolve_device(args.device)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model_config = checkpoint["model_config"]
    data_config = checkpoint.get("data_config", {})
    spatial_mode = model_config.get("spatial_mode", "none")
    knn_k = data_config.get("knn_k") if spatial_mode != "none" else None
    datasets = load_pems_datasets(
        args.data_path,
        station_limit=data_config.get("station_limit"),
        knn_k=knn_k,
        val_ratio=args.val_ratio,
    )
    if len(datasets.station_ids) != model_config["num_stations"]:
        raise ValueError("Dataset station count does not match the checkpoint")

    adjacency = datasets.normalized_adjacency
    model = build_traffic_transformer(
        **model_config,
        neighbor_indices=datasets.neighbor_indices,
        adjacency_indices=adjacency[0] if adjacency is not None else None,
        adjacency_values=adjacency[1] if adjacency is not None else None,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, datasets, checkpoint, device


def main() -> None:
    args = parse_args()
    model, datasets, checkpoint, device = load_model_and_data(args)
    test_dataset = datasets.test
    window_index = resolve_window_index(args.window_index, len(test_dataset))
    features, targets, past_time, future_time = test_dataset[window_index]

    with torch.inference_mode():
        prediction = model(
            torch.from_numpy(features).unsqueeze(0).to(device),
            torch.from_numpy(past_time).unsqueeze(0).to(device),
            torch.from_numpy(future_time).unsqueeze(0).to(device),
        ).squeeze(0).cpu().numpy()

    mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["scaler_std"], dtype=np.float32)
    history_flow = features * std + mean
    actual_flow = targets * std + mean
    prediction_flow = prediction * std + mean
    seasonal_baseline = features[: targets.shape[0]] * std + mean

    start = window_index * test_dataset.stride
    split = start + test_dataset.input_steps
    end = split + test_dataset.forecast_steps
    history_timestamps = datasets.test_timestamps[start:split]
    forecast_timestamps = datasets.test_timestamps[split:end]
    display_metadata = with_display_coordinates(datasets.station_metadata)
    station_ids = list(datasets.station_ids)
    if args.station_limit is not None:
        station_ids = station_ids[: args.station_limit]
    positions_by_id = {station_id: position for position, station_id in enumerate(datasets.station_ids)}
    export_positions = [positions_by_id[station_id] for station_id in station_ids]
    export_history_flow = history_flow[:, export_positions]

    output_dir = args.output_dir
    forecasts_dir = output_dir / "forecasts"
    forecasts_dir.mkdir(parents=True, exist_ok=True)

    station_features: list[dict[str, Any]] = []
    for station_id in station_ids:
        position = positions_by_id[station_id]
        metadata = display_metadata.loc[station_id]
        properties = {
            "station_id": station_id,
            "freeway": str(metadata["freeway"]),
            "direction": str(metadata["dir"]),
            "abs_pm": round(float(metadata["abs_pm"]), 3),
            "latitude": round(float(metadata["latitude"]), 6),
            "longitude": round(float(metadata["longitude"]), 6),
            "coordinate_source": str(metadata["coordinate_source"]),
            "history_mean_flow": round(float(history_flow[:, position].mean()), 3),
            "history_peak_flow": round(float(history_flow[:, position].max()), 3),
        }
        station_features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": {
                    "type": "Point",
                    "coordinates": [properties["longitude"], properties["latitude"]],
                },
            }
        )
        write_json(
            forecasts_dir / f"{station_id}.json",
            {
                "station_id": station_id,
                "history": as_json_values(history_flow[:, position]),
                "transformer_prediction": as_json_values(prediction_flow[:, position]),
                "actual": as_json_values(actual_flow[:, position]),
                "seasonal_baseline": as_json_values(seasonal_baseline[:, position]),
            },
        )

    write_json(
        output_dir / "stations.geojson",
        {"type": "FeatureCollection", "features": station_features},
    )
    # Loaded only after a visitor opens the historical-flow map mode.  It is
    # observed input context, not a model prediction and does not retrain the
    # checkpoint in any way.
    write_json(
        output_dir / "historical-flow-frames.json",
        {
            "schema_version": 1,
            "station_ids": station_ids,
            "timestamps": [timestamp.isoformat() for timestamp in history_timestamps],
            "flows": [as_json_values(export_history_flow[step]) for step in range(export_history_flow.shape[0])],
            "color_scale": {
                "p05": round(float(np.quantile(export_history_flow, 0.05)), 3),
                "p95": round(float(np.quantile(export_history_flow, 0.95)), 3),
            },
            "unit": "vehicles per 5 minutes",
            "description": "Observed 24-hour input context for the fixed offline test window; this is not a forecast.",
        },
    )
    write_json(
        output_dir / "metrics.json",
        {
            "model": "Simplified Transformer with seasonal residual and time features",
            "test_mae": 30.29,
            "test_rmse": 68.90,
            "station_count": 1913,
            "forecast_steps": int(test_dataset.forecast_steps),
            "forecast_horizon_hours": 12,
            "cadence_minutes": 5,
            "evaluation_scope": "Reported final main-model test result (70/10/20 split).",
        },
    )
    write_json(
        output_dir / "forecast-manifest.json",
        {
            "schema_version": 1,
            "snapshot_type": "offline_test_window",
            "checkpoint": str(args.model_path.relative_to(PROJECT_ROOT)),
            "window_index": window_index,
            "station_ids": station_ids,
            "exported_station_count": len(station_ids),
            "model_station_count": len(datasets.station_ids),
            "history_timestamps": [timestamp.isoformat() for timestamp in history_timestamps],
            "forecast_timestamps": [timestamp.isoformat() for timestamp in forecast_timestamps],
            "forecast_start": forecast_timestamps[0].isoformat(),
            "data_source": {
                "traffic_observations": "Caltrans PeMS LA District 7 station 5-minute data",
                "prediction": "models/best_model_time_only.pth; no retraining performed",
                "baseline": "24-hour aligned seasonal baseline from the input window",
            },
        },
    )

    print(f"Exported {len(station_ids)} of {len(datasets.station_ids)} stations to {output_dir}")
    print(f"Forecast start: {forecast_timestamps[0].isoformat()} | window index: {window_index}")


if __name__ == "__main__":
    main()
