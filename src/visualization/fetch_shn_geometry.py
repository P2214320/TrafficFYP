"""Download Caltrans SHN road lines and match PeMS detectors to road segments.

The resulting SHN geometry is an official Caltrans highway display layer.  A
detector-to-line match is a metadata-based association (route, direction where
available, and absolute postmile), not a claim of survey-grade map matching.
The output retains unmatched detectors and reports matching statistics.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "src" / "client" / "public" / "pems-la"
SHN_LAYER_URL = "https://geodata.dot.ca.gov/arcgis/rest/services/chhighway/SHN_Lines/FeatureServer/0"
# Southern California / LA metropolitan freeway coverage: west, south, east, north.
DEFAULT_BBOX = (-119.20, 33.45, -117.35, 34.85)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stations-path", type=Path, default=None)
    parser.add_argument(
        "--road-input",
        type=Path,
        default=None,
        help="Use an already downloaded SHN GeoJSON instead of requesting Caltrans.",
    )
    parser.add_argument("--road-output", type=Path, default=None)
    parser.add_argument("--segments-output", type=Path, default=None)
    parser.add_argument("--mapping-output", type=Path, default=None)
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        default=DEFAULT_BBOX,
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser.parse_args()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def request_json(url: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(f"Caltrans ArcGIS error: {payload['error']}")
    return payload


def fetch_geojson(bbox: Iterable[float], timeout: float) -> dict[str, Any]:
    west, south, east, north = bbox
    query_url = f"{SHN_LAYER_URL}/query"
    common = {
        "where": "1=1",
        "geometry": f"{west},{south},{east},{north}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "returnGeometry": "true",
        "outSR": 4326,
        "f": "geojson",
        "resultRecordCount": 2000,
    }
    features: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = request_json(query_url, {**common, "resultOffset": offset}, timeout)
        page_features = page.get("features", [])
        features.extend(page_features)
        if not page.get("exceededTransferLimit") or not page_features:
            break
        offset += len(page_features)
    if not features:
        raise RuntimeError("Caltrans query returned no SHN features for the requested bounding box")
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "source": SHN_LAYER_URL,
            "bbox_wgs84": [west, south, east, north],
            "feature_count": len(features),
        },
    }


def normalise_text(value: Any) -> str:
    return "" if value is None else str(value).strip().upper()


def field_value(properties: dict[str, Any], candidates: tuple[str, ...]) -> Any:
    lookup = {key.lower(): value for key, value in properties.items()}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def route_value(properties: dict[str, Any]) -> str:
    raw = field_value(properties, ("Route", "RouteNum", "RouteNumber", "RteNum", "Rte"))
    value = normalise_text(raw)
    if value.endswith(".0"):
        value = value[:-2]
    return value.removeprefix("I-").removeprefix("SR-").removeprefix("US-")


def direction_value(properties: dict[str, Any]) -> str:
    value = normalise_text(field_value(properties, ("Direction", "Dir", "DirCode", "DirectionCode")))
    return value[:1] if value[:1] in {"N", "S", "E", "W"} else ""


def numeric_value(properties: dict[str, Any], candidates: tuple[str, ...]) -> float | None:
    value = field_value(properties, candidates)
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def postmile_interval(properties: dict[str, Any]) -> tuple[float, float] | None:
    # Current Caltrans SHN Lines publishes these as bPM/ePM.  Longer aliases
    # retain compatibility with alternate SHN exports.
    begin = numeric_value(properties, ("bPM", "BegPM", "BeginPM", "BeginPostmile", "PMBegin", "StartPM"))
    end = numeric_value(properties, ("ePM", "EndPM", "EndingPM", "EndPostmile", "PMEnd", "EndPMile"))
    if begin is None or end is None:
        return None
    return min(begin, end), max(begin, end)


def match_detectors(
    roads: dict[str, Any], stations: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], Counter[str]]:
    road_records = []
    for index, feature in enumerate(roads["features"]):
        properties = feature.get("properties", {})
        interval = postmile_interval(properties)
        road_records.append(
            {
                "feature": feature,
                "index": index,
                "route": route_value(properties),
                "direction": direction_value(properties),
                "interval": interval,
            }
        )

    output_features: list[dict[str, Any]] = []
    detector_mapping: dict[str, dict[str, Any]] = {}
    stats: Counter[str] = Counter()
    for station in stations.get("features", []):
        station_properties = station.get("properties", {})
        station_id = str(station_properties["station_id"])
        freeway = normalise_text(station_properties.get("freeway"))
        direction = normalise_text(station_properties.get("direction"))[:1]
        abs_pm = float(station_properties["abs_pm"])
        route_candidates = [record for record in road_records if record["route"] == freeway]
        directional_candidates = [
            record for record in route_candidates if not record["direction"] or record["direction"] == direction
        ]
        interval_candidates = [
            record
            for record in directional_candidates
            if record["interval"] is not None and record["interval"][0] <= abs_pm <= record["interval"][1]
        ]
        match = interval_candidates[0] if interval_candidates else None
        if match is None:
            status = "unmatched"
            geometry = station["geometry"]
            stats[status] += 1
            shn_properties: dict[str, Any] = {}
        else:
            status = "matched"
            geometry = match["feature"]["geometry"]
            stats[status] += 1
            shn_properties = {
                "shn_feature_index": match["index"],
                "shn_object_id": match["feature"].get("properties", {}).get("OBJECTID"),
                "shn_postmile_start": match["interval"][0],
                "shn_postmile_end": match["interval"][1],
            }
        detector_mapping[station_id] = {
            "match_status": status,
            "shn_feature_index": shn_properties.get("shn_feature_index"),
            "shn_object_id": shn_properties.get("shn_object_id"),
        }
        output_features.append(
            {
                "type": "Feature",
                "properties": {
                    "station_id": station_id,
                    "freeway": freeway,
                    "direction": direction,
                    "abs_pm": abs_pm,
                    "match_status": status,
                    **shn_properties,
                },
                "geometry": geometry,
            }
        )
    return (
        {"type": "FeatureCollection", "features": output_features},
        {
            "schema_version": 1,
            "description": "PeMS detector to Caltrans SHN feature mapping; no road geometry is duplicated.",
            "stations": detector_mapping,
        },
        stats,
    )


def main() -> None:
    args = parse_args()
    if args.timeout <= 0:
        raise ValueError("timeout must be positive")
    output_dir = args.output_dir
    road_output = args.road_output or output_dir / "road-network.geojson"
    stations_path = args.stations_path or output_dir / "stations.geojson"
    segments_output = args.segments_output or output_dir / "detector-segments.geojson"
    mapping_output = args.mapping_output or output_dir / "detector-road-map.json"

    if args.road_input is not None:
        if not args.road_input.is_file():
            raise FileNotFoundError(f"Road GeoJSON not found: {args.road_input}")
        roads = json.loads(args.road_input.read_text(encoding="utf-8"))
        if roads.get("type") != "FeatureCollection" or not isinstance(roads.get("features"), list):
            raise ValueError("road-input must be a GeoJSON FeatureCollection")
        if args.road_input.resolve() != road_output.resolve():
            write_json(road_output, roads)
        print(f"Used {len(roads['features'])} existing SHN road features from {args.road_input}")
    else:
        roads = fetch_geojson(args.bbox, args.timeout)
        write_json(road_output, roads)
        print(f"Downloaded {len(roads['features'])} SHN road features to {road_output}")

    if not stations_path.is_file():
        print(f"Station file not found; skipped detector matching: {stations_path}")
        return
    stations = json.loads(stations_path.read_text(encoding="utf-8"))
    segments, mapping, stats = match_detectors(roads, stations)
    write_json(segments_output, segments)
    write_json(mapping_output, mapping)
    print(
        f"Matched detector segments to {segments_output}: "
        f"matched={stats['matched']}, unmatched={stats['unmatched']}"
    )
    print(f"Wrote lightweight detector-road mapping to {mapping_output}")


if __name__ == "__main__":
    main()
