"""Chronological, observation-masked PeMS windows and train-only sparse graphs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from src.dataset import _read_pems_wide_and_metadata

DAY = 288
WEEK = 7 * DAY
CADENCE = "5min"


def select_corridor(wide: pd.DataFrame, meta: pd.DataFrame, limit: int | None,
                    freeway: str | None = None, direction: str | None = None):
    """A contiguous same-freeway/direction pilot, rather than lowest numeric IDs."""
    if limit is None and freeway is None and direction is None:
        return wide, meta
    if limit is not None and limit < 2:
        raise ValueError("station limit must be at least 2")
    candidates = meta.dropna(subset=["freeway", "dir", "abs_pm"]).copy()
    if freeway is not None:
        candidates = candidates[candidates.freeway.astype(str) == freeway]
    if direction is not None:
        candidates = candidates[candidates.dir.astype(str).str.upper() == direction.upper()]
    groups = list(candidates.groupby(["freeway", "dir"], sort=True))
    if not groups:
        raise ValueError("no usable corridor metadata")
    _, corridor = max(groups, key=lambda pair: len(pair[1]))
    corridor = corridor.sort_values("abs_pm", kind="stable")
    if limit is not None:
        if len(corridor) < limit:
            raise ValueError(f"largest matching corridor has only {len(corridor)} stations")
        corridor = corridor.iloc[:limit]
    return wide.loc[:, corridor.index], corridor


def geographic_neighbors(meta: pd.DataFrame, k: int) -> np.ndarray:
    """Same route/direction by absolute postmile. Self plus up to k-1 neighbors.

    Unknown graph entries stay absent (-1); no artificial geographic fallback.
    This is a road-aware approximation, not a verified road topology.
    """
    if k < 1:
        raise ValueError("k must be positive")
    n = len(meta)
    graph = np.full((n, min(k, n)), -1, dtype=np.int64)
    freeway = meta.freeway.astype(str).to_numpy()
    direction = meta.dir.astype(str).to_numpy()
    pm = pd.to_numeric(meta.abs_pm, errors="coerce").to_numpy()
    for i in range(n):
        graph[i, 0] = i
        if not np.isfinite(pm[i]):
            continue
        candidates = np.flatnonzero((freeway == freeway[i]) &
                                    (direction == direction[i]) &
                                    np.isfinite(pm))
        candidates = candidates[candidates != i]
        ordered = candidates[np.argsort(abs(pm[candidates] - pm[i]), kind="stable")]
        selected = ordered[:graph.shape[1] - 1]
        graph[i, 1:1 + len(selected)] = selected
    return graph


def semantic_neighbors(train: np.ndarray, k: int, max_rows: int = 2048) -> np.ndarray:
    """Train-only residual correlation graph (lightweight alternative to DTW).

    Subtract the daily lag where available to reduce common periodic signal.
    At most max_rows training observations are used; never use val/test data.
    """
    if k < 1 or len(train) < 2:
        raise ValueError("invalid semantic graph inputs")
    work = train[DAY:] - train[:-DAY] if len(train) > DAY + 1 else train
    if len(work) > max_rows:
        work = work[np.linspace(0, len(work) - 1, max_rows, dtype=int)]
    work = work.astype(np.float32, copy=True)
    work -= work.mean(axis=0, keepdims=True)
    work /= np.maximum(np.linalg.norm(work, axis=0, keepdims=True), 1e-6)
    similarity = work.T @ work
    np.fill_diagonal(similarity, -np.inf)
    n = train.shape[1]
    width = min(k, n)
    graph = np.full((n, width), -1, dtype=np.int64)
    graph[:, 0] = np.arange(n)
    if width > 1:
        graph[:, 1:] = np.argsort(-similarity, axis=1, kind="stable")[:, :width - 1]
    return graph


def causal_fill(raw: np.ndarray, train_mean: np.ndarray) -> np.ndarray:
    """Only past observed data; no bidirectional interpolation."""
    filled = pd.DataFrame(raw).ffill().to_numpy(dtype=np.float32)
    return np.where(np.isfinite(filled), filled, train_mean[None, :]).astype(np.float32)


def calendar_codes(index: pd.DatetimeIndex) -> np.ndarray:
    return (index.dayofweek.to_numpy() * DAY + index.hour.to_numpy() * 12 +
            index.minute.to_numpy() // 5).astype(np.int64)


def calendar_profile(raw_train: np.ndarray, codes: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Weekday/time-slot means using observed TRAIN values only."""
    n = raw_train.shape[1]
    totals = np.zeros((WEEK, n), dtype=np.float64)
    counts = np.zeros((WEEK, n), dtype=np.int32)
    for i in range(len(raw_train)):
        observed = np.isfinite(raw_train[i])
        totals[codes[i]] += np.where(observed, raw_train[i], 0)
        counts[codes[i]] += observed
    result = np.broadcast_to(fallback, totals.shape).copy()
    np.divide(totals, counts, out=result, where=counts > 0)
    return result.astype(np.float32)


class TrafficWindows(Dataset):
    """A forecast origin t uses only observations strictly before t.

    Validation/test origins can use earlier history from the preceding split.
    Targets must lie entirely inside the designated chronological target split.
    """
    def __init__(self, values, observed, codes, profile, start, end,
                 input_steps=288, horizon=144, stride=12):
        if not (0 < input_steps and 0 < horizon <= DAY and stride > 0):
            raise ValueError("require positive history/stride and 1..288 horizon steps")
        self.values, self.observed, self.codes, self.profile = values, observed, codes, profile
        self.input_steps, self.horizon = input_steps, horizon
        self.origins = np.arange(max(start, input_steps, DAY), end - horizon + 1,
                                 stride, dtype=np.int64)
        if self.origins.size == 0:
            raise ValueError("split contains no complete forecast windows")

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        t = int(self.origins[index])
        past = slice(t - self.input_steps, t)
        future = slice(t, t + self.horizon)
        yesterday = slice(t - DAY, t - DAY + self.horizon)
        yday = self.values[yesterday]
        profile = self.profile[self.codes[future]]
        return {
            "x": np.stack((self.values[past], self.observed[past].astype(np.float32)), axis=-1),
            "past_codes": self.codes[past],
            "future_codes": self.codes[future],
            "y": self.values[future],
            "mask": self.observed[future],
            "seasonal": yday,
            "historical": profile,
            "origin": t,
        }


@dataclass
class DataBundle:
    train: TrafficWindows
    val: TrafficWindows
    test: TrafficWindows
    stations: list[str]
    timestamps: pd.DatetimeIndex
    mean: np.ndarray
    std: np.ndarray
    geo: np.ndarray
    sem: np.ndarray
    split: tuple[int, int]
    observation_rates: tuple[float, float, float]


def prepare_frame(wide, meta, *, input_steps=288, horizon=144, stride=12,
                  train_ratio=.65, val_ratio=.15, k=8,
                  station_limit=None, freeway=None, direction=None):
    """Reusable preprocessing (also exercised by synthetic unit tests)."""
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 - train_ratio):
        raise ValueError("invalid split ratios")
    wide, meta = select_corridor(wide, meta, station_limit, freeway, direction)
    if wide.index.has_duplicates:
        raise ValueError("duplicate timestamps in wide frame")
    if not wide.index.equals(wide.index.floor(CADENCE)):
        raise ValueError("timestamps are not aligned to 5 minutes")
    grid = pd.date_range(wide.index.min(), wide.index.max(), freq=CADENCE)
    wide = wide.reindex(grid)
    raw = wide.to_numpy(dtype=np.float32, copy=True)
    raw[(raw < 0) | ~np.isfinite(raw)] = np.nan
    a = int(len(raw) * train_ratio)
    b = int(len(raw) * (train_ratio + val_ratio))
    if a <= DAY or b <= a or len(raw) <= b:
        raise ValueError("need enough chronological data for yesterday baseline and splits")
    # Drop stations with no observations in the training data only.
    valid = np.isfinite(raw[:a]).any(axis=0)
    if not valid.any():
        raise ValueError("no observed training stations")
    wide = wide.loc[:, valid]
    meta = meta.loc[wide.columns]
    raw = raw[:, valid]
    observed = np.isfinite(raw)
    mean = np.nanmean(raw[:a], axis=0, dtype=np.float64).astype(np.float32)
    std = np.nanstd(raw[:a], axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std > 1e-6, std, 1.).astype(np.float32)
    filled = causal_fill(raw, mean)
    values = ((filled - mean) / std).astype(np.float32)
    codes = calendar_codes(grid)
    profile = (calendar_profile(raw[:a], codes[:a], mean) - mean) / std
    geo = geographic_neighbors(meta, k)
    sem = semantic_neighbors(values[:a], k)
    windows = [TrafficWindows(values, observed, codes, profile, lo, hi,
                              input_steps, horizon, stride)
               for lo, hi in ((0, a), (a, b), (b, len(raw)))]
    rates = tuple(float(observed[lo:hi].mean())
                  for lo, hi in ((0, a), (a, b), (b, len(raw))))
    return DataBundle(*windows, list(map(str, wide.columns)), grid, mean, std,
                      geo, sem, (a, b), rates)


def load_bundle(path: str | Path, **kwargs):
    wide, meta = _read_pems_wide_and_metadata(Path(path), chunksize=500_000)
    return prepare_frame(wide, meta, **kwargs)
