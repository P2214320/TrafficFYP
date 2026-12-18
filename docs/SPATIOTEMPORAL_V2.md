# TrafficFYP: genuinely spatio-temporal experiment track

## Motivation

The existing full-network 65/15/20 experiment (1,913 stations) reported seasonal
naive MAE/RMSE 31.171948/68.426591, time-only Transformer 32.908688/70.738382,
and gated KNN 32.014950/71.247406. See experiments/ablation_log.md. Those
results motivate, but do not prove, the benefits of better spatial modeling.
They are preserved; the website still reports the existing experiment.

This branch adds a separate experimental track, not replacement production
weights. No new real PeMS scores should be claimed until the full experiments
have finished. Earlier scores cannot be compared directly to the new protocol
because its missing-value and forecast-origin policies are different.

## Architecture

- **pdformer_lite**: original, lightweight **PDFormer-inspired** architecture,
  preserving the station axis. A train-only semantic correlation graph and a
  same-freeway/direction postmile graph define sparse neighborhoods; dynamic
  geographic and semantic attention weight those neighbors per station/time.
  Geographic keys/values incorporate a learned representation of the last
  four 5-minute readings at each patch endpoint (lag-aware feature proxy).
  Patch-level temporal attention learns history. A shared per-station head
  predicts all requested future steps; the default learns corrections to
  yesterday's flow. The epoch-zero checkpoint matches seasonal naive.
- **legacy_transformer**: wraps the existing time-only Transformer (128 hidden,
  8 heads, 3 layers), retrained under the new observation mask and chronological
  protocol. This compares the actual old architecture rather than stale scores.
- **patch_time_only**: same patching, embeddings and forecast head, without
  explicit spatial attention; isolates the spatial module on the SAME data.
- **sparse_gnn**: sparse mean aggregation over geographic and semantic graphs
  with dilated temporal convolution. A proper graph-temporal comparator,
  inspired by Graph WaveNet but not its exact published implementation.

The adaptation intentionally replaces PDFormer's DTW/KShape pattern bank and
dense graph masks with train-only residual correlations and sparse candidate
lists. It does not reproduce PDFormer exactly, and the lag features do not
measure physical travel time. Geographic adjacency is a metadata proxy, not
a verified directed road network. Graph WaveNet's official adaptive adjacency
is not reproduced either. Cite the papers and describe these differences.

Reference implementations:
- PDFormer (AAAI 2023): https://github.com/BUAABIGSCity/PDFormer ;
  https://arxiv.org/abs/2301.07945
- Graph WaveNet (IJCAI 2019): https://arxiv.org/abs/1906.00121
- STAEformer (CIKM 2023): https://github.com/XDZhelheim/STAEformer

For a faithful external benchmark, use the official PDFormer repository in a
separate Python environment and follow its README for PeMS04 downloads and
`python run_model.py --task traffic_state_pred --model PDFormer --dataset PeMS04 --config_file PeMS04`.
Its paper uses 12 input and 12 output steps for the PeMS benchmarks; this is a
different task from our 288/144 custom PeMS LA configuration. Do not call the
lightweight adaptation an exact replication of the paper.

## Data and evaluation

- 5-minute grid explicitly restored; never use a missing row as a time step.
- Split chronologically (65/15/20 by default). Test targets are strictly held
  out. At an origin, only earlier observations are used as history; validation
  and test can use earlier observed history across a split boundary.
- Training-only mean/std, historical weekday/5-minute profile and semantic
  graph; causal forward fill; original target observation mask. Unobserved
  targets are not treated as real ground truth for training or evaluation.
- Pilot chooses a consecutive same-freeway/direction station corridor, sorted
  by postmile, rather than the first numeric station IDs. Full graph may have
  disconnected or isolated nodes; self is retained, never fictitious links.
- All models and seasonal-naive, last-value persistence, historical average
  baselines use identical observed test targets. Train with scaled raw-unit
  masked MAE; choose checkpoint using validation raw MAE only, score test
  once. Record exact-step and cumulative MAE/RMSE at 15/30/60/180/360 minutes
  and the requested horizon. Preserve epoch zero for the residual models.
- Existing CSV reader collapses duplicate raw station/timestamp rows; further
  raw-data duplicate/DST audit is recommended. Missingness proportions are
  recorded. Forward-filled inputs are still proxies for missing measurements.

## Runbook (from the repository root)

Use Python 3.10+ with NumPy, pandas and PyTorch 2.4+ (your project's PyTorch
environment can be reused), GPU optional. No separate LibCity dependencies
are needed for the lightweight models. The private/local data CSV remains
at the existing path; no need to upload it.

Synthetic tests:

```powershell
python -m unittest discover -s tests -p test_spatiotemporal.py -v
```

Pilot **same 288-step history**, forecast 12 steps (1 hour), 32 contiguous
stations, stride 12, four models:

```powershell
python -m src.spatiotemporal.experiment --run-name pilot_pd_h12 --architecture pdformer_lite --horizon 12
python -m src.spatiotemporal.experiment --run-name pilot_time_h12 --architecture patch_time_only --horizon 12
python -m src.spatiotemporal.experiment --run-name pilot_gnn_h12 --architecture sparse_gnn --horizon 12
python -m src.spatiotemporal.experiment --run-name pilot_legacy_h12 --architecture legacy_transformer --horizon 12
python -m src.spatiotemporal.compare experiments/spatiotemporal/pilot_pd_h12 experiments/spatiotemporal/pilot_time_h12 experiments/spatiotemporal/pilot_gnn_h12 experiments/spatiotemporal/pilot_legacy_h12
```

A 12-hour experiment should retain the same corridor and settings (do not
choose models using test scores). Evaluate the original project goal:

```powershell
python -m src.spatiotemporal.experiment --run-name pilot_pd_h144 --architecture pdformer_lite --horizon 144
python -m src.spatiotemporal.experiment --run-name pilot_time_h144 --architecture patch_time_only --horizon 144
python -m src.spatiotemporal.experiment --run-name pilot_gnn_h144 --architecture sparse_gnn --horizon 144
python -m src.spatiotemporal.experiment --run-name pilot_legacy_h144 --architecture legacy_transformer --horizon 144
python -m src.spatiotemporal.compare experiments/spatiotemporal/pilot_pd_h144 experiments/spatiotemporal/pilot_time_h144 experiments/spatiotemporal/pilot_gnn_h144 experiments/spatiotemporal/pilot_legacy_h144
```

Test alternative horizons (36/72) separately and compare matched histories,
horizons and stations only. Use validation results to choose settings; report
held-out results transparently. Repeat with multiple seed values for robust
comparisons. To choose a specific corridor, use `--freeway 5 --direction N`.
After validation, scale up with `--station-limit 0 --batch-size 1` and
monitor memory; sparse spatial neighborhoods avoid dense N-by-N attention,
but activation memory still grows with stations, patches and neighbors.
Consider reducing hidden size or using longer patches first if memory is tight.

Each run writes config.json (including a data fingerprint and split sizes),
history.json, best.pt, and test_metrics.json in a unique directory under
experiments/spatiotemporal/. Existing runs are not overwritten. Use
`--max-batches 2` for a development smoke run only; the comparison helper
refuses those runs. `--direct` ablates the seasonal-residual shortcut.

## Deployment gate

Do not replace the current frontend's metrics/weights automatically. A full
matched validation/test comparison, per-horizon results, observed-target
coverage, and a successful test of the new checkpoint inference path are
required. Original tests and models remain available. Once a new model is
selected, export its actual forecasts using the new checkpoint format and
update the front end with corresponding metrics and protocol explicitly.
