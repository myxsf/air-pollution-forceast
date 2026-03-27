---
name: air-pollution-forecast
description: Air pollution (PM2.5) forecasting workflow using LSTM/BiLSTM with embedding + temporal attention, plus weighted ensemble fusion. Use when extracting or running the core pipeline for station+satellite alignment, dataset splitting, feature engineering, model training, inference, and ensemble prediction for air-quality datasets.
---

# Air Pollution Forecast Skill

Use this skill to build or run the minimal, working PM2.5 forecasting pipeline:
1) Align station + satellite data
2) Split by year into train/val/test
3) Build features + sequences
4) Train LSTM (Embedding + BiLSTM + Temporal Attention)
5) Infer predictions
6) Ensemble fusion

## Environment

- Python 3.10+ recommended
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start (CLI)

1) Align station + satellite data:

```bash
python scripts/align_satellite.py \
  --station-path /path/to/station_data/format_data \
  --satellite-path /path/to/satellite_pm25 \
  --out-dir /path/to/align_data
```

2) Split aligned data by year:

```bash
python scripts/split_by_year.py \
  --align-dir /path/to/align_data \
  --out-dir /path/to/exp_data \
  --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15
```

3) Train LSTM (Embedding + BiLSTM + Attention):

```bash
python scripts/train_lstm.py \
  --base-dir /path/to/exp_data \
  --out-dir /path/to/run_outputs \
  --epochs 80 --seq-len 7 --batch-size 64
```

4) Inference:

```bash
python scripts/infer_lstm.py \
  --base-dir /path/to/exp_data \
  --split test \
  --model-path /path/to/run_outputs/best_model.pt \
  --pipeline-path /path/to/run_outputs/pipeline.pkl \
  --out-dir /path/to/run_outputs
```

5) Ensemble fusion (weighted average):

```bash
python scripts/ensemble_weighted.py \
  --model Embedding:/path/to/model1.csv:0.8 \
  --model LSTM2:/path/to/model2.csv:0.2 \
  --out-csv /path/to/ensemble/test_predictions_ensemble.csv
```

## One-shot run (results only, no training)

Run data processing + inference and keep only final outputs (predictions + plots):

```bash
python scripts/run_only_results.py \
  --station-path /path/to/station_data \
  --satellite-path /path/to/satellite_data \  # supports .csv or .nc
  --geojson /path/to/region.geojson \
  --years 2018 \
  --station-city 乌鲁木齐 \
  --results-dir /path/to/results
```

Optional (if you want 高德 reverse-geocoding for `city` / `district` / `street`):

```bash
python scripts/run_only_results.py \
  --station-path /path/to/station_data \
  --satellite-path /path/to/satellite_data \
  --geojson /path/to/region.geojson \
  --years 2018 \
  --station-city 乌鲁木齐 \
  --use-gaode \
  --results-dir /path/to/results
```

By default, the skill uses the bundled model:

- `assets/model/best_model.pt`
- `assets/model/pipeline.pkl`

Override with `--model-path` and `--pipeline-path` if needed.

## API keys (optional)

This skill avoids external APIs by default. If you want AMap (高德) or Mapbox features:

- Copy `assets/config/api_keys.example.json` to `assets/config/api_keys.json`
- Fill in:
  - `AMAP_API_KEY` (for 高德逆地理筛选)
  - `MAPBOX_ACCESS_TOKEN` (for Mapbox visualizations)

You can also set `AMAP_API_KEY` as an environment variable.
## Regional prediction from national data

- Provide **raw station CSVs** and **raw satellite CSVs** (with `lat`/`lon`) plus a region GeoJSON.
- The pipeline will:
  1) Filter station/satellite by GeoJSON
  2) Align station + satellite
  3) Split into train/val/test
  4) Run inference using your trained model + pipeline
- Keep scripts in the skill folder; only outputs go to `--results-dir`.

## Scripts

- `scripts/align_satellite.py`: nearest-neighbor alignment from satellite grids to station points.
- `scripts/split_by_year.py`: split aligned data into train/val/test per year.
- `scripts/feature_engineering.py`: preprocessing, scaling, categorical mapping, time features, sequence creation.
- `scripts/model_embedding.py`: Embedding + BiLSTM + Temporal Attention model.
- `scripts/train_lstm.py`: training loop with weighted high-PM2.5 loss and optional quantile loss.
- `scripts/infer_lstm.py`: inference + metrics + plots + full CSV outputs.
- `scripts/ensemble_weighted.py`: weighted ensemble fusion with plots.
- `scripts/run_only_results.py`: full pipeline with auto-cleanup, keeps only results.
- `scripts/filter_by_geojson.py`: filter station/satellite CSVs by region boundary.
- `scripts/nc_to_csv_geojson.py`: convert satellite .nc to CSV, optional region filter.
- `scripts/normalize_station_csv.py`: normalize station CSV columns (strip, rename, fill missing fields, optional AMap).
- `scripts/gaode_api.py`: optional AMap-based station filtering (requires API key).
- `scripts/normalize_station_csv.py`: normalize station CSV columns (strip, rename, fill missing fields).

## Assets

- `assets/model/best_model.pt`
- `assets/model/pipeline.pkl`
- `assets/config/api_keys.example.json`

## References

- `references/data-schema.md`: required/optional columns and naming notes.
- `references/pipeline.md`: end-to-end artifact flow and inputs/outputs.
