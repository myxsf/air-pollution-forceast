# Pipeline Flow

## Step 1: Align station + satellite
- Input: station CSVs organized as `chinavis_YYYY/` folders
- Input: satellite PM2.5 CSVs organized by year
- Script: `scripts/align_satellite.py`
- Output: aligned CSVs with `satellite_pm25` and nearest neighbor metadata

## Step 2: Split into train/val/test
- Script: `scripts/split_by_year.py`
- Output layout:
  - `exp_data/train/YYYY/*.csv`
  - `exp_data/val/YYYY/*.csv`
  - `exp_data/test/YYYY/*.csv`

## Step 3: Feature engineering
- Script: `scripts/feature_engineering.py`
- Outputs (saved by `train_lstm.py`):
  - `pipeline.pkl` (scaler + categorical maps + feature list)

## Step 4: Train LSTM
- Script: `scripts/train_lstm.py`
- Outputs:
  - `best_model.pt`
  - `pipeline.pkl`

## Step 5: Inference
- Script: `scripts/infer_lstm.py`
- Output: `*_predictions_full.csv` and plots

## Step 6: Ensemble
- Script: `scripts/ensemble_weighted.py`
- Output: `test_predictions_ensemble.csv` and plots
