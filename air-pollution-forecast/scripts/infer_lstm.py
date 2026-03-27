# infer_lstm.py
import argparse
import os

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from config import cfg
from feature_engineering import load_split_data_recursive, transform_with_pipeline, create_sequences, load_pipeline
from model_embedding import build_model_from_cfg


def parse_args():
    parser = argparse.ArgumentParser(description="Inference & visualization for LSTM(Embedding) PM2.5 model")
    parser.add_argument("--base-dir", required=True, help="exp_data root (train/val/test subdirs)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model-path", required=True, help="best_model.pt path")
    parser.add_argument("--pipeline-path", required=True, help="pipeline.pkl path")
    parser.add_argument("--out-dir", required=True, help="output directory")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg.base_dir = args.base_dir
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Using split: {args.split}")

    pipeline = load_pipeline(args.pipeline_path)
    print("Loaded pipeline")

    if isinstance(pipeline, dict) and "feature_columns" in pipeline:
        input_dim = len(pipeline["feature_columns"])
    else:
        input_dim = cfg.input_dim

    seq_len = pipeline.get("seq_length", cfg.seq_len)

    numeric_cols = pipeline.get("numeric_cols", [])
    cat_cols = pipeline.get("categorical_cols", [])
    cat_maps = pipeline.get("cat_maps", {})

    cfg.num_numeric = len(numeric_cols)
    cfg.categorical_cols_effective = cat_cols
    cfg.cat_cardinalities = [len(cat_maps.get(c, {})) + 1 for c in cat_cols]
    cfg.input_dim = input_dim

    model = build_model_from_cfg(cfg).to(device)

    ckpt = torch.load(args.model_path, map_location=device)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    elif "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)

    model.eval()

    raw_df = load_split_data_recursive(cfg.base_dir, args.split)
    if raw_df.empty:
        raise RuntimeError(f"No data found under {cfg.base_dir}/{args.split}")

    output_df = raw_df.copy()

    X_df, y_arr, _ = transform_with_pipeline(raw_df, pipeline, add_time_features=True)
    X_seq, y_seq = create_sequences(X_df, y_arr, seq_len)

    if X_seq.size == 0:
        raise RuntimeError("Sequence array is empty. Check seq_len and data.")

    batch_size = 256
    preds_list = []

    with torch.no_grad():
        for start in range(0, len(X_seq), batch_size):
            end = start + batch_size
            xb = torch.tensor(X_seq[start:end], dtype=torch.float32, device=device)
            pb = model(xb).detach().cpu().numpy().reshape(-1)
            preds_list.append(pb)

    y_pred_seq = np.concatenate(preds_list, axis=0)

    n_rows = len(raw_df)
    if cfg.target_col in raw_df.columns:
        pm25_true_all = raw_df[cfg.target_col].to_numpy().astype(float)
    else:
        raise RuntimeError(f"Target column {cfg.target_col} not found in raw data")

    pm25_pred_all = np.full(n_rows, np.nan, dtype=float)
    for k, pred in enumerate(y_pred_seq):
        row_idx = k + seq_len
        if row_idx < n_rows:
            pm25_pred_all[row_idx] = pred

    output_df["pm2.5_true"] = pm25_true_all
    output_df["pm2.5_pred"] = pm25_pred_all

    if "date" in output_df.columns:
        output_df["date"] = pd.to_datetime(output_df["date"], errors="coerce")
        sort_cols = ["date"]
        if "station_id" in output_df.columns:
            sort_cols.append("station_id")
        output_df = output_df.sort_values(sort_cols, kind="mergesort")
        output_df["date"] = output_df["date"].dt.strftime("%Y-%m-%d")

    valid_mask = ~np.isnan(pm25_pred_all)
    if valid_mask.sum() > 0:
        y_true_eval = pm25_true_all[valid_mask]
        y_pred_eval = pm25_pred_all[valid_mask]

        mae = float(np.mean(np.abs(y_true_eval - y_pred_eval)))
        rmse = float(np.sqrt(np.mean((y_true_eval - y_pred_eval) ** 2)))
        r2 = float(
            1.0
            - np.sum((y_true_eval - y_pred_eval) ** 2)
            / np.sum((y_true_eval - np.mean(y_true_eval)) ** 2)
        )

        print(f"Overall MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")

    out_csv_path = os.path.join(args.out_dir, f"{args.split}_predictions_full.csv")
    output_df.to_csv(out_csv_path, index=False)
    print(f"Saved full predictions: {out_csv_path}")

    if valid_mask.sum() > 0:
        plt.figure(figsize=(12, 5))
        plt.plot(y_true_eval[:500], label="True", alpha=0.7)
        plt.plot(y_pred_eval[:500], label="Predicted", alpha=0.7)
        plt.title(f"True vs Predicted ({args.split}, first 500 valid samples)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{args.split}_compare_true_pred.png"))
        plt.close()

        residuals = y_true_eval - y_pred_eval
        plt.figure(figsize=(8, 5))
        plt.hist(residuals, bins=50, alpha=0.7)
        plt.title(f"Residual Distribution ({args.split})")
        plt.xlabel("Residual (True - Pred)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{args.split}_residual_hist.png"))
        plt.close()

        plt.figure(figsize=(6, 6))
        plt.scatter(y_true_eval, y_pred_eval, s=10, alpha=0.6)
        mn = min(y_true_eval.min(), y_pred_eval.min())
        mx = max(y_true_eval.max(), y_pred_eval.max())
        plt.plot([mn, mx], [mn, mx], "r--")
        plt.xlabel("True")
        plt.ylabel("Predicted")
        plt.title(f"True vs Predicted Scatter ({args.split})")
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, f"{args.split}_scatter_true_pred.png"))
        plt.close()

        print(f"Visualization saved to {args.out_dir}")


if __name__ == "__main__":
    main()
