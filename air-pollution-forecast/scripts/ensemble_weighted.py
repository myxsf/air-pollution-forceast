# ensemble_weighted.py
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error


def parse_args():
    parser = argparse.ArgumentParser(description="Weighted ensemble for prediction CSVs")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Format: name:path:weight (repeatable)",
    )
    parser.add_argument("--out-csv", required=True, help="Output CSV path")
    parser.add_argument("--high-threshold", type=float, default=150.0)
    return parser.parse_args()


def parse_model_arg(s: str):
    parts = s.split(":")
    if len(parts) < 3:
        raise ValueError(f"Invalid --model format: {s}")
    name = parts[0]
    weight = float(parts[-1])
    path = ":".join(parts[1:-1])
    return name, path, weight


def find_true_pred_cols(df: pd.DataFrame):
    cols = list(df.columns)
    true_candidates = [c for c in cols if "true" in c.lower()]
    pred_candidates = [c for c in cols if "pred" in c.lower()]

    if not true_candidates:
        raise RuntimeError(f"No true column found. Columns: {cols}")
    if not pred_candidates:
        raise RuntimeError(f"No pred column found. Columns: {cols}")

    return true_candidates[0], pred_candidates[0]


def load_model_pred(name: str, path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"[{name}] missing file: {path}")

    df = pd.read_csv(path)
    true_col, pred_col = find_true_pred_cols(df)
    y_true = df[true_col].to_numpy(dtype=float)
    y_pred = df[pred_col].to_numpy(dtype=float)
    return df, y_true, y_pred


def plot_compare_true_pred(y_true_eval, y_pred_eval, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(y_true_eval[:500], label="True", alpha=0.7)
    plt.plot(y_pred_eval[:500], label="Predicted", alpha=0.7)
    plt.title("True vs Predicted (Ensemble, first 500 valid samples)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_residual_hist(residuals, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=50, alpha=0.7)
    plt.title("Residual Distribution (Ensemble)")
    plt.xlabel("Residual (True - Pred)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_scatter_true_pred(y_true_eval, y_pred_eval, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true_eval, y_pred_eval, s=10, alpha=0.6)
    mn = min(y_true_eval.min(), y_pred_eval.min())
    mx = max(y_true_eval.max(), y_pred_eval.max())
    plt.plot([mn, mx], [mn, mx], "r--")
    plt.xlabel("True")
    plt.ylabel("Predicted")
    plt.title("True vs Predicted Scatter (Ensemble)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    args = parse_args()

    models = [parse_model_arg(m) for m in args.model]

    base_df = None
    y_true_ref = None
    model_preds = []
    weights = []

    for name, path, w in models:
        df, y_true, y_pred = load_model_pred(name, path)

        if base_df is None:
            base_df = df.copy()
            y_true_ref = y_true
        else:
            if len(df) != len(base_df):
                raise RuntimeError(f"Model {name} has different row count.")

        model_preds.append((name, y_pred))
        weights.append(w)

    weights = np.array(weights, dtype=float)
    weights = weights / weights.sum()

    preds_stack = np.stack([p for (_, p) in model_preds], axis=0)
    y_ens = np.sum(preds_stack * weights[:, None], axis=0)

    y_true = y_true_ref
    mask_all_models = np.isfinite(preds_stack).all(axis=0)
    mask_true = np.isfinite(y_true)
    valid_mask = mask_all_models & mask_true

    if valid_mask.sum() == 0:
        raise RuntimeError("No valid samples after filtering NaN.")

    y_true_eval = y_true[valid_mask]
    y_ens_eval = y_ens[valid_mask]

    mae = mean_absolute_error(y_true_eval, y_ens_eval)
    rmse = float(np.sqrt(mean_squared_error(y_true_eval, y_ens_eval)))
    r2 = float(
        1.0 - np.sum((y_true_eval - y_ens_eval) ** 2) / np.sum((y_true_eval - y_true_eval.mean()) ** 2)
    )

    print("Ensemble metrics")
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"R2   = {r2:.4f}")

    mask_high = y_true_eval >= args.high_threshold
    if mask_high.any():
        mae_h = mean_absolute_error(y_true_eval[mask_high], y_ens_eval[mask_high])
        rmse_h = float(np.sqrt(mean_squared_error(y_true_eval[mask_high], y_ens_eval[mask_high])))
        r2_h = float(
            1.0
            - np.sum((y_true_eval[mask_high] - y_ens_eval[mask_high]) ** 2)
            / np.sum((y_true_eval[mask_high] - y_true_eval[mask_high].mean()) ** 2)
        )
        print(f"High PM2.5 (>= {args.high_threshold:.0f}): MAE={mae_h:.4f} RMSE={rmse_h:.4f} R2={r2_h:.4f}")

    out_df = base_df.copy()
    true_col, _ = find_true_pred_cols(out_df)
    out_df[true_col] = y_true
    out_df["pm25_pred_ensemble"] = y_ens

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Saved ensemble CSV: {args.out_csv}")

    out_dir = os.path.dirname(args.out_csv) or "."
    plot_compare_true_pred(y_true_eval, y_ens_eval, os.path.join(out_dir, "test_compare_true_pred.png"))
    plot_residual_hist(y_true_eval - y_ens_eval, os.path.join(out_dir, "test_residual_hist.png"))
    plot_scatter_true_pred(y_true_eval, y_ens_eval, os.path.join(out_dir, "test_scatter_true_pred.png"))
    print(f"Plots saved to {out_dir}")


if __name__ == "__main__":
    main()
