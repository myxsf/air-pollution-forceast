# ensemble_simple.py
"""
简单多模型加权平均 Ensemble 脚本（已处理 NaN）

输出：
- 整体 MAE / RMSE / R²
- 极端污染区间 (PM2.5 >= 150) 的 MAE / RMSE / R² / n
- 融合结果 CSV：./ensemble/test_predictions_ensemble.csv
- 可视化（风格与 interface.py 一致）：
  - ./ensemble/test_compare_true_pred.png
  - ./ensemble/test_residual_hist.png
  - ./ensemble/test_scatter_true_pred.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ========= 配置：要融合哪些模型 =========
# 每个元素：("名字标签", "预测CSV路径", 融合权重)
MODEL_FILES = [
    ("Embedding", "./Embedding/checkpoints2/test_predictions_full.csv", 0.8),
    ("lstm_attn_tcn", "./lstm_attn_tcn/test_predictions_full.csv", 0.2),
]

# 融合结果保存路径
OUT_CSV = "./ensemble/test_predictions_ensemble.csv"
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

# 极端污染阈值
HIGH_PM25_THRESHOLD = 150.0

# 图输出路径（命名对齐 interface.py）
OUT_DIR = os.path.dirname(OUT_CSV) or "."
COMPARE_PNG = os.path.join(OUT_DIR, "test_compare_true_pred.png")
RESIDUAL_HIST_PNG = os.path.join(OUT_DIR, "test_residual_hist.png")
SCATTER_PNG = os.path.join(OUT_DIR, "test_scatter_true_pred.png")
# =======================================


def find_true_pred_cols(df: pd.DataFrame):
    """根据列名自动找到真值列和预测列"""
    cols = list(df.columns)

    true_candidates = [c for c in cols if "true" in c.lower()]
    pred_candidates = [c for c in cols if "pred" in c.lower()]

    if not true_candidates:
        raise RuntimeError(f"找不到真值列 (列名里包含 'true')，现有列：{cols}")
    if not pred_candidates:
        raise RuntimeError(f"找不到预测列 (列名里包含 'pred')，现有列：{cols}")

    return true_candidates[0], pred_candidates[0]


def load_model_pred(name: str, path: str):
    """读取单个模型预测 CSV"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"[{name}] 预测文件不存在: {path}")

    df = pd.read_csv(path)
    true_col, pred_col = find_true_pred_cols(df)

    print(f"[{name}] 读取 {path}")
    print(f"    使用真值列: {true_col}, 预测列: {pred_col}")
    print(f"    行数: {len(df)}")

    y_true = df[true_col].to_numpy(dtype=float)
    y_pred = df[pred_col].to_numpy(dtype=float)
    return df, y_true, y_pred, true_col, pred_col


# -------------------------
# plotting (match interface.py)
# -------------------------
def plot_compare_true_pred(y_true_eval: np.ndarray, y_pred_eval: np.ndarray, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(y_true_eval[:500], label="True", alpha=0.7)
    plt.plot(y_pred_eval[:500], label="Predicted", alpha=0.7)
    plt.title("True vs Predicted (Ensemble Test, first 500 valid samples)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"✅ saved compare plot: {out_path}")


def plot_residual_hist(residuals: np.ndarray, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=50, alpha=0.7)
    plt.title("Residual Distribution (Ensemble Test)")
    plt.xlabel("Residual (True - Pred)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"✅ saved residual hist: {out_path}")


def plot_scatter_true_pred(y_true_eval: np.ndarray, y_pred_eval: np.ndarray, out_path: str):
    """
    完全对齐 interface.py：
    - 点：s=10, alpha=0.6
    - 参考线：plt.plot([mn, mx], [mn, mx], "r--")  红色虚线
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true_eval, y_pred_eval, s=10, alpha=0.6)

    mn = min(y_true_eval.min(), y_pred_eval.min())
    mx = max(y_true_eval.max(), y_pred_eval.max())
    plt.plot([mn, mx], [mn, mx], "r--")  # ✅ 红色虚线，和 interface 一样

    plt.xlabel("True")
    plt.ylabel("Predicted")
    plt.title("True vs Predicted Scatter (Ensemble Test)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"✅ saved scatter: {out_path}")


def main():
    base_df = None
    y_true_ref = None

    model_preds = []
    weights = []

    # 1) 读取每个模型预测
    for name, path, w in MODEL_FILES:
        try:
            df, y_true, y_pred, _, _ = load_model_pred(name, path)
        except Exception as e:
            print(f"[WARN] 读取模型 {name} 失败，跳过。原因: {e}")
            continue

        if base_df is None:
            base_df = df.copy()
            y_true_ref = y_true
        else:
            if len(df) != len(base_df):
                raise RuntimeError(
                    f"模型 {name} 的行数 {len(df)} 与基准 {len(base_df)} 不一致，请检查 test 顺序是否一致。"
                )

        model_preds.append((name, y_pred))
        weights.append(w)

    if not model_preds:
        raise RuntimeError("没有任何模型成功载入，无法进行融合。")

    # 2) 归一化权重
    weights = np.array(weights, dtype=float)
    weights = weights / weights.sum()

    print("\n=== 使用的模型及归一化权重 ===")
    for (name, _), ww in zip(model_preds, weights):
        print(f"  {name:>12s}: {ww:.3f}")
    print("===========================\n")

    # 3) 计算加权平均预测（允许中间 NaN）
    preds_stack = np.stack([p for (_, p) in model_preds], axis=0)  # (M, N)
    y_ens = np.sum(preds_stack * weights[:, None], axis=0)

    # 4) 评估：只在“真值非 NaN 且所有模型预测都非 NaN”处
    y_true = y_true_ref
    if y_true is None:
        raise RuntimeError("y_true_ref is None (unexpected).")

    mask_all_models = np.isfinite(preds_stack).all(axis=0)
    mask_true = np.isfinite(y_true)
    valid_mask = mask_all_models & mask_true

    valid_count = int(valid_mask.sum())
    print(f"有效评估样本数: {valid_count} / {len(y_true)}")
    if valid_count == 0:
        raise RuntimeError("没有任何既有真值又有所有模型预测的样本，无法计算指标。")

    y_true_eval = y_true[valid_mask]
    y_ens_eval = y_ens[valid_mask]

    # 5) 整体指标
    mae = mean_absolute_error(y_true_eval, y_ens_eval)
    mse = mean_squared_error(y_true_eval, y_ens_eval)
    rmse = float(np.sqrt(mse))
    r2 = float(
        1.0
        - np.sum((y_true_eval - y_ens_eval) ** 2)
        / np.sum((y_true_eval - y_true_eval.mean()) ** 2)
    )

    print("====== Ensemble 评估结果 (Test) ======")
    print(f"MAE  = {mae:.4f}")
    print(f"RMSE = {rmse:.4f}")
    print(f"R²   = {r2:.4f}")

    # 6) 极端污染区间
    mask_high = y_true_eval >= HIGH_PM25_THRESHOLD
    n_high = int(mask_high.sum())
    if n_high > 0:
        y_true_high = y_true_eval[mask_high]
        y_ens_high = y_ens_eval[mask_high]

        mae_h = mean_absolute_error(y_true_high, y_ens_high)
        mse_h = mean_squared_error(y_true_high, y_ens_high)
        rmse_h = float(np.sqrt(mse_h))
        r2_h = float(
            1.0
            - np.sum((y_true_high - y_ens_high) ** 2)
            / np.sum((y_true_high - y_true_high.mean()) ** 2)
        )

        print(f"\n====== Ensemble 极端污染区间 (PM2.5 ≥ {HIGH_PM25_THRESHOLD:.0f}) ======")
        print(f"MAE_high  = {mae_h:.4f}")
        print(f"RMSE_high = {rmse_h:.4f}")
        print(f"R²_high   = {r2_h:.4f}")
        print(f"n_high    = {n_high}")
    else:
        print(f"\n⚠️ 在有效样本中没有 PM2.5 ≥ {HIGH_PM25_THRESHOLD:.0f} 的极端污染样本")

    # 7) 保存融合 CSV（无效位置仍为 NaN）
    out_df = base_df.copy()
    true_col, _ = find_true_pred_cols(out_df)
    out_df[true_col] = y_true
    out_df["pm25_pred_ensemble"] = y_ens
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ 融合预测已保存到: {OUT_CSV}")

    # 8) 画图（完全对齐 interface.py 风格）
    print("\nGenerating visualizations (match interface.py style)...")
    plot_compare_true_pred(y_true_eval, y_ens_eval, COMPARE_PNG)
    residuals = y_true_eval - y_ens_eval
    plot_residual_hist(residuals, RESIDUAL_HIST_PNG)
    plot_scatter_true_pred(y_true_eval, y_ens_eval, SCATTER_PNG)

    print(f"\n✅ 图已输出到: {OUT_DIR}")
    print(" -", COMPARE_PNG)
    print(" -", RESIDUAL_HIST_PNG)
    print(" -", SCATTER_PNG)


if __name__ == "__main__":
    main()