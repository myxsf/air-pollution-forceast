#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
eval_extract_and_vis_acc_main.py

不需要命令行参数，直接运行即可。
默认根目录：
  /Users/xiangzai/Desktop/中科院/final/model

会评估：
1) 信息抽取有效率（daily_metrics.csv）
2) 可视化映射准确率（|pred-true|<=tau 的比例 accuracy@tau）
并输出 JSON 报告与散点图（红色虚线y=x，风格与 interface 统一）
"""

import os
import json
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

import matplotlib.pyplot as plt


# =========================
# ✅ 你只需要改这里（一般不用改）
# =========================
BASE_DIR = "/Users/xiangzai/Desktop/中科院/final/model"

# ensemble 预测CSV（你融合脚本输出的）
PRED_CSV = os.path.join(BASE_DIR, "ensemble", "test_predictions_ensemble.csv")

# daily_metrics.csv 位置（你不确定在哪时：自动递归搜索第一个）
AUTO_FIND_DAILY_METRICS = True
DAILY_METRICS_CSV = None  # 如果你想固定路径，可填写绝对路径

# accuracy 阈值：|pred - true| <= TAU 认为“映射正确”
TAU = 15.0

# 输出位置
OUT_JSON = os.path.join(BASE_DIR, "eval_report.json")
OUT_DIR = os.path.join(BASE_DIR, "eval_figs")
# =========================


def mkdir_if_not(path: str):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def find_true_pred_cols(df: pd.DataFrame) -> Tuple[str, str]:
    cols = list(df.columns)
    true_candidates = [c for c in cols if "true" in c.lower()]
    pred_candidates = [c for c in cols if "pred" in c.lower()]

    if not true_candidates:
        raise RuntimeError(f"找不到真值列(列名含 true)，现有列：{cols}")
    if not pred_candidates:
        raise RuntimeError(f"找不到预测列(列名含 pred)，现有列：{cols}")

    return true_candidates[0], pred_candidates[0]


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    if denom <= 1e-12:
        r2 = float("nan")
    else:
        r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)

    bias = float(np.mean(y_pred - y_true))
    mape = float(np.mean(np.abs((y_pred - y_true) / np.clip(np.abs(y_true), 1e-6, None))) * 100.0)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias_mean_pred_minus_true": bias,
        "MAPE_%": mape,
    }


def find_first_file_recursive(root_dir: str, filename: str) -> Optional[str]:
    """
    在 root_dir 下递归找第一个叫 filename 的文件，找到就返回路径
    """
    for r, _, files in os.walk(root_dir):
        if filename in files:
            return os.path.join(r, filename)
    return None


# -------------------------
# 1) 信息抽取有效率（daily_metrics）
# -------------------------
def eval_extract_success_rate(daily_metrics_csv: str) -> Dict[str, Any]:
    df = pd.read_csv(daily_metrics_csv)

    key_cols = []
    for c in ["cent_lat", "cent_lon", "radius_km", "speed_km", "angle_deg"]:
        if c in df.columns:
            key_cols.append(c)

    if not key_cols:
        return {
            "available": False,
            "reason": f"{daily_metrics_csv} 中未找到常见抽取字段(cent_lat/cent_lon/radius_km/speed_km/angle_deg)，请检查列名。",
            "columns": list(df.columns),
        }

    ok = np.ones(len(df), dtype=bool)
    for c in key_cols:
        ok &= np.isfinite(pd.to_numeric(df[c], errors="coerce").to_numpy())

    success = int(ok.sum())
    total = int(len(df))
    rate = float(success / total) if total > 0 else float("nan")

    missing_stats = {}
    for c in key_cols:
        arr = pd.to_numeric(df[c], errors="coerce").to_numpy()
        missing_stats[c] = int(np.sum(~np.isfinite(arr)))

    return {
        "available": True,
        "daily_metrics_csv": daily_metrics_csv,
        "daily_metrics_rows": total,
        "extract_key_cols": key_cols,
        "extract_success_days": success,
        "extract_success_rate": rate,
        "missing_count_by_col": missing_stats,
    }


# -------------------------
# 2) 可视化映射准确率（阈值准确率口径）
# -------------------------
def eval_vis_mapping_accuracy(pred_csv: str, tau: float, out_dir: Optional[str] = None) -> Dict[str, Any]:
    df = pd.read_csv(pred_csv)
    true_col, pred_col = find_true_pred_cols(df)

    y_true = pd.to_numeric(df[true_col], errors="coerce").to_numpy(dtype=float)
    y_pred = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    n_all = len(df)
    n_valid = int(valid.sum())

    if n_valid == 0:
        return {
            "available": False,
            "reason": "无有效样本（true/pred 全部为 NaN 或非数）",
            "true_col": true_col,
            "pred_col": pred_col,
        }

    yt = y_true[valid]
    yp = y_pred[valid]

    # 回归误差
    reg = compute_reg_metrics(yt, yp)

    # “准确率”口径：|pred-true| <= tau
    abs_err = np.abs(yp - yt)
    acc = float(np.mean(abs_err <= tau))
    p90 = float(np.quantile(abs_err, 0.90))
    p95 = float(np.quantile(abs_err, 0.95))

    # 极端污染区间（可选）
    high_thr = 150.0
    high_mask = yt >= high_thr
    n_high = int(high_mask.sum())
    high = None
    if n_high > 0:
        yt_h = yt[high_mask]
        yp_h = yp[high_mask]
        abs_err_h = np.abs(yp_h - yt_h)
        high = {
            "n_high": n_high,
            "MAE_high": float(mean_absolute_error(yt_h, yp_h)),
            "RMSE_high": float(np.sqrt(mean_squared_error(yt_h, yp_h))),
            "acc_high@tau": float(np.mean(abs_err_h <= tau)),
            "p90_abs_err_high": float(np.quantile(abs_err_h, 0.90)),
        }

    # 画图（严格对齐你 interface 画法：红色虚线 y=x）
    fig_path = None
    hist_path = None
    if out_dir:
        mkdir_if_not(out_dir)

        fig_path = os.path.join(out_dir, "scatter_true_pred_like_interface.png")
        plt.figure(figsize=(6, 6))
        plt.scatter(yt, yp, s=10, alpha=0.6)  # 默认蓝色点
        mn = float(min(yt.min(), yp.min()))
        mx = float(max(yt.max(), yp.max()))
        plt.plot([mn, mx], [mn, mx], "r--")  # ✅ 红色虚线
        plt.xlabel("True")
        plt.ylabel("Predicted")
        plt.title("True vs Predicted Scatter")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=200)
        plt.close()

        hist_path = os.path.join(out_dir, "abs_error_hist.png")
        plt.figure(figsize=(8, 5))
        plt.hist(abs_err, bins=60, alpha=0.7)
        plt.xlabel("|Pred - True|")
        plt.ylabel("Count")
        plt.title("Absolute Error Histogram")
        plt.tight_layout()
        plt.savefig(hist_path, dpi=200)
        plt.close()

    return {
        "available": True,
        "pred_csv": pred_csv,
        "true_col": true_col,
        "pred_col": pred_col,
        "n_rows_total": int(n_all),
        "n_rows_valid": n_valid,
        "tau": float(tau),
        "vis_mapping_accuracy@tau": acc,
        "abs_err_p90": p90,
        "abs_err_p95": p95,
        "regression_metrics": reg,
        "high_pollution_metrics": high,
        "fig_scatter_path": fig_path,
        "fig_abs_err_hist_path": hist_path,
    }


def main():
    print("==========================================")
    print("✅ Eval Script (main-param version)")
    print("BASE_DIR:", BASE_DIR)
    print("PRED_CSV:", PRED_CSV)
    print("TAU:", TAU)
    print("OUT_JSON:", OUT_JSON)
    print("OUT_DIR:", OUT_DIR)
    print("==========================================\n")

    if not os.path.exists(PRED_CSV):
        raise FileNotFoundError(f"❌ 找不到融合预测文件: {PRED_CSV}")

    # 1) 找 daily_metrics.csv（可选）
    daily_metrics_path = DAILY_METRICS_CSV
    if AUTO_FIND_DAILY_METRICS:
        if daily_metrics_path is None or (daily_metrics_path and not os.path.exists(daily_metrics_path)):
            daily_metrics_path = find_first_file_recursive(BASE_DIR, "daily_metrics.csv")

    report: Dict[str, Any] = {}

    # 2) 信息抽取有效率
    if daily_metrics_path and os.path.exists(daily_metrics_path):
        report["extract"] = eval_extract_success_rate(daily_metrics_path)
    else:
        report["extract"] = {
            "available": False,
            "reason": "未找到 daily_metrics.csv（已跳过信息抽取有效率评估）",
            "hint": "请确认你是否运行过 vis_csv.py 并生成 daily_metrics.csv",
        }

    # 3) 可视化映射准确率
    mkdir_if_not(OUT_DIR)
    report["vis_mapping"] = eval_vis_mapping_accuracy(
        pred_csv=PRED_CSV,
        tau=TAU,
        out_dir=OUT_DIR
    )

    # 4) 保存 JSON
    mkdir_if_not(os.path.dirname(OUT_JSON) or ".")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 5) 输出摘要（给导师复制粘贴用）
    print("\n================= EVAL SUMMARY =================")
    if report["extract"].get("available", False):
        r = report["extract"]["extract_success_rate"] * 100.0
        print(f"[Extract] 信息抽取有效率: {r:.2f}% "
              f"({report['extract']['extract_success_days']}/{report['extract']['daily_metrics_rows']})")
        print(f"         daily_metrics 路径: {report['extract']['daily_metrics_csv']}")
    else:
        print(f"[Extract] 跳过：{report['extract'].get('reason')}")

    vm = report["vis_mapping"]
    if vm.get("available", False):
        acc = vm["vis_mapping_accuracy@tau"] * 100.0
        print(f"[VisMap] 映射准确率 acc@tau(|pred-true|<={TAU}): {acc:.2f}%")
        print(f"[VisMap] MAE={vm['regression_metrics']['MAE']:.4f}, "
              f"RMSE={vm['regression_metrics']['RMSE']:.4f}, "
              f"R2={vm['regression_metrics']['R2']:.4f}")
        print(f"[VisMap] abs_err P90={vm['abs_err_p90']:.2f}, P95={vm['abs_err_p95']:.2f}")
        print(f"[Fig] scatter: {vm.get('fig_scatter_path')}")
        print(f"[Fig] abs_err_hist: {vm.get('fig_abs_err_hist_path')}")
    else:
        print(f"[VisMap] 失败：{vm.get('reason')}")

    print(f"[JSON] report saved to: {OUT_JSON}")
    print("================================================\n")

    

if __name__ == "__main__":
    main()