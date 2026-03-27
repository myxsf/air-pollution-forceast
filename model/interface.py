# interface.py
import os
import argparse

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from model import build_model_from_cfg
from feature_enginnering import (
    load_split_data_recursive,
    transform_with_pipeline,
    create_sequences,
    load_pipeline,
)
from config import cfg


# =========================
# 1️⃣ 参数解析
# =========================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference & Visualization for LSTM(Embedding) PM2.5 model"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val", "full"],   # ✅ 增加 full
        help="选择推理数据集 (train/val/test/full 中的 val/test/full)",
    )
    return parser.parse_args()


# =========================
# 2️⃣ 主推理函数
# =========================
def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Using split: {args.split}")

    # =========================
    # 3️⃣ checkpoint / pipeline 路径
    # =========================
    ckpt_dir = cfg.checkpoints_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"Using checkpoint directory: {ckpt_dir}")

    pipeline_path = cfg.pipeline_path
    print(f"Loading preprocessing pipeline from {pipeline_path}")
    pipeline = load_pipeline(pipeline_path)
    print("✅ pipeline 加载成功")

    # 从 pipeline 中恢复特征维度
    if isinstance(pipeline, dict) and "feature_columns" in pipeline:
        input_dim = len(pipeline["feature_columns"])
    else:
        input_dim = cfg.input_dim
    print(f"✅ 使用 input_dim={input_dim}")

    # 序列长度
    seq_len = pipeline.get("seq_length", cfg.seq_len)
    print(f"✅ 使用 seq_len={seq_len}")

    # ➕ 从 pipeline 里恢复 numeric / categorical / cat_cardinalities
    numeric_cols = pipeline.get("numeric_cols", [])
    cat_cols = pipeline.get("categorical_cols", [])
    cat_maps = pipeline.get("cat_maps", {})

    cfg.num_numeric = len(numeric_cols)
    cfg.categorical_cols_effective = cat_cols
    cfg.cat_cardinalities = [len(cat_maps.get(c, {})) + 1 for c in cat_cols]
    cfg.input_dim = input_dim

    print("  numeric_cols:", numeric_cols)
    print("  categorical_cols:", cat_cols)
    print("  cat_cardinalities:", cfg.cat_cardinalities)

    # =========================
    # 4️⃣ 构建模型并加载 best 权重
    # =========================
    model = build_model_from_cfg(cfg).to(device)

    model_path = cfg.best_model_path
    print(f"Loading model weights from {model_path}")

    ckpt = torch.load(model_path, map_location=device)

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    elif "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)

    print("✅ 模型加载完成")
    model.eval()

    # =========================
    # 5️⃣ 加载原始数据
    # =========================
    base_dir = cfg.base_dir
    print(f"Loading {args.split} data from {base_dir}/{args.split} (包含各年份子目录)")

    # ⚠️ 这里假定你已经在 base_dir 下面新建了 full 目录，
    #   结构和 test 一样：full/2013/*.csv ... 2018/*.csv
    raw_df = load_split_data_recursive(base_dir, args.split)
    if raw_df.empty:
        raise RuntimeError(f"❌ 未能在 {base_dir}/{args.split} 下读取到任何数据")

    print(f"Loaded {raw_df.shape[0]} rows and {raw_df.shape[1]} columns")

    output_df = raw_df.copy()

    # =========================
    # 6️⃣ 特征变换 & 序列构造
    # =========================
    print("Transforming data with pipeline...")
    X_df, y_arr, _ = transform_with_pipeline(
        raw_df,
        pipeline,
        add_time_features=True,
    )

    assert len(X_df) == len(raw_df), "变换前后行数不一致，请检查 transform_with_pipeline"

    print("Creating sequences for inference...")
    X_seq, y_seq = create_sequences(X_df, y_arr, seq_len)
    print(
        f"X_seq shape: {X_seq.shape}, "
        f"y_seq shape: {None if y_seq is None else y_seq.shape}"
    )

    if X_seq.size == 0:
        raise RuntimeError("❌ 构造出来的序列为空，请检查数据与 seq_len 设置")

    # =========================
    # 7️⃣ 模型推理（按 batch）
    # =========================
    print(f"Running inference on {args.split} set...")

    batch_size = 256
    preds_list = []

    with torch.no_grad():
        for start in range(0, len(X_seq), batch_size):
            end = start + batch_size
            xb = torch.tensor(
                X_seq[start:end],
                dtype=torch.float32,
                device=device,
            )
            pb = model(xb)  # (batch,)
            pb = pb.detach().cpu().numpy().reshape(-1)
            preds_list.append(pb)

    y_pred_seq = np.concatenate(preds_list, axis=0)
    print(f"✅ 得到序列级预测 {y_pred_seq.shape}")

    # =========================
    # 8️⃣ 将序列预测结果“对齐”回原始逐行数据
    # =========================
    n_rows = len(raw_df)

    if cfg.target_col in raw_df.columns:
        pm25_true_all = raw_df[cfg.target_col].to_numpy().astype(float)
    else:
        raise RuntimeError(f"❌ 原始数据中找不到目标列 {cfg.target_col}")

    pm25_pred_all = np.full(n_rows, np.nan, dtype=float)

    for k, pred in enumerate(y_pred_seq):
        row_idx = k + seq_len
        if row_idx < n_rows:
            pm25_pred_all[row_idx] = pred

    output_df["pm2.5_true"] = pm25_true_all
    output_df["pm2.5_pred"] = pm25_pred_all

    # =========================
    # 9️⃣ 计算整体 + 极端区间指标
    # =========================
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

        print(f"📊 Overall MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")

        high_thr = getattr(cfg, "high_pm25_threshold", 150.0)
        mask_high = (y_true_eval >= high_thr)

        if mask_high.sum() > 0:
            y_true_high = y_true_eval[mask_high]
            y_pred_high = y_pred_eval[mask_high]

            mae_h = float(np.mean(np.abs(y_true_high - y_pred_high)))
            rmse_h = float(np.sqrt(np.mean((y_true_high - y_pred_high) ** 2)))
            r2_h = float(
                1.0
                - np.sum((y_true_high - y_pred_high) ** 2)
                / np.sum((y_true_high - np.mean(y_true_high)) ** 2)
            )

            print(
                f"📈 High-pollution (PM2.5 ≥ {high_thr:.0f}) "
                f"MAE: {mae_h:.4f}, RMSE: {rmse_h:.4f}, "
                f"R²: {r2_h:.4f}, n={mask_high.sum()}"
            )
        else:
            print("⚠️ 数据集中没有 PM2.5 高于阈值的样本。")
    else:
        print("⚠️ 没有任何有效预测值，无法计算评估指标。")

    # =========================
    # 🔟 保存完整 CSV
    # =========================
    out_csv_path = os.path.join(ckpt_dir, f"{args.split}_predictions_full.csv")
    output_df.to_csv(out_csv_path, index=False)
    print(f"✅ Saved full predictions to {out_csv_path}")

    # =========================
    # 1️⃣1️⃣ 可视化分析（简单图，方便快速 sanity check）
    # =========================
    print("Generating visualizations...")

    if valid_mask.sum() > 0:
        # 前 500 个样本的真实 vs 预测
        plt.figure(figsize=(12, 5))
        plt.plot(y_true_eval[:500], label="True", alpha=0.7)
        plt.plot(y_pred_eval[:500], label="Predicted", alpha=0.7)
        plt.title(f"True vs Predicted ({args.split} set, first 500 valid samples)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(ckpt_dir, f"{args.split}_compare_true_pred.png"))
        plt.close()

        # 残差分布
        residuals = y_true_eval - y_pred_eval
        plt.figure(figsize=(8, 5))
        plt.hist(residuals, bins=50, alpha=0.7)
        plt.title(f"Residual Distribution ({args.split} set)")
        plt.xlabel("Residual (True - Pred)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(ckpt_dir, f"{args.split}_residual_hist.png"))
        plt.close()

        # 散点对比图
        plt.figure(figsize=(6, 6))
        plt.scatter(y_true_eval, y_pred_eval, s=10, alpha=0.6)
        mn = min(y_true_eval.min(), y_pred_eval.min())
        mx = max(y_true_eval.max(), y_pred_eval.max())
        plt.plot([mn, mx], [mn, mx], "r--")
        plt.xlabel("True")
        plt.ylabel("Predicted")
        plt.title(f"True vs Predicted Scatter ({args.split} set)")
        plt.tight_layout()
        plt.savefig(os.path.join(ckpt_dir, f"{args.split}_scatter_true_pred.png"))
        plt.close()

        print(f"✅ Visualization saved to {ckpt_dir}")
    else:
        print("⚠️ 无有效预测样本，跳过可视化。")

    print("🎉 推理与可视化分析完成！")


if __name__ == "__main__":
    main()