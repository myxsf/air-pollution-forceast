import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from test import run_weighted_ensemble


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"


@dataclass
class ModelSpec:
    key: str
    display_name: str
    workdir: Path
    cfg_model_name: str = ""


def print_progress(done: int, total: int, title: str):
    width = 30
    ratio = 0.0 if total == 0 else done / total
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    print(f"[{bar}] {done}/{total} ({ratio*100:5.1f}%) {title}")


def parse_args():
    parser = argparse.ArgumentParser(description="多模型泛化实验总控（含 BEWT-LSTM 融合）")
    parser.add_argument(
        "--city-split-root",
        type=Path,
        default=ROOT / "data" / "generalization_exp" / "city_split",
    )
    parser.add_argument(
        "--flat-split-root",
        type=Path,
        default=ROOT / "data" / "generalization_exp" / "flat_split",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=ROOT / "data" / "generalization_exp" / "tmp_all_runs",
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "model" / "generalization_all",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=["chengdu", "guangzhou", "urumqi"],
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--ensemble-w-embedding", type=float, default=0.8)
    parser.add_argument("--ensemble-w-tcn", type=float, default=0.2)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lstm", "cnn_lstm", "attention_lstm", "tcn", "bewt_lstm"],
        choices=["lstm", "cnn_lstm", "attention_lstm", "tcn", "bewt_lstm"],
    )
    return parser.parse_args()


def safe_link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def prepare_city_dataset(city_split_root: Path, city: str, target_root: Path):
    if target_root.exists():
        shutil.rmtree(target_root)
    for split in ["train", "val", "test"]:
        src_dir = city_split_root / split / city
        if not src_dir.exists():
            raise RuntimeError(f"缺少目录: {src_dir}")
        dst_dir = target_root / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fp in sorted(src_dir.glob("*.csv")):
            safe_link_or_copy(fp, dst_dir / fp.name)


def run_train_infer(
    spec: ModelSpec,
    base_dir: Path,
    save_dir: Path,
    epochs=None,
    batch_size=None,
    patience=None,
    seq_len=None,
    num_workers=0,
):
    save_dir.mkdir(parents=True, exist_ok=True)

    cfg_lines = [
        f"config.cfg.base_dir = r\"{base_dir}\"",
        f"config.cfg.save_dir = r\"{save_dir}\"",
        f"config.cfg.checkpoints_dir = r\"{save_dir}\"",
        f"config.cfg.checkpoint_dir = r\"{save_dir}\"",
        f"config.cfg.best_model_path = r\"{save_dir / 'best_model.pt'}\"",
        f"config.cfg.pipeline_path = r\"{save_dir / 'pipeline.pkl'}\"",
        f"config.cfg.num_workers = {int(num_workers)}",
    ]
    if spec.cfg_model_name:
        cfg_lines.append(f"config.cfg.model_name = '{spec.cfg_model_name}'")
    if epochs is not None:
        cfg_lines.append(f"config.cfg.epochs = {int(epochs)}")
    if batch_size is not None:
        cfg_lines.append(f"config.cfg.batch_size = {int(batch_size)}")
    if patience is not None:
        cfg_lines.append(f"config.cfg.early_stop_patience = {int(patience)}")
    if seq_len is not None:
        cfg_lines.append(f"config.cfg.seq_len = {int(seq_len)}")
        cfg_lines.append(f"config.cfg.seq_length = {int(seq_len)}")

    snippet = "\n".join(
        [
            "import sys",
            "import config, train, interface",
            *cfg_lines,
            "train.cfg = config.cfg",
            "interface.cfg = config.cfg",
            "train.main()",
            "sys.argv=['interface.py','--split','test']",
            "interface.main()",
        ]
    )

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(spec.workdir),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"训练/推理失败: model={spec.key} base_dir={base_dir}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def eval_pred_csv(pred_csv: Path) -> Dict[str, float]:
    if not pred_csv.exists():
        raise RuntimeError(f"预测文件不存在: {pred_csv}")

    df = pd.read_csv(pred_csv)
    if "pm2.5_true" not in df.columns or "pm2.5_pred" not in df.columns:
        raise RuntimeError(f"列缺失: {pred_csv}")

    valid = df["pm2.5_true"].notna() & df["pm2.5_pred"].notna()
    d = df.loc[valid]
    if d.empty:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan}

    y = d["pm2.5_true"].to_numpy(float)
    p = d["pm2.5_pred"].to_numpy(float)

    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    denom = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum((y - p) ** 2) / denom) if denom > 0 else np.nan

    return {"n": int(len(d)), "mae": mae, "rmse": rmse, "r2": r2}


def model_specs() -> Dict[str, ModelSpec]:
    return {
        "lstm": ModelSpec("lstm", "LSTM", MODEL_DIR, ""),
        "cnn_lstm": ModelSpec("cnn_lstm", "CNN-LSTM", MODEL_DIR / "cnn-lstm", "cnn_lstm"),
        "attention_lstm": ModelSpec("attention_lstm", "Attention-LSTM", MODEL_DIR / "cnn-lstm", "attn_lstm"),
        "tcn": ModelSpec("tcn", "TCN", MODEL_DIR / "cnn-lstm", "tcn"),
        "bewt_lstm": ModelSpec("bewt_lstm", "BEWT-LSTM", MODEL_DIR / "Embedding", ""),
    }


def scope_names(cities: List[str]) -> List[str]:
    return [f"city_{c}" for c in cities] + ["flat_all"]


def get_pred_path(result_root: Path, model_key: str, scope: str) -> Path:
    return result_root / model_key / scope / "test_predictions_full.csv"


def train_one_scope(
    args,
    spec: ModelSpec,
    scope: str,
):
    save_dir = args.result_root / spec.key / scope
    pred_csv = save_dir / "test_predictions_full.csv"

    if pred_csv.exists() and not args.force_rerun:
        print(f"[SKIP] {spec.key} {scope} 已有预测，复用")
        return pred_csv

    if scope.startswith("city_"):
        city = scope.replace("city_", "", 1)
        dataset_root = args.work_root / spec.key / scope
        prepare_city_dataset(args.city_split_root, city, dataset_root)
    else:
        dataset_root = args.flat_split_root

    print(f"[RUN] {spec.key} {scope}")
    run_train_infer(
        spec=spec,
        base_dir=dataset_root,
        save_dir=save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        seq_len=args.seq_len,
        num_workers=args.num_workers,
    )
    return pred_csv


def summarize_for_table(model_name: str, scope_metrics: Dict[str, Dict[str, float]], cities: List[str]):
    row = {"model": model_name}
    for city in cities:
        m = scope_metrics[f"city_{city}"]
        row[f"{city}_mae"] = m["mae"]
        row[f"{city}_rmse"] = m["rmse"]
        row[f"{city}_r2"] = m["r2"]
    m_all = scope_metrics["flat_all"]
    row["merged_mae"] = m_all["mae"]
    row["merged_rmse"] = m_all["rmse"]
    row["merged_r2"] = m_all["r2"]
    return row


def main():
    args = parse_args()
    args.work_root.mkdir(parents=True, exist_ok=True)
    args.result_root.mkdir(parents=True, exist_ok=True)

    specs = model_specs()
    selected = args.models

    scopes = scope_names(args.cities)

    # bewt_lstm 依赖 tcn（用于ensemble）
    if "bewt_lstm" in selected and "tcn" not in selected:
        selected = [m for m in selected if m != "bewt_lstm"] + ["tcn", "bewt_lstm"]

    train_models = [m for m in selected if m != "bewt_lstm"] + (["bewt_lstm"] if "bewt_lstm" in selected else [])

    total_tasks = len(train_models) * len(scopes)
    if "bewt_lstm" in selected:
        total_tasks += len(scopes)  # ensemble tasks
    done = 0

    print_progress(done, total_tasks, "start")

    long_rows = []
    wide_rows = []
    scope_metrics_by_model: Dict[str, Dict[str, Dict[str, float]]] = {}

    # 1) 训练/推理各模型
    for mkey in train_models:
        spec = specs[mkey]
        scope_metrics_by_model[mkey] = {}

        for scope in scopes:
            pred_csv = train_one_scope(args, spec, scope)
            metrics = eval_pred_csv(pred_csv)
            scope_metrics_by_model[mkey][scope] = metrics
            long_rows.append(
                {
                    "model": spec.display_name,
                    "model_key": mkey,
                    "scope": scope,
                    "pred_csv": str(pred_csv),
                    **metrics,
                }
            )
            done += 1
            print_progress(done, total_tasks, f"finished {mkey} {scope}")

        # 普通模型直接做一行总表
        if mkey != "bewt_lstm":
            wide_rows.append(summarize_for_table(spec.display_name, scope_metrics_by_model[mkey], args.cities))

    # 2) BEWT-LSTM 融合（Embedding + TCN）
    if "bewt_lstm" in selected:
        bewt_scope_metrics: Dict[str, Dict[str, float]] = {}

        for scope in scopes:
            emb_pred = get_pred_path(args.result_root, "bewt_lstm", scope)
            tcn_pred = get_pred_path(args.result_root, "tcn", scope)
            ens_out = args.result_root / "bewt_lstm_ensemble" / scope / "test_predictions_ensemble.csv"

            if ens_out.exists() and not args.force_rerun:
                print(f"[SKIP] bewt_lstm_ensemble {scope} 已有融合结果，复用")
                ens_metrics = eval_pred_csv(ens_out)
            else:
                print(f"[RUN] bewt_lstm_ensemble {scope}")
                ret = run_weighted_ensemble(
                    [
                        ("Embedding", str(emb_pred), float(args.ensemble_w_embedding)),
                        ("TCN", str(tcn_pred), float(args.ensemble_w_tcn)),
                    ],
                    out_csv=str(ens_out),
                )
                ens_metrics = {"n": ret["n"], "mae": ret["mae"], "rmse": ret["rmse"], "r2": ret["r2"]}

            bewt_scope_metrics[scope] = ens_metrics
            long_rows.append(
                {
                    "model": "BEWT-LSTM",
                    "model_key": "bewt_lstm_ensemble",
                    "scope": scope,
                    "pred_csv": str(ens_out),
                    **ens_metrics,
                }
            )
            done += 1
            print_progress(done, total_tasks, f"finished bewt_lstm_ensemble {scope}")

        wide_rows.append(summarize_for_table("BEWT-LSTM", bewt_scope_metrics, args.cities))

    # 3) 输出结果
    long_df = pd.DataFrame(long_rows)
    wide_df = pd.DataFrame(wide_rows)

    order = ["LSTM", "CNN-LSTM", "Attention-LSTM", "TCN", "BEWT-LSTM"]
    wide_df["__order"] = wide_df["model"].apply(lambda x: order.index(x) if x in order else 999)
    wide_df = wide_df.sort_values("__order").drop(columns=["__order"]).reset_index(drop=True)

    out_long = args.result_root / "metrics_long.csv"
    out_wide = args.result_root / "metrics_table.csv"
    out_md = args.result_root / "metrics_table.md"

    long_df.to_csv(out_long, index=False)
    wide_df.to_csv(out_wide, index=False)

    with out_md.open("w", encoding="utf-8") as f:
        f.write("# 多模型泛化总表\n\n")
        try:
            f.write(wide_df.to_markdown(index=False))
        except Exception:
            f.write("```\n")
            f.write(wide_df.to_string(index=False))
            f.write("\n```\n")

    print("\n=== Final Table (MAE/RMSE/R2) ===")
    print(wide_df.to_string(index=False))
    print("=== End Table ===\n")

    print(f"[DONE] long metrics : {out_long}")
    print(f"[DONE] table csv    : {out_wide}")
    print(f"[DONE] table md     : {out_md}")


if __name__ == "__main__":
    main()
