import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"


def print_progress(done: int, total: int, title: str):
    width = 28
    ratio = 0.0 if total == 0 else done / total
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    pct = ratio * 100
    print(f"[{bar}] {done}/{total} ({pct:5.1f}%) {title}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Base模型泛化实验：三城市单独训练+平铺训练，并汇总结果"
    )
    parser.add_argument(
        "--city-split-root",
        type=Path,
        default=ROOT / "data" / "generalization_exp" / "city_split",
        help="按城市分目录的数据根路径",
    )
    parser.add_argument(
        "--flat-split-root",
        type=Path,
        default=ROOT / "data" / "generalization_exp" / "flat_split",
        help="平铺数据根路径",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=ROOT / "data" / "generalization_exp" / "tmp_base_runs",
        help="临时工作目录（为单城市任务构建 train/val/test）",
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "model" / "base_generalization",
        help="结果输出目录",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=["chengdu", "guangzhou", "urumqi"],
        help="参与单城市实验的城市列表",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "city_only", "flat_only"],
        default="all",
        help="运行模式",
    )
    parser.add_argument("--epochs", type=int, default=None, help="可选覆盖训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="可选覆盖 batch_size")
    parser.add_argument("--patience", type=int, default=None, help="可选覆盖 early_stop_patience")
    parser.add_argument("--seq-len", type=int, default=None, help="可选覆盖序列长度")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker 数")
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="强制重跑训练与推理（默认会复用已有 test_predictions_full.csv）",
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


def run_base_once(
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
    # 兼容部分环境下 OMP 资源冲突
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(MODEL_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"训练/推理失败: base_dir={base_dir}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def eval_pred_csv(pred_csv: Path):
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


def main():
    args = parse_args()

    args.work_root.mkdir(parents=True, exist_ok=True)
    args.result_root.mkdir(parents=True, exist_ok=True)

    rows = []
    tasks = []
    if args.mode in ("all", "city_only"):
        tasks.extend([f"city:{c}" for c in args.cities])
    if args.mode in ("all", "flat_only"):
        tasks.append("flat_all")
    total_tasks = len(tasks)
    done_tasks = 0

    print_progress(done_tasks, total_tasks, "start")

    if args.mode in ("all", "city_only"):
        for city in args.cities:
            city_base = args.work_root / f"city_{city}"
            city_out = args.result_root / f"city_{city}"
            pred_csv = city_out / "test_predictions_full.csv"

            if pred_csv.exists() and not args.force_rerun:
                print(f"[SKIP] city={city} 已有预测文件，直接复用")
            else:
                print(f"[RUN] city={city}")
                prepare_city_dataset(args.city_split_root, city, city_base)
                run_base_once(
                    base_dir=city_base,
                    save_dir=city_out,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    patience=args.patience,
                    seq_len=args.seq_len,
                    num_workers=args.num_workers,
                )

            m = eval_pred_csv(pred_csv)
            rows.append(
                {
                    "exp_name": f"city_{city}",
                    "data_root": str(city_base),
                    "pred_csv": str(pred_csv),
                    **m,
                }
            )
            done_tasks += 1
            print_progress(done_tasks, total_tasks, f"finished city:{city}")

    if args.mode in ("all", "flat_only"):
        flat_out = args.result_root / "flat_all"
        pred_csv = flat_out / "test_predictions_full.csv"
        if pred_csv.exists() and not args.force_rerun:
            print("[SKIP] flat_all 已有预测文件，直接复用")
        else:
            print("[RUN] flat_all")
            run_base_once(
                base_dir=args.flat_split_root,
                save_dir=flat_out,
                epochs=args.epochs,
                batch_size=args.batch_size,
                patience=args.patience,
                seq_len=args.seq_len,
                num_workers=args.num_workers,
            )

        m = eval_pred_csv(pred_csv)
        rows.append(
            {
                "exp_name": "flat_all",
                "data_root": str(args.flat_split_root),
                "pred_csv": str(pred_csv),
                **m,
            }
        )
        done_tasks += 1
        print_progress(done_tasks, total_tasks, "finished flat_all")

    summary = pd.DataFrame(rows)

    # 城市实验均值行
    city_rows = summary[summary["exp_name"].str.startswith("city_")]
    if not city_rows.empty:
        summary = pd.concat(
            [
                summary,
                pd.DataFrame(
                    [
                        {
                            "exp_name": "city_avg",
                            "data_root": "-",
                            "pred_csv": "-",
                            "n": int(city_rows["n"].sum()),
                            "mae": float(city_rows["mae"].mean()),
                            "rmse": float(city_rows["rmse"].mean()),
                            "r2": float(city_rows["r2"].mean()),
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    summary_csv = args.result_root / "summary.csv"
    summary_md = args.result_root / "summary.md"
    summary.to_csv(summary_csv, index=False)
    with summary_md.open("w", encoding="utf-8") as f:
        f.write("# Base 泛化实验结果\n\n")
        try:
            f.write(summary.to_markdown(index=False))
        except Exception:
            # fallback: 避免依赖 tabulate
            f.write("```\n")
            f.write(summary.to_string(index=False))
            f.write("\n```\n")
        f.write("\n")

    print("\n=== Base Generalization Summary ===")
    print(summary.to_string(index=False))
    print("=== End Summary ===\n")

    print(f"[DONE] summary csv: {summary_csv}")
    print(f"[DONE] summary md : {summary_md}")


if __name__ == "__main__":
    main()
