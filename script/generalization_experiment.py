import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.geometry import box


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

CITY_SPECS = {
    "guangzhou": {
        "station_city": "广州",
        "city_label": "广州市",
        "geojson": DATA_DIR / "广州市.json",
    },
    "chengdu": {
        "station_city": "成都",
        "city_label": "成都市",
        "geojson": DATA_DIR / "成都市.json",
    },
    "urumqi": {
        "station_city": "乌鲁木齐",
        "city_label": "乌鲁木齐市",
        "geojson": DATA_DIR / "乌鲁木齐市.json",
    },
}

POLLUTANT_RENAME = {
    "PM2.5(微克每立方米)": "PM2.5(μg/m³)",
    "PM10(微克每立方米)": "PM10(μg/m³)",
    "SO2(微克每立方米)": "SO2(μg/m³)",
    "NO2(微克每立方米)": "NO2(μg/m³)",
    "CO(毫克每立方米)": "CO(mg/m³)",
    "O3(微克每立方米)": "O3(μg/m³)",
}

REQUIRED_COLUMNS = [
    "PM2.5(μg/m³)",
    "PM10(μg/m³)",
    "SO2(μg/m³)",
    "NO2(μg/m³)",
    "CO(mg/m³)",
    "O3(μg/m³)",
    "U(m/s)",
    "V(m/s)",
    "TEMP(K)",
    "RH(%)",
    "PSFC(Pa)",
    "lat",
    "lon",
]

URUMQI_COLUMN_ORDER = [
    "PM2.5(μg/m³)",
    "PM10(μg/m³)",
    "SO2(μg/m³)",
    "NO2(μg/m³)",
    "CO(mg/m³)",
    "O3(μg/m³)",
    "U(m/s)",
    "V(m/s)",
    "TEMP(K)",
    "RH(%)",
    "PSFC(Pa)",
    "lat",
    "lon",
    "date",
    "city",
    "station_id",
    "district",
    "street",
    "satellite_pm25",
    "nearest_distance",
    "nearest_lat",
    "nearest_lon",
]


@dataclass
class CityBuildResult:
    city_key: str
    city_label: str
    station_count: int
    day_files: int
    split_warning: Optional[str] = None


def parse_args():
    parser = argparse.ArgumentParser(description="三城市泛化性实验总控脚本")
    parser.add_argument("--years", nargs="+", type=int, default=[2016, 2017, 2018])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=7)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["base", "embedding", "tcn"],
        choices=["base", "embedding", "tcn"],
    )
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _load_geojson_polygon(path: Path):
    if not path.exists():
        return None, f"geojson 文件不存在: {path}"
    try:
        text = path.read_text(encoding="utf-8-sig")
        obj = json.loads(text)
        feats = obj.get("features", []) if isinstance(obj, dict) else []
        geoms = []
        for f in feats:
            g = f.get("geometry") if isinstance(f, dict) else None
            if g:
                geoms.append(shape(g))
        if not geoms:
            return None, f"geojson 无 geometry: {path}"
        return unary_union(geoms), None
    except Exception as e:
        return None, f"geojson 读取失败 {path}: {e}"


def _load_station_list() -> pd.DataFrame:
    fp = DATA_DIR / "站点列表-2020.01.01起.csv"
    df = pd.read_csv(fp)
    df = _strip_columns(df)
    for c in ["经度", "纬度"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _normalize_station_day_df(df: pd.DataFrame) -> pd.DataFrame:
    df = _strip_columns(df)
    rename_map = {k: v for k, v in POLLUTANT_RENAME.items() if k in df.columns}
    df = df.rename(columns=rename_map)
    for c in REQUIRED_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    for c in REQUIRED_COLUMNS:
        if c not in ("lat", "lon"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df[REQUIRED_COLUMNS].copy()


def _collect_station_files(years: List[int]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    date_pat = re.compile(r"(\d{8})00")
    for y in years:
        for p in sorted((DATA_DIR / "站点数据" / "挑战赛数据" / str(y)).glob("*/*.csv")):
            m = date_pat.search(p.name)
            if m:
                out[m.group(1)] = p
    return out


def _collect_satellite_files(years: List[int]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    date_pat = re.compile(r"(\d{8})")
    for y in years:
        for p in sorted((DATA_DIR / "青藏pm2.5数据集" / str(y)).glob("*.nc")):
            m = date_pat.search(p.name)
            if m:
                out[m.group(1)] = p
    return out


def _sample_satellite_for_points(nc_path: Path, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    ds = xr.open_dataset(nc_path)
    try:
        da = ds["PM2.5"]
        vals = da.sel(
            lat=xr.DataArray(lats, dims="points"),
            lon=xr.DataArray(lons, dims="points"),
            method="nearest",
        ).values
        return np.asarray(vals, dtype=float).reshape(-1)
    finally:
        ds.close()


def _safe_link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def _reorder_like_urumqi(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # 删除非基准列（例如 nearest_dis）
    keep_set = set(URUMQI_COLUMN_ORDER)
    for c in list(out.columns):
        if c not in keep_set:
            out = out.drop(columns=[c])
    # 补齐缺列并按乌鲁木齐顺序输出
    for c in URUMQI_COLUMN_ORDER:
        if c not in out.columns:
            out[c] = np.nan
    return out[URUMQI_COLUMN_ORDER].copy()


def build_aligned_city_data(years: List[int], out_root: Path) -> List[CityBuildResult]:
    out_root.mkdir(parents=True, exist_ok=True)

    station_all = _load_station_list()
    station_files = _collect_station_files(years)
    sat_files = _collect_satellite_files(years)

    if not station_files:
        raise RuntimeError("未找到站点逐日文件")

    results: List[CityBuildResult] = []

    for city_key, spec in CITY_SPECS.items():
        city_dir = out_root / "aligned_daily" / city_key
        if city_dir.exists():
            shutil.rmtree(city_dir)
        city_dir.mkdir(parents=True, exist_ok=True)

        if city_key == "urumqi":
            # 直接复用已有对齐好的乌鲁木齐数据，不做重筛选重对齐
            copied = 0
            for y in years:
                src_dir = DATA_DIR / "align_data" / f"chinavis_{y}_Urumqi"
                if not src_dir.exists():
                    continue
                for fp in sorted(src_dir.glob("chinavis_*_Urumqi.csv")):
                    m = re.search(r"(\d{8})", fp.name)
                    if not m:
                        continue
                    date_str = m.group(1)
                    out_fp = city_dir / f"chinavis_{date_str}_{city_key}.csv"
                    df_u = pd.read_csv(fp)
                    df_u = _reorder_like_urumqi(df_u)
                    # 严格按文件日期回填，确保 date 无缺失/错值
                    df_u["date"] = pd.to_datetime(date_str, format="%Y%m%d").strftime("%Y-%m-%d")
                    df_u.to_csv(out_fp, index=False)
                    copied += 1
            results.append(
                CityBuildResult(
                    city_key=city_key,
                    city_label=spec["city_label"],
                    station_count=65,
                    day_files=copied,
                    split_warning="using existing align_data/chinavis_*_Urumqi",
                )
            )
            continue

        city_station = station_all[station_all["城市"].astype(str) == spec["station_city"]].copy()
        city_station = city_station.dropna(subset=["经度", "纬度"])
        if city_station.empty:
            raise RuntimeError(f"{spec['city_label']} 城市站点列表为空")

        polygon, warn = _load_geojson_polygon(spec["geojson"])
        use_bbox_only = False
        if polygon is None:
            minx = float(city_station["经度"].min()) - 0.35
            maxx = float(city_station["经度"].max()) + 0.35
            miny = float(city_station["纬度"].min()) - 0.35
            maxy = float(city_station["纬度"].max()) + 0.35
            polygon = box(minx, miny, maxx, maxy)
            use_bbox_only = True

        sta_lons = city_station["经度"].to_numpy(dtype=float)
        sta_lats = city_station["纬度"].to_numpy(dtype=float)
        sta_ids = city_station["监测点编码"].astype(str).to_numpy()
        sta_names = city_station["监测点名称"].astype(str).to_numpy()
        p_minx, p_miny, p_maxx, p_maxy = polygon.bounds

        day_count = 0
        for date_str in sorted(station_files.keys()):
            yyyy = int(date_str[:4])
            if yyyy not in years:
                continue

            day_df_raw = pd.read_csv(station_files[date_str])
            day_df = _normalize_station_day_df(day_df_raw)
            day_df = day_df.dropna(subset=["lat", "lon"]).copy()

            # 先用 bbox 过滤大部分无关网格，再做 polygon 判断
            day_city = day_df[
                (day_df["lon"] >= p_minx)
                & (day_df["lon"] <= p_maxx)
                & (day_df["lat"] >= p_miny)
                & (day_df["lat"] <= p_maxy)
            ].copy()
            if day_city.empty:
                continue
            if not use_bbox_only:
                in_poly = day_city.apply(
                    lambda r: polygon.contains(Point(float(r["lon"]), float(r["lat"])))
                    or polygon.touches(Point(float(r["lon"]), float(r["lat"]))),
                    axis=1,
                )
                day_city = day_city[in_poly].copy()
            if day_city.empty:
                continue
            day_city = day_city.reset_index(drop=True)

            grid_lats = day_city["lat"].to_numpy(dtype=float)
            grid_lons = day_city["lon"].to_numpy(dtype=float)
            # 网格点映射最近监测站
            d2 = (grid_lats[:, None] - sta_lats[None, :]) ** 2 + (grid_lons[:, None] - sta_lons[None, :]) ** 2
            idx = np.argmin(d2, axis=1)
            nearest_km = np.sqrt(np.take_along_axis(d2, idx[:, None], axis=1).reshape(-1)) * 111.0

            day_city["date"] = pd.to_datetime(date_str, format="%Y%m%d").strftime("%Y-%m-%d")
            day_city["city"] = spec["city_label"]
            day_city["station_id"] = sta_ids[idx]
            day_city["district"] = spec["city_label"]
            day_city["street"] = sta_names[idx]

            sat_path = sat_files.get(date_str)
            if sat_path is not None:
                sat_vals = _sample_satellite_for_points(
                    sat_path,
                    day_city["lat"].to_numpy(dtype=float),
                    day_city["lon"].to_numpy(dtype=float),
                )
                day_city["satellite_pm25"] = sat_vals
            else:
                day_city["satellite_pm25"] = np.nan

            day_city["nearest_distance"] = nearest_km
            day_city["nearest_lat"] = sta_lats[idx]
            day_city["nearest_lon"] = sta_lons[idx]

            day_city = _reorder_like_urumqi(day_city)

            out_fp = city_dir / f"chinavis_{date_str}_{city_key}.csv"
            day_city.to_csv(out_fp, index=False)
            day_count += 1

        results.append(
            CityBuildResult(
                city_key=city_key,
                city_label=spec["city_label"],
                station_count=len(city_station),
                day_files=day_count,
                split_warning=warn,
            )
        )

    return results


def _collect_aligned_meta(aligned_root: Path):
    rows = []
    for city_key in CITY_SPECS.keys():
        for fp in sorted((aligned_root / city_key).glob("*.csv")):
            m = re.search(r"(\d{8})", fp.name)
            if not m:
                continue
            d = pd.to_datetime(m.group(1), format="%Y%m%d")
            rows.append({"city": city_key, "date": d, "path": fp})
    if not rows:
        raise RuntimeError("aligned_daily 为空，无法切分")
    return pd.DataFrame(rows).sort_values(["date", "city"]).reset_index(drop=True)


def validate_daily_completeness(aligned_root: Path, years: List[int]) -> Dict[str, List[str]]:
    start = pd.Timestamp(min(years), 1, 1)
    end = pd.Timestamp(max(years), 12, 31)
    expected = set(pd.date_range(start, end, freq="D").strftime("%Y%m%d").tolist())
    missing_by_city: Dict[str, List[str]] = {}
    for city_key in CITY_SPECS.keys():
        files = sorted((aligned_root / city_key).glob("*.csv"))
        got = set()
        for fp in files:
            m = re.search(r"(\d{8})", fp.name)
            if m:
                got.add(m.group(1))
        miss = sorted(expected - got)
        missing_by_city[city_key] = miss
    return missing_by_city


def build_loco_splits(aligned_root: Path, exp_root: Path):
    meta = _collect_aligned_meta(aligned_root)

    for holdout in CITY_SPECS.keys():
        exp_dir = exp_root / f"loco_{holdout}"
        for split in ["train", "val", "test"]:
            if (exp_dir / split).exists():
                shutil.rmtree(exp_dir / split)

        train_pool = meta[meta["city"] != holdout].copy().sort_values("date")
        test_pool = meta[meta["city"] == holdout].copy().sort_values("date")

        uniq_dates = sorted(train_pool["date"].dt.strftime("%Y-%m-%d").unique())
        cut = int(len(uniq_dates) * 0.85)
        train_dates = set(uniq_dates[:cut])
        val_dates = set(uniq_dates[cut:])

        for _, r in train_pool.iterrows():
            split = "train" if r["date"].strftime("%Y-%m-%d") in train_dates else "val"
            year = str(r["date"].year)
            dst = exp_dir / split / year / r["path"].name
            _safe_link_or_copy(Path(r["path"]), dst)

        for _, r in test_pool.iterrows():
            year = str(r["date"].year)
            dst = exp_dir / "test" / year / r["path"].name
            _safe_link_or_copy(Path(r["path"]), dst)


def _run_python_snippet(snippet: str, workdir: Path):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["KMP_INIT_AT_FORK"] = "FALSE"
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"命令失败 (cwd={workdir})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def run_model_train_and_infer(model_name: str, base_dir: Path, save_dir: Path, epochs: int, patience: int, batch_size: int, seq_len: int):
    save_dir.mkdir(parents=True, exist_ok=True)

    if model_name == "base":
        workdir = ROOT / "model"
        snippet = f'''
import sys
import config, train, interface
config.cfg.base_dir = r"{base_dir}"
config.cfg.save_dir = r"{save_dir}"
config.cfg.checkpoints_dir = r"{save_dir}"
config.cfg.best_model_path = r"{save_dir / 'best_model.pt'}"
config.cfg.pipeline_path = r"{save_dir / 'pipeline.pkl'}"
config.cfg.epochs = {epochs}
config.cfg.early_stop_patience = {patience}
config.cfg.batch_size = {batch_size}
config.cfg.num_workers = 0
config.cfg.seq_len = {seq_len}
config.cfg.seq_length = {seq_len}
train.cfg = config.cfg
interface.cfg = config.cfg
train.main()
sys.argv=['interface.py','--split','test']
interface.main()
'''
        _run_python_snippet(snippet, workdir)

    elif model_name == "embedding":
        workdir = ROOT / "model" / "Embedding"
        snippet = f'''
import sys
import config, train, interface
config.cfg.base_dir = r"{base_dir}"
config.cfg.save_dir = r"{save_dir}"
config.cfg.checkpoints_dir = r"{save_dir}"
config.cfg.best_model_path = r"{save_dir / 'best_model.pt'}"
config.cfg.pipeline_path = r"{save_dir / 'pipeline.pkl'}"
config.cfg.epochs = {epochs}
config.cfg.early_stop_patience = {patience}
config.cfg.batch_size = {batch_size}
config.cfg.num_workers = 0
config.cfg.seq_len = {seq_len}
config.cfg.seq_length = {seq_len}
train.cfg = config.cfg
interface.cfg = config.cfg
train.main()
sys.argv=['interface.py','--split','test']
interface.main()
'''
        _run_python_snippet(snippet, workdir)

    elif model_name == "tcn":
        workdir = ROOT / "model" / "cnn-lstm"
        snippet = f'''
import sys
import config, train, interface
config.cfg.model_name = 'tcn'
config.cfg.base_dir = r"{base_dir}"
config.cfg.save_dir = r"{save_dir}"
config.cfg.checkpoints_dir = r"{save_dir}"
config.cfg.best_model_path = r"{save_dir / 'best_model.pt'}"
config.cfg.pipeline_path = r"{save_dir / 'pipeline.pkl'}"
config.cfg.epochs = {epochs}
config.cfg.early_stop_patience = {patience}
config.cfg.batch_size = {batch_size}
config.cfg.num_workers = 0
config.cfg.seq_len = {seq_len}
config.cfg.seq_length = {seq_len}
train.cfg = config.cfg
interface.cfg = config.cfg
train.main()
sys.argv=['interface.py','--split','test']
interface.main()
'''
        _run_python_snippet(snippet, workdir)
    else:
        raise ValueError(model_name)


def evaluate_prediction_csv(csv_path: Path) -> Dict[str, float]:
    df = pd.read_csv(csv_path)
    if "pm2.5_pred" not in df.columns or "pm2.5_true" not in df.columns:
        raise RuntimeError(f"预测文件缺少列: {csv_path}")
    valid = df["pm2.5_pred"].notna() & df["pm2.5_true"].notna()
    d = df.loc[valid].copy()
    if d.empty:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan}

    y = d["pm2.5_true"].to_numpy(float)
    p = d["pm2.5_pred"].to_numpy(float)
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    denom = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum((y - p) ** 2) / denom) if denom > 0 else np.nan
    return {"n": int(len(d)), "mae": mae, "rmse": rmse, "r2": r2}


def run_loco_training(exp_root: Path, out_root: Path, models: List[str], epochs: int, patience: int, batch_size: int, seq_len: int):
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []

    for holdout in CITY_SPECS.keys():
        base_dir = exp_root / f"loco_{holdout}"
        for model_name in models:
            save_dir = out_root / holdout / model_name
            print(f"\\n[RUN] holdout={holdout} model={model_name}")
            run_model_train_and_infer(model_name, base_dir, save_dir, epochs, patience, batch_size, seq_len)
            pred_csv = save_dir / "test_predictions_full.csv"
            metrics = evaluate_prediction_csv(pred_csv)
            rows.append(
                {
                    "holdout_city": holdout,
                    "model": model_name,
                    **metrics,
                    "pred_csv": str(pred_csv),
                }
            )

    metrics_df = pd.DataFrame(rows)
    metrics_csv = out_root / "metrics_loco.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    summary_md = out_root / "summary_loco.md"
    with summary_md.open("w", encoding="utf-8") as f:
        f.write("# 2016-2018 三城市泛化性实验（LOCO）\n\n")
        f.write("- 实验城市: 广州 / 成都 / 乌鲁木齐\n")
        f.write("- 协议: Leave-One-City-Out（留一城做测试）\n")
        f.write("- 模型: " + ", ".join(models) + "\n\n")
        f.write(metrics_df.sort_values(["holdout_city", "rmse"]).to_markdown(index=False))
        f.write("\n")

    print(f"[DONE] metrics -> {metrics_csv}")
    print(f"[DONE] summary -> {summary_md}")


def main():
    args = parse_args()

    exp_base = DATA_DIR / "generalization_exp"
    out_base = DATA_DIR / "generalization_results"

    aligned_root = exp_base / "aligned_daily"

    if not args.skip_build:
        print("[1/3] 构建三城市对齐数据")
        results = build_aligned_city_data(args.years, exp_base)
        for r in results:
            print(
                f"- {r.city_label}: stations={r.station_count}, day_files={r.day_files}, "
                f"warning={r.split_warning}"
            )

        print("[2/3] 生成 LOCO 切分")
        build_loco_splits(aligned_root, exp_base)

        miss = validate_daily_completeness(aligned_root, args.years)
        for ck, arr in miss.items():
            print(f"- completeness {ck}: missing_days={len(arr)}")

        report = out_base / "build_report.txt"
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("w", encoding="utf-8") as f:
            f.write("三城市数据构建报告\n")
            f.write(f"years={args.years}\n")
            for r in results:
                f.write(
                    f"{r.city_label}: stations={r.station_count}, day_files={r.day_files}, warning={r.split_warning}\n"
                )
            f.write("\n日期完整性检查:\n")
            for ck, arr in miss.items():
                f.write(f"{ck}: missing_days={len(arr)}\n")
                if arr:
                    f.write("  missing_examples=" + ",".join(arr[:20]) + "\n")
        print(f"[DONE] build report -> {report}")

    if not args.skip_train:
        print("[3/3] 训练与推理")
        run_loco_training(
            exp_base,
            out_base,
            models=args.models,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
        )


if __name__ == "__main__":
    main()
