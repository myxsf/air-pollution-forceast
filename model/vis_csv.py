# urumqi_pattern_storyboard.py
# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path


# ============================================================
# Config（只改这里）
# ============================================================
@dataclass
class Config:
    # ---- Input ----
    pred_csv_path: str = "/Users/xiangzai/Desktop/中科院/final/model/ensemble/test_predictions_ensemble.csv"
    geojson_path: str = "/Users/xiangzai/Desktop/中科院/final/data/乌鲁木齐市.json"
    out_dir: str = "/Users/xiangzai/Desktop/中科院/final/data/best_episode_out2"

    # ---- Columns ----
    date_col: str = "date"
    station_col: str = "station_id"
    lat_col: str = "lat"
    lon_col: str = "lon"
    true_col_candidates: Tuple[str, ...] = ("pm2.5_true", "pm25_true", "PM2.5", "true")
    pred_col_candidates: Tuple[str, ...] = ("pm25_pred_ensemble", "pm2.5_pred", "pm25_pred", "pred")

    # ---- Daily aggregation ----
    station_daily_agg: str = "mean"

    # ---- Plume definition (station-based, robust) ----
    plume_q: float = 0.70  # plume = top(1-q) stations by USED each day (here top30%)
    min_stations_per_day: int = 4  # station-based method can work with fewer; set small to keep days

    # ---- Main-pattern modeling ----
    cluster_k: int = 4          # k-means clusters on (dx,dy,dr) features
    random_seed: int = 42

    # 主模式一致性约束（防“矛盾日”）
    max_angle_diff_deg: float = 35.0      # 代表日与主模式方向差不得超过这个
    min_speed_quantile: float = 0.50      # 代表日速度至少在全体中位数以上
    max_abs_radius_delta_km: float = 999  # 若你想限制扩散/收缩幅度可改小，例如 10

    # ---- Frame selection ----
    n_frames: int = 12
    per_year_pick: int = 2
    years: Tuple[int, ...] = (2013, 2014, 2015, 2016, 2017, 2018)

    # ---- Mapping / Grid for plotting (only selected days) ----
    grid_size: int = 320
    zmax: float = 300.0
    idw_power: float = 2.0
    bbox_pad_ratio: float = 0.03
    smooth: bool = True
    smooth_sigma: float = 1.6
    interpolation: str = "bicubic"
    dpi: int = 190

    # ---- Output ----
    save_used_single: bool = True
    save_storyboard: bool = True
    storyboard_cols: int = 4  # 12 frames => 3 rows x 4 cols
    save_side_by_side: bool = False  # 需要 true/pred 对比再开


# ============================================================
# Geometry helpers
# ============================================================
def _extract_polygons_from_geojson(geo: Dict[str, Any]) -> List[np.ndarray]:
    polys: List[np.ndarray] = []

    def handle_geom(geom: Dict[str, Any]):
        if not geom:
            return
        gtype = geom.get("type")
        coords = geom.get("coordinates")

        if gtype == "Polygon":
            if coords and len(coords) > 0:
                ring = coords[0]
                polys.append(np.array([(float(x), float(y)) for x, y in ring], dtype=float))
        elif gtype == "MultiPolygon":
            for poly in coords or []:
                if poly and len(poly) > 0:
                    ring = poly[0]
                    polys.append(np.array([(float(x), float(y)) for x, y in ring], dtype=float))

    gtype = geo.get("type")
    if gtype == "FeatureCollection":
        for feat in geo.get("features", []):
            handle_geom(feat.get("geometry"))
    elif gtype == "Feature":
        handle_geom(geo.get("geometry"))
    else:
        handle_geom(geo)
    return polys


def load_city_boundary(geojson_path: str) -> Tuple[List[Path], Tuple[float, float, float, float], Dict[str, Any]]:
    if not os.path.exists(geojson_path):
        raise FileNotFoundError(f"GeoJSON not found: {geojson_path}")
    with open(geojson_path, "r", encoding="utf-8") as f:
        geo = json.load(f)
    rings = _extract_polygons_from_geojson(geo)
    paths = [Path(r) for r in rings if r.shape[0] >= 3]
    if not paths:
        raise RuntimeError("No valid polygon in geojson.")
    lon_all = np.concatenate([p.vertices[:, 0] for p in paths])
    lat_all = np.concatenate([p.vertices[:, 1] for p in paths])
    bbox = (float(lon_all.min()), float(lat_all.min()), float(lon_all.max()), float(lat_all.max()))
    return paths, bbox, geo


def points_in_city(lon: np.ndarray, lat: np.ndarray, paths: List[Path]) -> np.ndarray:
    pts = np.stack([lon, lat], axis=1)
    mask = np.zeros((pts.shape[0],), dtype=bool)
    for p in paths:
        mask |= p.contains_points(pts)
    return mask


# ============================================================
# Math helpers
# ============================================================
def haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    p1 = math.radians(lat1); p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))


def angle_deg_from_dxdy(dx_km: float, dy_km: float) -> float:
    ang = math.degrees(math.atan2(dy_km, dx_km))
    if ang < 0:
        ang += 360.0
    return ang


def angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


# ============================================================
# Data loading
# ============================================================
def detect_col(df: pd.DataFrame, candidates: Tuple[str, ...], name: str) -> str:
    cols = set(df.columns)
    for c in candidates:
        if c in cols:
            return c
    for c in df.columns:
        if name in c.lower():
            return c
    raise RuntimeError(f"Cannot detect {name} column from candidates: {candidates}")


def load_daily_station_df(cfg: Config) -> Tuple[pd.DataFrame, str, str]:
    df = pd.read_csv(cfg.pred_csv_path)
    if cfg.date_col not in df.columns:
        raise RuntimeError(f"CSV missing date_col={cfg.date_col}")

    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], errors="coerce")
    df = df.dropna(subset=[cfg.date_col, cfg.station_col, cfg.lat_col, cfg.lon_col]).copy()

    true_col = detect_col(df, cfg.true_col_candidates, "true")
    pred_col = detect_col(df, cfg.pred_col_candidates, "pred")

    df[true_col] = pd.to_numeric(df[true_col], errors="coerce")
    df[pred_col] = pd.to_numeric(df[pred_col], errors="coerce")

    df["date_day"] = df[cfg.date_col].dt.date
    agg_func = cfg.station_daily_agg

    g = df.groupby(["date_day", cfg.station_col], as_index=False).agg(
        {cfg.lat_col: "first", cfg.lon_col: "first", true_col: agg_func, pred_col: agg_func}
    )

    g["pm25_used"] = g[pred_col].copy()
    m = g["pm25_used"].isna()
    g.loc[m, "pm25_used"] = g.loc[m, true_col]

    return g, true_col, pred_col


# ============================================================
# Station-based plume metrics (robust)
# ============================================================
def station_plume_metrics_one_day(
    dday: pd.DataFrame,
    cfg: Config,
) -> Optional[Dict[str, Any]]:
    d = dday.dropna(subset=[cfg.lat_col, cfg.lon_col, "pm25_used"]).copy()
    if d.shape[0] < cfg.min_stations_per_day:
        return None

    vals = d["pm25_used"].astype(float).to_numpy()
    qthr = float(np.quantile(vals, cfg.plume_q))
    plume = d[vals >= qthr].copy()
    if plume.empty:
        return None

    w = plume["pm25_used"].astype(float).to_numpy()
    lats = plume[cfg.lat_col].astype(float).to_numpy()
    lons = plume[cfg.lon_col].astype(float).to_numpy()
    ws = float(np.sum(w))
    if not np.isfinite(ws) or ws <= 0:
        return None
    clat = float(np.sum(lats * w) / ws)
    clon = float(np.sum(lons * w) / ws)

    ds = np.array([haversine_km(clat, clon, float(a), float(b)) for a, b in zip(lats, lons)], dtype=float)
    radius_km = float(np.sqrt(np.mean(ds**2))) if ds.size else float("nan")

    out = {
        "used_mean": float(np.nanmean(vals)),
        "used_p50": float(np.nanquantile(vals, 0.50)),
        "used_p90": float(np.nanquantile(vals, 0.90)),
        "plume_thr": qthr,
        "plume_station_ratio": float(len(plume) / len(d)),
        "cent_lat": clat,
        "cent_lon": clon,
        "radius_km": radius_km,
    }
    return out


def build_daily_metrics_station_based(cfg: Config, df_daily: pd.DataFrame) -> pd.DataFrame:
    days = sorted(df_daily["date_day"].unique())
    recs: List[Dict[str, Any]] = []
    for day in days:
        dday = df_daily[df_daily["date_day"] == day]
        m = station_plume_metrics_one_day(dday, cfg)
        if m is None:
            continue
        m["date"] = pd.to_datetime(str(day))
        m["date_str"] = pd.to_datetime(str(day)).strftime("%Y-%m-%d")
        m["year"] = int(pd.to_datetime(str(day)).year)
        recs.append(m)

    met = pd.DataFrame(recs).sort_values("date").reset_index(drop=True)

    met["dx_km"] = np.nan
    met["dy_km"] = np.nan
    met["speed_km"] = np.nan
    met["angle_deg"] = np.nan
    met["radius_delta_km"] = np.nan

    for i in range(1, len(met)):
        p = met.iloc[i - 1]
        c = met.iloc[i]

        mean_lat = float((p["cent_lat"] + c["cent_lat"]) / 2.0)
        dx = haversine_km(mean_lat, float(p["cent_lon"]), mean_lat, float(c["cent_lon"]))
        if float(c["cent_lon"]) < float(p["cent_lon"]):
            dx = -dx

        dy = haversine_km(float(p["cent_lat"]), float(p["cent_lon"]), float(c["cent_lat"]), float(p["cent_lon"]))
        if float(c["cent_lat"]) < float(p["cent_lat"]):
            dy = -dy

        met.loc[i, "dx_km"] = dx
        met.loc[i, "dy_km"] = dy
        sp = float(math.sqrt(dx*dx + dy*dy))
        met.loc[i, "speed_km"] = sp
        met.loc[i, "angle_deg"] = angle_deg_from_dxdy(dx, dy)
        met.loc[i, "radius_delta_km"] = float(c["radius_km"] - p["radius_km"])

    os.makedirs(cfg.out_dir, exist_ok=True)
    met.to_csv(os.path.join(cfg.out_dir, "daily_metrics_station_based.csv"), index=False, encoding="utf-8-sig")
    return met


# ============================================================
# KMeans (no sklearn dependency)
# ============================================================
def kmeans_simple(X: np.ndarray, k: int, seed: int = 0, iters: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.choice(n, size=min(k, n), replace=False)
    C = X[idx].copy()

    for _ in range(iters):
        d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        lab = np.argmin(d2, axis=1)

        C_new = C.copy()
        for j in range(C.shape[0]):
            pts = X[lab == j]
            if len(pts) > 0:
                C_new[j] = pts.mean(axis=0)
        if np.allclose(C_new, C, atol=1e-6):
            break
        C = C_new
    return lab, C


def find_main_pattern(cfg: Config, met: pd.DataFrame) -> Tuple[Dict[str, Any], pd.DataFrame]:
    m2 = met.dropna(subset=["dx_km", "dy_km", "radius_delta_km"]).copy()
    if len(m2) < 50:
        raise RuntimeError(f"Too few valid days for clustering: {len(m2)}")

    X = m2[["dx_km", "dy_km", "radius_delta_km"]].to_numpy(dtype=float)
    med = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - med), axis=0) + 1e-6
    Xs = (X - med) / mad

    lab, _ = kmeans_simple(Xs, k=cfg.cluster_k, seed=cfg.random_seed, iters=150)
    m2["cluster"] = lab.astype(int)

    counts = m2["cluster"].value_counts().to_dict()
    main_cluster = int(max(counts.items(), key=lambda kv: kv[1])[0])

    angs = m2.loc[m2["cluster"] == main_cluster, "angle_deg"].dropna().to_numpy(dtype=float)
    rad = np.deg2rad(angs)
    mean_ang = float(np.rad2deg(math.atan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))))
    if mean_ang < 0:
        mean_ang += 360.0

    met2 = met.merge(m2[["date", "cluster"]], on="date", how="left")

    pattern = {
        "pattern_key": "main_cluster",
        "pattern_name": "主模式（全期最常见 plume 演化类型）",
        "cluster_k": int(cfg.cluster_k),
        "main_cluster": int(main_cluster),
        "cluster_counts": {str(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: kv[0])},
        "main_cluster_days": int(counts.get(main_cluster, 0)),
        "main_angle_deg_mean": float(mean_ang),
        "used_rule": "pm25_used = pred first; if pred is NaN then fallback to true",
        "plume_definition": f"plume(station) = stations with USED >= quantile({cfg.plume_q}) that day",
        "why": "主模式=聚类后样本量最多的簇（最常见日尺度演化）",
    }
    return pattern, met2


# ============================================================
# Pick frames (2 per year) with NO contradiction
# ============================================================
def pick_frames_year_balanced(cfg: Config, met: pd.DataFrame, pattern: Dict[str, Any]) -> pd.DataFrame:
    main_cluster = int(pattern["main_cluster"])
    main_angle = float(pattern["main_angle_deg_mean"])

    m = met.copy()
    m["angle_diff_to_main"] = np.nan
    ok = m["angle_deg"].notna()
    m.loc[ok, "angle_diff_to_main"] = m.loc[ok, "angle_deg"].apply(lambda a: angle_diff_deg(float(a), main_angle))

    speed_thr = float(m["speed_km"].dropna().quantile(cfg.min_speed_quantile)) if m["speed_km"].notna().any() else 0.0

    cand = m.copy()
    cand = cand[cand["cluster"] == main_cluster]
    cand = cand[cand["angle_diff_to_main"].notna() & (cand["angle_diff_to_main"] <= cfg.max_angle_diff_deg)]
    cand = cand[cand["speed_km"].notna() & (cand["speed_km"] >= speed_thr)]
    cand = cand[cand["radius_delta_km"].notna() & (cand["radius_delta_km"].abs() <= cfg.max_abs_radius_delta_km)]

    if cand.empty:
        cand = m.copy()
        cand = cand[cand["angle_diff_to_main"].notna() & (cand["angle_diff_to_main"] <= cfg.max_angle_diff_deg)]
        cand = cand[cand["speed_km"].notna() & (cand["speed_km"] >= speed_thr)]

    cand["pick_score"] = (
        (cand["speed_km"].fillna(0) / (cand["speed_km"].median() + 1e-6)) +
        (cand["used_p90"].fillna(0) / (cand["used_p90"].median() + 1e-6)) -
        (cand["angle_diff_to_main"].fillna(999) / (cfg.max_angle_diff_deg + 1e-6))
    )

    picks: List[pd.Series] = []
    for y in cfg.years:
        sub = cand[cand["year"] == y].sort_values("pick_score", ascending=False)
        if sub.empty:
            continue
        chosen = []
        for _, r in sub.iterrows():
            if len(chosen) >= cfg.per_year_pick:
                break
            d = pd.to_datetime(r["date"])
            if all(abs((d - pd.to_datetime(c["date"])).days) >= 21 for c in chosen):
                chosen.append(r)
        picks.extend(chosen)

    if len(picks) < cfg.n_frames:
        left = cfg.n_frames - len(picks)
        used_dates = set([pd.to_datetime(p["date"]).strftime("%Y-%m-%d") for p in picks])
        fill = cand.sort_values("pick_score", ascending=False)
        for _, r in fill.iterrows():
            ds = pd.to_datetime(r["date"]).strftime("%Y-%m-%d")
            if ds in used_dates:
                continue
            picks.append(r)
            used_dates.add(ds)
            if len(picks) >= cfg.n_frames:
                break

    out = pd.DataFrame(picks).copy()
    out = out.sort_values("date").reset_index(drop=True)
    out["tag"] = "year_balanced_consistent"
    return out.head(cfg.n_frames)


# ============================================================
# Error metrics on selected frames (station-level)
# ============================================================
def compute_error_on_frames(
    df_daily: pd.DataFrame,
    frames: pd.DataFrame,
    true_col: str,
    pred_col: str,
) -> Dict[str, Any]:
    dates = set(pd.to_datetime(frames["date"]).dt.date.tolist())
    sub = df_daily[df_daily["date_day"].isin(dates)].copy()
    sub = sub.dropna(subset=[true_col, pred_col])
    if sub.empty:
        return {"note": "No overlap rows with both true and pred on selected frames."}

    y = sub[true_col].astype(float).to_numpy()
    p = sub[pred_col].astype(float).to_numpy()
    err = p - y

    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))

    denom = np.maximum(np.abs(y), 1.0)
    mape = float(np.mean(np.abs(err) / denom)) * 100.0

    return {
        "n_rows_station_day": int(len(sub)),
        "MAE": mae,
        "RMSE": rmse,
        "Bias_mean_pred_minus_true": bias,
        "MAPE_%": mape,
    }


# ============================================================
# Grid / Plot (only for selected days)
# ============================================================
def idw(grid_lon, grid_lat, sta_lon, sta_lat, sta_val, power=2.0, eps=1e-12) -> np.ndarray:
    glon = grid_lon[:, None]
    glat = grid_lat[:, None]
    slon = sta_lon[None, :]
    slat = sta_lat[None, :]
    d2 = (glon - slon) ** 2 + (glat - slat) ** 2
    d2 = np.maximum(d2, eps)
    w = 1.0 / (d2 ** (power / 2.0))
    num = np.sum(w * sta_val[None, :], axis=1)
    den = np.sum(w, axis=1)
    return num / den


def gaussian_smooth_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    try:
        from scipy.ndimage import gaussian_filter  # type: ignore
        return gaussian_filter(arr, sigma=float(sigma), mode="nearest")
    except Exception:
        k = max(1, int(round(sigma * 2)))
        ker = np.ones((2*k+1, 2*k+1), dtype=float)
        ker /= ker.sum()
        ap = np.pad(arr, k, mode="edge")
        out = np.zeros_like(arr, dtype=float)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                out[i, j] = float(np.sum(ap[i:i+2*k+1, j:j+2*k+1] * ker))
        return out


def build_daily_grid(
    df_day: pd.DataFrame,
    value_col: str,
    paths: List[Path],
    bbox: Tuple[float, float, float, float],
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = df_day.dropna(subset=[cfg.lat_col, cfg.lon_col, value_col]).copy()
    if d.empty:
        raise RuntimeError("empty day data")

    sta_lon = d[cfg.lon_col].astype(float).to_numpy()
    sta_lat = d[cfg.lat_col].astype(float).to_numpy()
    sta_val = d[value_col].astype(float).to_numpy()

    min_lon, min_lat, max_lon, max_lat = bbox
    pad_lon = (max_lon - min_lon) * cfg.bbox_pad_ratio
    pad_lat = (max_lat - min_lat) * cfg.bbox_pad_ratio
    min_lon -= pad_lon; max_lon += pad_lon
    min_lat -= pad_lat; max_lat += pad_lat

    n = int(np.clip(cfg.grid_size, 80, 700))
    lon_lin = np.linspace(min_lon, max_lon, n)
    lat_lin = np.linspace(min_lat, max_lat, n)
    lon2d, lat2d = np.meshgrid(lon_lin, lat_lin)

    lon_f = lon2d.ravel()
    lat_f = lat2d.ravel()
    mask_in = points_in_city(lon_f, lat_f, paths)

    vals_in = idw(lon_f[mask_in], lat_f[mask_in], sta_lon, sta_lat, sta_val, power=cfg.idw_power)
    vals_in = np.clip(vals_in, 0.0, float(cfg.zmax))

    field = np.full_like(lon_f, np.nan, dtype=float)
    field[mask_in] = vals_in
    field2d = field.reshape(lon2d.shape)

    if cfg.smooth:
        nan_mask = np.isnan(field2d)
        filled = field2d.copy()
        filled[nan_mask] = 0.0
        sm = gaussian_smooth_2d(filled, sigma=cfg.smooth_sigma)
        sm[nan_mask] = np.nan
        field2d = sm

    return lon2d, lat2d, field2d


def _plot_field(ax, lon2d, lat2d, field, title: str, zmax: float, interpolation: str):
    im = ax.imshow(
        field,
        origin="lower",
        extent=[lon2d.min(), lon2d.max(), lat2d.min(), lat2d.max()],
        vmin=0,
        vmax=zmax,
        interpolation=interpolation,
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Lon"); ax.set_ylabel("Lat")
    return im


def _draw_arrow(ax, prev_row: Optional[pd.Series], cur_row: pd.Series):
    ax.scatter([cur_row["cent_lon"]], [cur_row["cent_lat"]], s=22, c="red", zorder=5)
    if prev_row is None:
        return
    ax.annotate(
        "",
        xy=(cur_row["cent_lon"], cur_row["cent_lat"]),
        xytext=(prev_row["cent_lon"], prev_row["cent_lat"]),
        arrowprops=dict(arrowstyle="->", lw=2.0, color="red"),
    )


def render_one_day_used(
    cfg: Config,
    day: pd.Timestamp,
    df_daily: pd.DataFrame,
    paths: List[Path],
    bbox: Tuple[float, float, float, float],
    met: pd.DataFrame,
):
    day_key = day.date()
    dday = df_daily[df_daily["date_day"] == day_key].copy()
    if dday.empty:
        return None

    lon2d, lat2d, f_used = build_daily_grid(dday, "pm25_used", paths, bbox, cfg)

    row = met[met["date"] == day]
    if row.empty:
        return None
    cur = row.iloc[0]
    idx = int(row.index[0])
    prev = met.iloc[idx - 1] if idx - 1 >= 0 else None

    fig, ax = plt.subplots(1, 1, figsize=(6.3, 6.3), constrained_layout=True)
    im = _plot_field(ax, lon2d, lat2d, f_used, f"Urumqi PM2.5 (USED) | {day.strftime('%Y-%m-%d')}", cfg.zmax, cfg.interpolation)
    _draw_arrow(ax, prev, cur)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02); cb.set_label("μg/m³")
    out_path = os.path.join(cfg.out_dir, f"{day.strftime('%Y-%m-%d')}_used.png")
    fig.savefig(out_path, dpi=cfg.dpi)
    plt.close(fig)
    return out_path


def render_storyboard(cfg: Config, frames: pd.DataFrame) -> Optional[str]:
    if frames.empty:
        return None
    n = len(frames)
    cols = int(cfg.storyboard_cols)
    rows = int(math.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 4.2), constrained_layout=True)
    axes = np.array(axes).reshape(rows, cols)

    for i in range(rows * cols):
        r = i // cols
        c = i % cols
        ax = axes[r, c]
        ax.axis("off")
        if i >= n:
            continue
        day = frames.iloc[i]["date"].strftime("%Y-%m-%d")
        img_path = os.path.join(cfg.out_dir, f"{day}_used.png")
        if not os.path.exists(img_path):
            continue
        img = plt.imread(img_path)
        ax.imshow(img)
        ax.set_title(day, fontsize=11)

    fig.suptitle(f"Urumqi PM2.5 Evolution Storyboard (USED) | {n} frames (consistent)", fontsize=16)
    out_path = os.path.join(cfg.out_dir, "storyboard_used.png")
    fig.savefig(out_path, dpi=cfg.dpi)
    plt.close(fig)
    return out_path


# ============================================================
# JSON safe dump
# ============================================================
def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    return obj


# ============================================================
# main
# ============================================================
def main():
    cfg = Config()
    os.makedirs(cfg.out_dir, exist_ok=True)

    paths, bbox, _ = load_city_boundary(cfg.geojson_path)
    df_daily, true_col, pred_col = load_daily_station_df(cfg)

    met = build_daily_metrics_station_based(cfg, df_daily)

    print("=================================")
    print(f"Daily metrics rows (station-based): {met.shape[0]}")
    print(f"Date span: {met['date'].min()} -> {met['date'].max()}")
    print(f"true_col={true_col} pred_col={pred_col} (USED = pred优先，缺失用true)")
    print(f"plume_q={cfg.plume_q} cluster_k={cfg.cluster_k}")
    print("=================================")

    pattern, met2 = find_main_pattern(cfg, met)

    frames = pick_frames_year_balanced(cfg, met2, pattern)
    frames = frames.copy()
    frames["date_str"] = frames["date"].dt.strftime("%Y-%m-%d")
    frames.to_csv(os.path.join(cfg.out_dir, "best_pattern_frames.csv"), index=False, encoding="utf-8-sig")

    err = compute_error_on_frames(df_daily, frames, true_col, pred_col)

    img_paths = []
    for _, r in frames.iterrows():
        p = render_one_day_used(cfg, pd.to_datetime(r["date"]), df_daily, paths, bbox, met2)
        if p:
            img_paths.append(p)

    storyboard_path = None
    if cfg.save_storyboard:
        storyboard_path = render_storyboard(cfg, frames)

    out = {
        "pattern_info": pattern,
        "selection_constraints": {
            "max_angle_diff_deg": cfg.max_angle_diff_deg,
            "min_speed_quantile": cfg.min_speed_quantile,
            "max_abs_radius_delta_km": cfg.max_abs_radius_delta_km,
            "per_year_pick": cfg.per_year_pick,
            "n_frames": cfg.n_frames,
        },
        "error_on_selected_frames": err,
        "frames": frames.to_dict(orient="records"),
        "config_snapshot": {
            "pred_csv_path": cfg.pred_csv_path,
            "geojson_path": cfg.geojson_path,
            "plume_q": cfg.plume_q,
            "cluster_k": cfg.cluster_k,
            "n_frames": cfg.n_frames,
            "per_year_pick": cfg.per_year_pick,
            "grid_size": cfg.grid_size,
            "smooth_sigma": cfg.smooth_sigma,
        },
        "outputs": {
            "frames_csv": os.path.join(cfg.out_dir, "best_pattern_frames.csv"),
            "storyboard_png": storyboard_path,
            "single_day_png_count": len(img_paths),
        }
    }

    with open(os.path.join(cfg.out_dir, "best_pattern.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=json_safe)

    print("\n✅ DONE")
    print("Output folder:", os.path.abspath(cfg.out_dir))
    print(" - daily_metrics_station_based.csv（全期每天的 plume 指标）")
    print(" - best_pattern_frames.csv（每年2天、与主模式一致的代表帧）")
    print(" - best_pattern.json（主模式+约束+误差+帧清单）")
    print(" - YYYY-MM-DD_used.png（仅代表日出图）")
    if storyboard_path:
        print(" - storyboard_used.png（拼图）")


if __name__ == "__main__":
    main()