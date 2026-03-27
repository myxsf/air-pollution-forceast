import os
import json
from datetime import datetime
from typing import Dict, Any, List, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import cfg

# ✅ 用 matplotlib.path 做多边形包含判断（不依赖 shapely）
from matplotlib.path import Path

# ============================
#   基本配置
# ============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PRED_DIR = os.path.join(BASE_DIR, "Embedding", "checkpoints2")

TEST_CSV = os.path.join(PRED_DIR, "test_predictions_full.csv")
FULL_CSV = os.path.join(PRED_DIR, "full_predictions_full.csv")

PM25_TRUE_COL = "pm2.5_true"
PM25_PRED_COL = "pm2.5_pred"
DATE_COL = "date"
STATION_COL = "station_id"
LAT_COL = "lat"
LON_COL = "lon"
DISTRICT_COL = "district"
STREET_COL = "street"

HIGH_THR = getattr(cfg, "high_pm25_threshold", 150.0)

# ✅ 乌鲁木齐市 geojson（兼容新旧工程目录）
_GEOJSON_CANDIDATES = [
    os.path.abspath(os.path.join(BASE_DIR, "..", "data", "乌鲁木齐市.json")),
    os.path.abspath(os.path.join(BASE_DIR, "..", "data", "乌鲁木齐市.geojson")),
    os.path.join("/Users/xiangzai/Desktop/中科院/final/", "data", "乌鲁木齐市.json"),
    os.path.join("/Users/xiangzai/Desktop/中科院/final/", "data", "乌鲁木齐市.geojson"),
]
GEOJSON_PATH = next((p for p in _GEOJSON_CANDIDATES if os.path.exists(p)), _GEOJSON_CANDIDATES[0])

print("===== CSV Path Check =====")
print("TEST_CSV =", TEST_CSV, "exists?", os.path.exists(TEST_CSV))
print("FULL_CSV =", FULL_CSV, "exists?", os.path.exists(FULL_CSV))
print("GEOJSON_PATH =", GEOJSON_PATH, "exists?", os.path.exists(GEOJSON_PATH))
print("==========================")


# ============================
#   工具函数
# ============================

def load_predictions(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"[Warning] CSV not found: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    return df


DATASETS: Dict[str, pd.DataFrame] = {
    "test": load_predictions(TEST_CSV),
    "full": load_predictions(FULL_CSV),
}


def safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except Exception:
        return None
    if not np.isfinite(f):
        return None
    return float(f)


def safe_float_list(series: pd.Series) -> List[Any]:
    return [safe_float(v) for v in series.tolist()]


def compute_summary(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty or PM25_TRUE_COL not in df.columns or PM25_PRED_COL not in df.columns:
        return {"has_data": False, "n_samples": 0}

    valid = df[PM25_PRED_COL].notna() & df[PM25_TRUE_COL].notna()
    if valid.sum() == 0:
        return {"has_data": False, "n_samples": int(len(df))}

    y_true = df.loc[valid, PM25_TRUE_COL].to_numpy(dtype=float)
    y_pred = df.loc[valid, PM25_PRED_COL].to_numpy(dtype=float)

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else None

    mask_high = y_true >= HIGH_THR
    if mask_high.sum() > 0:
        y_true_h = y_true[mask_high]
        y_pred_h = y_pred[mask_high]
        mae_h = float(np.mean(np.abs(y_true_h - y_pred_h)))
        rmse_h = float(np.sqrt(np.mean((y_true_h - y_pred_h) ** 2)))
        denom_h = np.sum((y_true_h - np.mean(y_true_h)) ** 2)
        r2_h = float(1.0 - np.sum((y_true_h - y_pred_h) ** 2) / denom_h) if denom_h > 0 else None
    else:
        mae_h = rmse_h = r2_h = None

    if DATE_COL in df.columns:
        date_valid = df[DATE_COL].dropna()
        if len(date_valid) > 0:
            dmin = date_valid.min()
            dmax = date_valid.max()
            date_min = dmin.strftime("%Y-%m-%d")
            date_max = dmax.strftime("%Y-%m-%d")
        else:
            date_min = date_max = None
    else:
        date_min = date_max = None

    return {
        "has_data": True,
        "n_samples": int(len(df)),
        "overall": {"mae": mae, "rmse": rmse, "r2": r2},
        "high": {"mae": mae_h, "rmse": rmse_h, "r2": r2_h, "thr": HIGH_THR},
        "date_min": date_min,
        "date_max": date_max,
    }


SUMMARY = {mode: compute_summary(df) for mode, df in DATASETS.items()}


def get_mode(mode: str) -> str:
    return mode if mode in DATASETS else "test"


def slice_df_by_station_and_date(df: pd.DataFrame, station_id: str, start: str, end: str) -> pd.DataFrame:
    if df.empty:
        return df
    df_sel = df.copy()
    if STATION_COL in df_sel.columns and station_id:
        df_sel = df_sel[df_sel[STATION_COL] == station_id]
    if DATE_COL in df_sel.columns:
        df_sel = df_sel.dropna(subset=[DATE_COL])
        s = datetime.strptime(start, "%Y-%m-%d")
        e = datetime.strptime(end, "%Y-%m-%d")
        df_sel = df_sel[(df_sel[DATE_COL] >= s) & (df_sel[DATE_COL] <= e)]
    return df_sel


# ============================
# ✅ geojson 读取与多边形 Path 缓存
# ============================

_GEO_CACHE: Dict[str, Any] = {
    "geojson": None,
    "paths": None,
    "bbox": None,   # (min_lon, min_lat, max_lon, max_lat)
    "center": None, # {lat, lon}
}

def _extract_polygons_from_geojson(geo: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
    """
    返回一组 polygon ring（外环），每个 ring 是 [(lon,lat), ...]
    支持 FeatureCollection / Feature / Polygon / MultiPolygon
    （洞 holes 这里不处理，效果足够用于“覆盖区域热力图”）
    """
    polys: List[List[Tuple[float, float]]] = []

    def handle_geom(geom: Dict[str, Any]):
        if not geom:
            return
        gtype = geom.get("type")
        coords = geom.get("coordinates")

        if gtype == "Polygon":
            # coords: [outer, hole1, hole2...]
            if coords and len(coords) > 0:
                ring = coords[0]
                polys.append([(float(x), float(y)) for x, y in ring])
        elif gtype == "MultiPolygon":
            # coords: [[outer,...], [outer,...], ...]
            for poly in coords or []:
                if poly and len(poly) > 0:
                    ring = poly[0]
                    polys.append([(float(x), float(y)) for x, y in ring])

    gtype = geo.get("type")
    if gtype == "FeatureCollection":
        for feat in geo.get("features", []):
            handle_geom(feat.get("geometry"))
    elif gtype == "Feature":
        handle_geom(geo.get("geometry"))
    else:
        handle_geom(geo)

    return polys


def _load_urumqi_geo():
    if _GEO_CACHE["geojson"] is not None:
        return

    if not os.path.exists(GEOJSON_PATH):
        print(f"[Warning] GeoJSON not found: {GEOJSON_PATH}")
        _GEO_CACHE["geojson"] = None
        _GEO_CACHE["paths"] = []
        _GEO_CACHE["bbox"] = None
        _GEO_CACHE["center"] = {"lat": 43.82, "lon": 87.6}
        return

    with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
        geo = json.load(f)

    polys = _extract_polygons_from_geojson(geo)
    paths: List[Path] = []
    all_lon = []
    all_lat = []
    for ring in polys:
        if len(ring) < 3:
            continue
        arr = np.array(ring, dtype=float)
        all_lon.append(arr[:, 0])
        all_lat.append(arr[:, 1])
        paths.append(Path(arr))

    if all_lon:
        lon_cat = np.concatenate(all_lon)
        lat_cat = np.concatenate(all_lat)
        min_lon, max_lon = float(lon_cat.min()), float(lon_cat.max())
        min_lat, max_lat = float(lat_cat.min()), float(lat_cat.max())
        center = {"lat": (min_lat + max_lat) / 2.0, "lon": (min_lon + max_lon) / 2.0}
        bbox = (min_lon, min_lat, max_lon, max_lat)
    else:
        center = {"lat": 43.82, "lon": 87.6}
        bbox = None

    _GEO_CACHE["geojson"] = geo
    _GEO_CACHE["paths"] = paths
    _GEO_CACHE["bbox"] = bbox
    _GEO_CACHE["center"] = center


def _points_in_city(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """
    返回布尔 mask：哪些点落在任意一个 polygon 内
    """
    _load_urumqi_geo()
    paths: List[Path] = _GEO_CACHE.get("paths") or []
    if not paths:
        return np.ones_like(lons, dtype=bool)

    pts = np.stack([lons, lats], axis=1)  # (n,2)  lon,lat
    mask = np.zeros((pts.shape[0],), dtype=bool)
    for p in paths:
        mask |= p.contains_points(pts)
    return mask


# ============================
# ✅ 热力图：按天聚合站点 + IDW 插值到全域网格
# ============================

def _get_daily_station_pred(df: pd.DataFrame, date: str) -> pd.DataFrame:
    """
    取某天数据，按站点聚合（mean），得到 65 个点：
    station_id, lat, lon, pred
    """
    if df.empty:
        return pd.DataFrame()

    if DATE_COL not in df.columns:
        return pd.DataFrame()

    target_date = datetime.strptime(date, "%Y-%m-%d").date()
    df_sel = df.dropna(subset=[DATE_COL, LAT_COL, LON_COL, PM25_PRED_COL])
    df_sel = df_sel[df_sel[DATE_COL].dt.date == target_date]
    if df_sel.empty:
        return pd.DataFrame()

    g = df_sel.groupby(STATION_COL, as_index=False).agg(
        {
            LAT_COL: "first",
            LON_COL: "first",
            PM25_PRED_COL: "mean",
        }
    )
    g = g.dropna(subset=[LAT_COL, LON_COL, PM25_PRED_COL])
    return g


def _idw_interpolate(
    grid_lon: np.ndarray,
    grid_lat: np.ndarray,
    sta_lon: np.ndarray,
    sta_lat: np.ndarray,
    sta_val: np.ndarray,
    power: float = 2.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    简单 IDW（欧氏距离 in degree）
    输出 grid_val
    """
    # (G,1) vs (1,S)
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


# ============================
#   站点污染统计（给大模型用）
# ============================

def compute_pollution_stats(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty or PM25_TRUE_COL not in df.columns:
        return {"has_data": False, "n_samples": 0}
    series = df[PM25_TRUE_COL].dropna().astype(float)
    if series.empty:
        return {"has_data": False, "n_samples": 0}
    arr = series.to_numpy()
    return {
        "has_data": True,
        "n_samples": int(len(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
        "pct_ge_35": float((arr >= 35).mean() * 100.0),
        "pct_ge_75": float((arr >= 75).mean() * 100.0),
        "pct_ge_150": float((arr >= 150).mean() * 100.0),
    }


# ============================
#   大模型相关（Qwen）
# ============================

QWEN_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen-plus")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "sk-33d578d1ecf841129861b779b91efde6")


class AIInsightRequest(BaseModel):
    mode: str = "test"
    station_id: str
    start: str
    end: str


def build_ai_prompt(mode: str, station_id: str, start: str, end: str, stats: Dict[str, Any]) -> str:
    mean_v = stats.get("mean")
    max_v = stats.get("max")
    min_v = stats.get("min")
    n = stats.get("n_samples", 0)
    p35 = stats.get("pct_ge_35")
    p75 = stats.get("pct_ge_75")
    p150 = stats.get("pct_ge_150")

    text = f"""
你是一名环境科学领域的研究人员，请用中文对某监测站点在选定时间段内的 PM2.5 污染情况做文字解读，方便直接写入科研报告。

数据说明：
- 城市：乌鲁木齐
- 站点：{station_id}
- 时间范围：{start} 至 {end}
- 有效小时样本数：{n} 个

基于小时级真值 PM2.5 数据的统计结果如下（全部单位均为 μg/m³）：
- 小时平均浓度：{mean_v} μg/m³
- 小时最小浓度：{min_v} μg/m³
- 小时最大浓度：{max_v} μg/m³
- PM2.5 ≥ 35 μg/m³ 的小时占比：{p35} %
- PM2.5 ≥ 75 μg/m³ 的小时占比：{p75} %
- PM2.5 ≥ 150 μg/m³ 的小时占比：{p150} %

请按照以下要求生成文字：
1. 先用 2~3 句话概括该时间段内该站点 PM2.5 的整体水平（偏低、正常、偏高或重污染等），并给出大致浓度范围（带单位 μg/m³）。
2. 描述污染过程的日内变化或阶段性特征，例如是否存在短时高值、持续性污染或快速清除等。
3. 结合 35/75/150 μg/m³ 阈值，给出该站点轻度、中度及重度污染出现频率的定性判断。
4. 简要讨论可能的成因或背景条件（可从冬夏季、采暖期、地形、气象扩散条件等角度合理推测，但不要过度臆测）。
5. 用 2~3 条项目符号，给出可以写入论文“结果与讨论”部分的简要结论。

注意：
- 全程使用规范、客观的学术表达。
- 所有出现的 PM2.5 数值请显式标注单位“μg/m³”。
- 不要讨论预测模型结构或误差，只围绕真实监测数据本身的污染水平与变化特征。
"""
    return text.strip()


def stream_qwen(prompt: str, fallback_note: str) -> Iterable[str]:
    if not QWEN_API_KEY:
        yield fallback_note
        return

    headers = {"Authorization": f"Bearer {QWEN_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": QWEN_MODEL,
        "messages": [
            {"role": "system", "content": "你是一名严谨的环境科学研究者，擅长用中文总结城市空气质量监测结果。"},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
    }

    try:
        with requests.post(QWEN_API_URL, headers=headers, json=payload, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except Exception:
                    continue
                delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
                if delta:
                    yield delta
    except Exception as e:
        yield f"（调用 Qwen API 失败：{e!r}）\n"
        yield fallback_note


# ============================
#   FastAPI 应用
# ============================

app = FastAPI(title="PM2.5 Visual Analytics API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/summary")
def api_summary(mode: str = Query("test", description="test 或 full")):
    mode = get_mode(mode)
    return SUMMARY.get(mode, {"has_data": False})


@app.get("/api/stations")
def api_stations(mode: str = Query("test")):
    mode = get_mode(mode)
    df = DATASETS[mode]
    if df.empty or STATION_COL not in df.columns:
        return {"stations": []}

    cols_needed = [STATION_COL, LAT_COL, LON_COL, DISTRICT_COL, STREET_COL]
    present_cols = [c for c in cols_needed if c in df.columns]
    df_sub = df[present_cols].dropna(subset=[STATION_COL]).copy()

    stations: List[Dict[str, Any]] = []
    for station_id, g in df_sub.groupby(STATION_COL):
        row = g.iloc[0]
        stations.append(
            {
                "id": station_id,
                "lat": safe_float(row.get(LAT_COL)),
                "lon": safe_float(row.get(LON_COL)),
                "district": row.get(DISTRICT_COL) if DISTRICT_COL in df_sub.columns else None,
                "street": row.get(STREET_COL) if STREET_COL in df_sub.columns else None,
            }
        )
    stations.sort(key=lambda x: x["id"])
    return {"stations": stations}


@app.get("/api/date_range")
def api_date_range(mode: str = Query("test")):
    mode = get_mode(mode)
    return {
        "mode": mode,
        "date_min": SUMMARY.get(mode, {}).get("date_min"),
        "date_max": SUMMARY.get(mode, {}).get("date_max"),
    }


@app.get("/api/timeseries")
def api_timeseries(
    mode: str = Query("test"),
    station_id: str = Query(..., description="站点 id"),
    start: str = Query(..., description="起始日期 YYYY-MM-DD"),
    end: str = Query(..., description="结束日期 YYYY-MM-DD"),
):
    mode = get_mode(mode)
    df = DATASETS[mode]
    if df.empty:
        return {"dates": [], "true": [], "pred": [], "unit": "μg/m³"}

    df_sel = slice_df_by_station_and_date(df, station_id, start, end)

    if DATE_COL in df_sel.columns:
        df_sel = df_sel.sort_values(DATE_COL)
        dates = df_sel[DATE_COL].dt.strftime("%Y-%m-%d").tolist()
    else:
        dates = list(range(len(df_sel)))

    y_true = safe_float_list(df_sel[PM25_TRUE_COL].astype(float)) if PM25_TRUE_COL in df_sel.columns else []
    y_pred = safe_float_list(df_sel[PM25_PRED_COL].astype(float)) if PM25_PRED_COL in df_sel.columns else []

    return {"dates": dates, "true": y_true, "pred": y_pred, "unit": "μg/m³"}


@app.get("/api/spatial")
def api_spatial(mode: str = Query("test"), date: str = Query(..., description="日期 YYYY-MM-DD")):
    mode = get_mode(mode)
    df = DATASETS[mode]
    if df.empty:
        return {"points": [], "unit": "μg/m³"}

    if DATE_COL not in df.columns or LAT_COL not in df.columns or LON_COL not in df.columns:
        return {"points": [], "unit": "μg/m³"}

    target_date = datetime.strptime(date, "%Y-%m-%d").date()
    df_sel = df.dropna(subset=[DATE_COL, LAT_COL, LON_COL])
    df_sel = df_sel[df_sel[DATE_COL].dt.date == target_date]

    points: List[Dict[str, Any]] = []
    for _, row in df_sel.iterrows():
        points.append(
            {
                "lat": safe_float(row.get(LAT_COL)),
                "lon": safe_float(row.get(LON_COL)),
                "true": safe_float(row.get(PM25_TRUE_COL, None)),
                "pred": safe_float(row.get(PM25_PRED_COL, None)),
                "station": row.get(STATION_COL, None),
                "district": row.get(DISTRICT_COL, None),
                "street": row.get(STREET_COL, None),
            }
        )
    return {"points": points, "unit": "μg/m³"}


@app.get("/api/residuals")
def api_residuals(
    mode: str = Query("test"),
    view: str = Query("station", description="station 或 year"),
    station_id: Optional[str] = Query(None),
    year: Optional[int] = Query(None),
):
    mode = get_mode(mode)
    df = DATASETS[mode]
    if df.empty or PM25_TRUE_COL not in df.columns or PM25_PRED_COL not in df.columns:
        return {"residuals": [], "unit": "μg/m³", "label": None}

    df_sel = df.dropna(subset=[PM25_TRUE_COL, PM25_PRED_COL])

    if view == "station":
        if not station_id:
            return {"residuals": [], "unit": "μg/m³", "label": None}
        df_sel = df_sel[df_sel[STATION_COL] == station_id]
        label = station_id
    else:
        if year is None:
            return {"residuals": [], "unit": "μg/m³", "label": None}
        df_sel = df_sel[df_sel[DATE_COL].dt.year == int(year)]
        label = str(year)

    if df_sel.empty:
        return {"residuals": [], "unit": "μg/m³", "label": label}

    y_true = df_sel[PM25_TRUE_COL].astype(float).to_numpy()
    y_pred = df_sel[PM25_PRED_COL].astype(float).to_numpy()
    residuals = (y_true - y_pred).tolist()

    return {"residuals": residuals, "unit": "μg/m³", "label": label}


# ============================
# ✅ 新增：热力图网格接口（核心改造）
# ============================

@app.get("/api/heatmap_grid")
def api_heatmap_grid(
    mode: str = Query("test"),
    date: str = Query(..., description="日期 YYYY-MM-DD"),
    grid_size: int = Query(140, description="网格分辨率，越大越细，建议 120~180"),
    zmax: float = Query(300.0, description="固定色标上限，解决 320 还是绿色问题"),
):
    mode = get_mode(mode)
    df = DATASETS[mode]
    if df.empty:
        return {"points": [], "zmin": 0, "zmax": zmax}

    _load_urumqi_geo()
    bbox = _GEO_CACHE.get("bbox")
    center = _GEO_CACHE.get("center") or {"lat": 43.82, "lon": 87.6}
    boundary_geojson = _GEO_CACHE.get("geojson")

    if bbox is None or not (_GEO_CACHE.get("paths") or []):
        # 没有行政边界时，不返回“伪区域热力图”（避免出现矩形块误导）
        return {
            "points": [],
            "zmin": 0,
            "zmax": zmax,
            "center": center,
            "zoom": 9.2,
            "radius": 18,
            "boundary_geojson": boundary_geojson,
            "error": "未找到乌鲁木齐边界 GeoJSON，请将文件放到 data/乌鲁木齐市.json（或 .geojson）",
        }

    # 1) 取当天站点预测（按站点 mean）
    sta = _get_daily_station_pred(df, date)
    if sta.empty:
        return {
            "points": [],
            "zmin": 0,
            "zmax": zmax,
            "center": center,
            "zoom": 9.2,
            "radius": 18,
            "boundary_geojson": boundary_geojson,
        }

    sta_lon = sta[LON_COL].astype(float).to_numpy()
    sta_lat = sta[LAT_COL].astype(float).to_numpy()
    sta_val = sta[PM25_PRED_COL].astype(float).to_numpy()

    # 2) 生成 geojson bbox 内规则网格，并过滤到乌鲁木齐行政边界内
    min_lon, min_lat, max_lon, max_lat = bbox

    # 给 bbox 加一点 padding，避免边缘“断层”
    pad_lon = (max_lon - min_lon) * 0.03
    pad_lat = (max_lat - min_lat) * 0.03
    min_lon -= pad_lon
    max_lon += pad_lon
    min_lat -= pad_lat
    max_lat += pad_lat

    n = int(np.clip(grid_size, 60, 240))
    lon_lin = np.linspace(min_lon, max_lon, n)
    lat_lin = np.linspace(min_lat, max_lat, n)
    grid_lon, grid_lat = np.meshgrid(lon_lin, lat_lin)
    grid_lon_f = grid_lon.ravel()
    grid_lat_f = grid_lat.ravel()

    mask = _points_in_city(grid_lon_f, grid_lat_f)
    grid_lon_in = grid_lon_f[mask]
    grid_lat_in = grid_lat_f[mask]

    if grid_lon_in.size == 0:
        return {
            "points": [],
            "zmin": 0,
            "zmax": zmax,
            "center": center,
            "zoom": 9.2,
            "radius": 18,
            "boundary_geojson": boundary_geojson,
        }

    # 3) IDW 插值
    grid_val = _idw_interpolate(
        grid_lon=grid_lon_in,
        grid_lat=grid_lat_in,
        sta_lon=sta_lon,
        sta_lat=sta_lat,
        sta_val=sta_val,
        power=2.0,
    )

    # 4) 解决“320 还是绿色”：固定 zmax，并 clip
    grid_val = np.clip(grid_val, 0.0, float(zmax))

    pts = [{"lat": float(grid_lat_in[i]), "lon": float(grid_lon_in[i]), "pred": float(grid_val[i])} for i in range(grid_val.size)]

    return {
        "points": pts,
        "zmin": 0.0,
        "zmax": float(zmax),
        "center": center,
        "zoom": 9.2,
        "radius": 18,
        "boundary_geojson": boundary_geojson,
    }


@app.post("/api/ai_insight")
def api_ai_insight(payload: AIInsightRequest):
    mode = get_mode(payload.mode)
    df = DATASETS[mode]

    if df.empty:
        def gen_empty():
            yield "当前模式下没有可用数据，无法生成站点污染智能解读，请先确认 CSV 是否加载成功。"
        return StreamingResponse(gen_empty(), media_type="text/plain; charset=utf-8")

    df_sel = slice_df_by_station_and_date(df, payload.station_id, payload.start, payload.end)
    stats = compute_pollution_stats(df_sel)

    if not stats.get("has_data", False):
        def gen_no_data():
            yield (f"在时间范围 {payload.start} 至 {payload.end} 内，站点 {payload.station_id} 没有有效的 PM2.5 监测值，无法生成污染情况解读。")
        return StreamingResponse(gen_no_data(), media_type="text/plain; charset=utf-8")

    prompt = build_ai_prompt(mode=mode, station_id=payload.station_id, start=payload.start, end=payload.end, stats=stats)

    fallback = (
        f"在 {payload.start} 至 {payload.end} 期间，乌鲁木齐市站点 {payload.station_id} "
        f"的小时平均 PM2.5 浓度约为 {stats.get('mean')} μg/m³，最小值约 {stats.get('min')} μg/m³，"
        f"最大值约 {stats.get('max')} μg/m³。"
    )

    def generator():
        for chunk in stream_qwen(prompt, fallback):
            yield chunk

    return StreamingResponse(generator(), media_type="text/plain; charset=utf-8")




if __name__ == "__main__":
    import uvicorn
    uvicorn.run("vis_server:app", host="0.0.0.0", port=8000, reload=True)
