# filter_by_geojson.py
import argparse
import glob
import json
import os
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from matplotlib.path import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Filter CSVs by a GeoJSON boundary.")
    parser.add_argument("--in-dir", required=True, help="Input root directory")
    parser.add_argument("--out-dir", required=True, help="Output root directory")
    parser.add_argument("--geojson", required=True, help="GeoJSON file path")
    parser.add_argument("--lat-col", default="lat", help="Latitude column name")
    parser.add_argument("--lon-col", default="lon", help="Longitude column name")
    parser.add_argument("--pattern", default="**/*.csv", help="Glob pattern under in-dir")
    parser.add_argument("--skip-missing-latlon", action="store_true", default=True)
    return parser.parse_args()


def load_polygons(geojson_path: str) -> List[np.ndarray]:
    """
    Return list of polygon rings as Nx2 arrays [(lon, lat), ...].
    """
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    geometries = []
    if gj.get("type") == "FeatureCollection":
        for feat in gj.get("features", []):
            geom = feat.get("geometry")
            if geom:
                geometries.append(geom)
    elif gj.get("type") == "Feature":
        geom = gj.get("geometry")
        if geom:
            geometries.append(geom)
    else:
        geometries.append(gj)

    polygons: List[np.ndarray] = []
    for geom in geometries:
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if gtype == "Polygon":
            if coords and len(coords) > 0:
                ring = coords[0]
                polygons.append(np.array([(float(x), float(y)) for x, y in ring], dtype=float))
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly and len(poly) > 0:
                    ring = poly[0]
                    polygons.append(np.array([(float(x), float(y)) for x, y in ring], dtype=float))
    if not polygons:
        raise ValueError("No Polygon/MultiPolygon found in geojson")
    return polygons


def build_paths(polygons: List[np.ndarray]) -> List[Path]:
    paths = []
    for ring in polygons:
        if ring.shape[0] >= 3:
            paths.append(Path(ring))
    if not paths:
        raise ValueError("No valid polygon rings found.")
    return paths


def _find_lat_lon_cols(df: pd.DataFrame, lat_col: str, lon_col: str):
    df.columns = [c.strip() for c in df.columns]
    candidates_lat = [lat_col, "lat", "latitude", "纬度"]
    candidates_lon = [lon_col, "lon", "longitude", "经度"]
    lat_found = next((c for c in candidates_lat if c in df.columns), None)
    lon_found = next((c for c in candidates_lon if c in df.columns), None)
    return df, lat_found, lon_found


def filter_df(df: pd.DataFrame, lat_col: str, lon_col: str, polygons) -> pd.DataFrame:
    df, lat_col, lon_col = _find_lat_lon_cols(df, lat_col, lon_col)
    if lat_col is None or lon_col is None:
        raise ValueError(f"Missing lat/lon columns: {lat_col}, {lon_col}")
    lats = df[lat_col].astype(float).to_numpy()
    lons = df[lon_col].astype(float).to_numpy()
    pts = np.stack([lons, lats], axis=1)
    paths = build_paths(polygons)
    mask = np.zeros((pts.shape[0],), dtype=bool)
    for p in paths:
        mask |= p.contains_points(pts)
    return df.loc[mask].copy()


def main():
    args = parse_args()
    polygons = load_polygons(args.geojson)

    os.makedirs(args.out_dir, exist_ok=True)
    pattern = os.path.join(args.in_dir, args.pattern)
    files = glob.glob(pattern, recursive=True)
    if not files:
        raise RuntimeError(f"No files found under {args.in_dir} with pattern {args.pattern}")

    for path in files:
        rel = os.path.relpath(path, args.in_dir)
        out_path = os.path.join(args.out_dir, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        df = pd.read_csv(path)
        try:
            df_f = filter_df(df, args.lat_col, args.lon_col, polygons)
        except Exception as e:
            if args.skip_missing_latlon and "Missing lat/lon columns" in str(e):
                print(f"[skip] {path} missing lat/lon")
                continue
            raise RuntimeError(f"Failed filtering {path}: {e}")

        df_f.to_csv(out_path, index=False)

    print(f"Filtered {len(files)} files into {args.out_dir}")


if __name__ == "__main__":
    main()
