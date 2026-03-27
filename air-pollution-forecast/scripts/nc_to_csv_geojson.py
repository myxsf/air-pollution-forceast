# nc_to_csv_geojson.py
import argparse
import glob
import os
import re
import json
from typing import Dict, List, Tuple, Optional

import numpy as np
from matplotlib.path import Path
from netCDF4 import Dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Convert satellite .nc to CSV, optionally filter by GeoJSON.")
    parser.add_argument("--in-dir", required=True, help="Input root dir containing .nc files")
    parser.add_argument("--out-dir", required=True, help="Output root dir for CSVs")
    parser.add_argument("--geojson", default=None, help="GeoJSON boundary to filter points")
    parser.add_argument("--region-name", default=None, help="Region name for output filenames")
    parser.add_argument("--pattern", default="**/*.nc", help="Glob pattern under in-dir")
    return parser.parse_args()


def load_polygons(geojson_path: str) -> List[np.ndarray]:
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
            for poly in coords or []:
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


def bbox_from_polygons(polygons: List[np.ndarray]) -> Tuple[float, float, float, float]:
    lon_all = np.concatenate([p[:, 0] for p in polygons])
    lat_all = np.concatenate([p[:, 1] for p in polygons])
    return float(lon_all.min()), float(lat_all.min()), float(lon_all.max()), float(lat_all.max())


def select_pm25_var(nc: Dataset) -> str:
    for k in ["PM2.5", "PM25", "pm25", "pm2_5", "PM_2_5"]:
        if k in nc.variables:
            return k
    raise KeyError("PM2.5 variable not found in nc file")


def parse_date_from_filename(name: str) -> Optional[str]:
    m = re.search(r"CHAP_PM2\.5_D1K_(\d{8})_V4", name)
    if not m:
        return None
    d = m.group(1)
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def process_nc_file(path: str, out_path: str, paths: Optional[List[Path]] = None, bbox=None):
    with Dataset(path, "r") as nc:
        lat = nc.variables["lat"][:]
        lon = nc.variables["lon"][:]
        pm_key = select_pm25_var(nc)
        pm = nc.variables[pm_key][:]
        fill_value = getattr(nc.variables[pm_key], "_FillValue", 9.96921e36)

        if pm.ndim != 2:
            raise ValueError(f"Unexpected PM2.5 shape: {pm.shape}")

        lat_idx = np.arange(lat.shape[0])
        lon_idx = np.arange(lon.shape[0])

        if bbox is not None:
            lon_min, lat_min, lon_max, lat_max = bbox
            lat_idx = np.where((lat >= lat_min) & (lat <= lat_max))[0]
            lon_idx = np.where((lon >= lon_min) & (lon <= lon_max))[0]
            if lat_idx.size == 0 or lon_idx.size == 0:
                np.savetxt(out_path, np.array([]), delimiter=",")
                return

        lat_sub = lat[lat_idx]
        lon_sub = lon[lon_idx]
        pm_sub = pm[np.ix_(lat_idx, lon_idx)]

        lat_grid, lon_grid = np.meshgrid(lat_sub, lon_sub, indexing="ij")

        valid_mask = np.isfinite(pm_sub) & (pm_sub != fill_value) & (np.abs(pm_sub) < 1000)
        if not valid_mask.any():
            np.savetxt(out_path, np.array([]), delimiter=",")
            return

        lat_valid = lat_grid[valid_mask].reshape(-1)
        lon_valid = lon_grid[valid_mask].reshape(-1)
        pm_valid = pm_sub[valid_mask].reshape(-1)

        if paths is not None:
            pts = np.stack([lon_valid, lat_valid], axis=1)
            inside = np.zeros((pts.shape[0],), dtype=bool)
            for p in paths:
                inside |= p.contains_points(pts)
            lat_valid = lat_valid[inside]
            lon_valid = lon_valid[inside]
            pm_valid = pm_valid[inside]

        date_str = parse_date_from_filename(os.path.basename(path))
        if date_str is None:
            date_str = ""

        # write CSV
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("PM2.5,lat,lon,date\n")
            for pmv, latv, lonv in zip(pm_valid, lat_valid, lon_valid):
                f.write(f"{float(pmv)},{float(latv)},{float(lonv)},{date_str}\n")


def main():
    args = parse_args()

    polygons = None
    paths = None
    bbox = None
    if args.geojson:
        polygons = load_polygons(args.geojson)
        paths = build_paths(polygons)
        bbox = bbox_from_polygons(polygons)

    os.makedirs(args.out_dir, exist_ok=True)
    files = glob.glob(os.path.join(args.in_dir, args.pattern), recursive=True)
    if not files:
        raise RuntimeError(f"No .nc files found under {args.in_dir}")

    for path in files:
        rel = os.path.relpath(path, args.in_dir)
        rel_dir = os.path.dirname(rel)
        fname = os.path.basename(path)
        out_name = fname.replace(".nc", ".csv")
        if args.region_name:
            out_name = out_name.replace(".csv", f"_{args.region_name}.csv")
        out_dir = os.path.join(args.out_dir, rel_dir)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, out_name)
        process_nc_file(path, out_path, paths=paths, bbox=bbox)

    print(f"Converted {len(files)} nc files to CSV in {args.out_dir}")


if __name__ == "__main__":
    main()
