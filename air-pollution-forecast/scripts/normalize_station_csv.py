# normalize_station_csv.py
import argparse
import glob
import os
import re

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Normalize station CSV columns for model inference.")
    parser.add_argument("--in-dir", required=True, help="Input station CSV root")
    parser.add_argument("--out-dir", required=True, help="Output root for normalized CSVs")
    parser.add_argument("--pattern", default="**/*.csv", help="Glob pattern")
    parser.add_argument("--city", default="unknown", help="City name to fill if missing")
    parser.add_argument("--use-gaode", action="store_true", help="Use AMap reverse geocoding to fill city/district/street")
    parser.add_argument("--gaode-sleep", type=float, default=0.2, help="Sleep seconds between AMap requests")
    return parser.parse_args()


def parse_date_from_filename(name: str):
    m = re.search(r"(\d{8})", name)
    if not m:
        return None
    d = m.group(1)
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def main():
    args = parse_args()
    files = glob.glob(os.path.join(args.in_dir, args.pattern), recursive=True)
    if not files:
        raise RuntimeError(f"No files found under {args.in_dir}")

    os.makedirs(args.out_dir, exist_ok=True)

    rename_map = {
        "PM2.5(微克每立方米)": "PM2.5(μg/m³)",
        "PM10(微克每立方米)": "PM10(μg/m³)",
        "SO2(微克每立方米)": "SO2(μg/m³)",
        "NO2(微克每立方米)": "NO2(μg/m³)",
        "CO(毫克每立方米)": "CO(mg/m³)",
        "O3(微克每立方米)": "O3(μg/m³)",
        "经度": "lon",
        "纬度": "lat",
    }

    gaode_cache = {}
    if args.use_gaode:
        from gaode_api import get_location_info

    for path in files:
        rel = os.path.relpath(path, args.in_dir)
        out_path = os.path.join(args.out_dir, rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        df = pd.read_csv(path)
        # strip column names
        df.columns = [c.strip() for c in df.columns]
        # drop unnamed columns (often index columns from Excel/CSV)
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

        # rename known columns
        df = df.rename(columns=rename_map)

        # add date if missing
        if "date" not in df.columns:
            date_str = parse_date_from_filename(os.path.basename(path))
            if date_str:
                df["date"] = date_str
        else:
            df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")

        # ensure required categorical columns
        if "city" not in df.columns:
            df["city"] = args.city
        if "district" not in df.columns:
            df["district"] = "unknown"
        if "street" not in df.columns:
            df["street"] = "unknown"
        if "station_id" not in df.columns:
            df["station_id"] = "unknown"

        if args.use_gaode and "lat" in df.columns and "lon" in df.columns:
            import time
            for idx, row in df.iterrows():
                if str(row.get("district", "")).lower() != "unknown" and str(row.get("street", "")).lower() != "unknown":
                    continue
                key = (row["lat"], row["lon"])
                if key not in gaode_cache:
                    gaode_cache[key] = get_location_info(row["lat"], row["lon"])
                    time.sleep(max(args.gaode_sleep, 0))
                info = gaode_cache.get(key) or {}
                if str(row.get("city", "")).lower() == "unknown":
                    if info.get("city"):
                        df.at[idx, "city"] = info.get("city")
                if str(row.get("district", "")).lower() == "unknown":
                    if info.get("district"):
                        df.at[idx, "district"] = info.get("district")
                if str(row.get("street", "")).lower() == "unknown":
                    # use township as street fallback
                    if info.get("township"):
                        df.at[idx, "street"] = info.get("township")

        if "date" in df.columns:
            sort_cols = ["date"]
            if "station_id" in df.columns:
                sort_cols.append("station_id")
            df = df.sort_values(sort_cols, kind="mergesort")

        df.to_csv(out_path, index=False)

    print(f"Normalized {len(files)} files into {args.out_dir}")


if __name__ == "__main__":
    main()
