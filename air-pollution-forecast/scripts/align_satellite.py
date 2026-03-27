# align_satellite.py
import argparse
import glob
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def parse_args():
    parser = argparse.ArgumentParser(description="Align station data with satellite PM2.5 via nearest neighbor.")
    parser.add_argument("--station-path", required=True, help="Station CSV root dir (contains chinavis_* folders)")
    parser.add_argument("--satellite-path", required=True, help="Satellite PM2.5 root dir (contains year folders)")
    parser.add_argument("--out-dir", required=True, help="Output directory for aligned data")
    parser.add_argument("--years", nargs="*", type=int, default=None, help="Optional list of years to include")
    parser.add_argument("--station-pattern", default="**/*.csv", help="Glob pattern for station files")
    return parser.parse_args()


def load_all_satellite_data(satellite_path: str, years: list[int] | None):
    all_satellite_data = []
    if years is None:
        years = []
        for name in os.listdir(satellite_path):
            if name.isdigit():
                years.append(int(name))
        years = sorted(years)

    for year in years:
        year_path = os.path.join(satellite_path, str(year))
        if not os.path.exists(year_path):
            continue

        pattern = os.path.join(year_path, "CHAP_PM2.5_*.csv")
        files = glob.glob(pattern)
        print(f"Year {year}: {len(files)} satellite files")

        for file_path in files:
            try:
                filename = os.path.basename(file_path)
                date_str = filename.split("_")[3]

                df = pd.read_csv(file_path)
                df["date_str"] = date_str

                all_satellite_data.append(df)
            except Exception as e:
                print(f"Failed to load satellite file {filename}: {e}")

    if not all_satellite_data:
        return None, None

    sat_df = pd.concat(all_satellite_data, ignore_index=True)
    by_date = {date_str: group for date_str, group in sat_df.groupby("date_str")}
    print(
        f"Satellite date range: {min(by_date.keys())} to {max(by_date.keys())}, days={len(by_date)}"
    )
    return sat_df, by_date


def nearest_neighbor_interpolation(station_df: pd.DataFrame, satellite_df: pd.DataFrame) -> pd.DataFrame:
    satellite_coords = satellite_df[["lon", "lat"]].values
    station_coords = station_df[["lon", "lat"]].values

    nn_model = NearestNeighbors(n_neighbors=1, algorithm="ball_tree")
    nn_model.fit(satellite_coords)

    distances, indices = nn_model.kneighbors(station_coords)

    indices_flat = indices.flatten()
    satellite_pm25_values = satellite_df["PM2.5"].iloc[indices_flat].values
    satellite_lat_values = satellite_df["lat"].iloc[indices_flat].values
    satellite_lon_values = satellite_df["lon"].iloc[indices_flat].values
    distances = distances.flatten()

    aligned_df = station_df.copy()
    aligned_df["satellite_pm25"] = satellite_pm25_values
    aligned_df["nearest_distance"] = distances
    aligned_df["nearest_lat"] = satellite_lat_values
    aligned_df["nearest_lon"] = satellite_lon_values

    return aligned_df


def align_station_data(station_path: str, out_dir: str, satellite_by_date: dict):
    os.makedirs(out_dir, exist_ok=True)
    year_folders = glob.glob(os.path.join(station_path, "chinavis_*"))
    total_processed = 0
    total_success = 0

    def extract_date_from_filename(name: str):
        import re
        m = re.search(r"(\d{8})", name)
        return m.group(1) if m else None

    if year_folders:
        print(f"Found {len(year_folders)} station year folders")
        for year_folder in year_folders:
            folder_name = os.path.basename(year_folder)
            print(f"\nProcessing {folder_name}")
            output_folder = os.path.join(out_dir, folder_name)
            os.makedirs(output_folder, exist_ok=True)

            pattern = os.path.join(year_folder, "chinavis_*.csv")
            files = sorted(glob.glob(pattern))
            print(f"  files: {len(files)}")

            for i, file_path in enumerate(files, 1):
                filename = os.path.basename(file_path)
                try:
                    date_str = extract_date_from_filename(filename)
                    if not date_str:
                        print(f"    [{i}/{len(files)}] {filename} no date")
                        continue
                    station_df = pd.read_csv(file_path)
                    station_df.columns = [c.strip() for c in station_df.columns]

                    if "lat" not in station_df.columns or "lon" not in station_df.columns:
                        print(f"    [{i}/{len(files)}] {filename} missing lat/lon")
                        continue

                    if date_str in satellite_by_date:
                        aligned_df = nearest_neighbor_interpolation(station_df, satellite_by_date[date_str])
                    else:
                        aligned_df = station_df.copy()
                        aligned_df["satellite_pm25"] = np.nan
                        aligned_df["nearest_distance"] = np.nan
                        aligned_df["nearest_lat"] = np.nan
                        aligned_df["nearest_lon"] = np.nan

                    output_path = os.path.join(output_folder, filename)
                    aligned_df.to_csv(output_path, index=False, encoding="utf-8")

                    total_processed += 1
                    total_success += 1

                    if i % 50 == 0 or i == len(files):
                        print(f"    [{i}/{len(files)}] saved {filename}")
                except Exception as e:
                    print(f"    [{i}/{len(files)}] {filename} failed: {e}")
                    total_processed += 1
                    continue
    else:
        # Generic recursive mode
        pattern = os.path.join(station_path, "**", "*.csv")
        files = sorted(glob.glob(pattern, recursive=True))
        print(f"Found {len(files)} station CSV files (generic mode)")
        for i, file_path in enumerate(files, 1):
            filename = os.path.basename(file_path)
            try:
                date_str = extract_date_from_filename(filename)
                if not date_str:
                    continue
                station_df = pd.read_csv(file_path)
                station_df.columns = [c.strip() for c in station_df.columns]
                if "lat" not in station_df.columns or "lon" not in station_df.columns:
                    continue

                if date_str in satellite_by_date:
                    aligned_df = nearest_neighbor_interpolation(station_df, satellite_by_date[date_str])
                else:
                    aligned_df = station_df.copy()
                    aligned_df["satellite_pm25"] = np.nan
                    aligned_df["nearest_distance"] = np.nan
                    aligned_df["nearest_lat"] = np.nan
                    aligned_df["nearest_lon"] = np.nan

                rel = os.path.relpath(file_path, station_path)
                out_path = os.path.join(out_dir, rel)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                aligned_df.to_csv(out_path, index=False, encoding="utf-8")
                total_processed += 1
                total_success += 1
            except Exception:
                total_processed += 1
                continue

    print("\nAlignment finished")
    print(f"Processed: {total_processed}, Success: {total_success}")


def main():
    args = parse_args()

    sat_df, satellite_by_date = load_all_satellite_data(args.satellite_path, args.years)
    if satellite_by_date is None:
        raise RuntimeError("No satellite data loaded. Check --satellite-path")

    align_station_data(args.station_path, args.out_dir, satellite_by_date)

    report_path = os.path.join(args.out_dir, "alignment_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Satellite alignment report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("Method: nearest neighbor\n")
        f.write("New columns: satellite_pm25, nearest_distance, nearest_lat, nearest_lon\n")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
