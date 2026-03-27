# run_only_results.py
import argparse
import os
import shutil
import subprocess
import sys
import tempfile


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run data processing + inference and keep only final results."
    )
    parser.add_argument("--station-path", required=True, help="Station data root")
    parser.add_argument("--satellite-path", required=True, help="Satellite data root")
    parser.add_argument("--years", nargs="*", type=int, default=None)
    parser.add_argument("--results-dir", required=True, help="Directory to store final outputs")
    parser.add_argument("--seq-len", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--model-path", default=None, help="Trained model checkpoint path")
    parser.add_argument("--pipeline-path", default=None, help="Preprocessing pipeline path")
    parser.add_argument("--geojson", default=None, help="GeoJSON boundary for region filtering")
    parser.add_argument("--station-lat-col", default="lat")
    parser.add_argument("--station-lon-col", default="lon")
    parser.add_argument("--satellite-lat-col", default="lat")
    parser.add_argument("--satellite-lon-col", default="lon")
    parser.add_argument("--satellite-format", choices=["auto", "csv", "nc"], default="auto")
    parser.add_argument("--region-name", default=None, help="Region name for nc->csv output filenames")
    parser.add_argument("--station-pattern", default="**/*.csv", help="Glob pattern for station CSVs")
    parser.add_argument("--satellite-pattern", default="**/*.csv", help="Glob pattern for satellite CSVs")
    parser.add_argument("--station-city", default="unknown", help="City name to fill if missing")
    parser.add_argument("--use-gaode", action="store_true", help="Use AMap reverse geocoding to fill city/district/street")
    parser.add_argument("--gaode-sleep", type=float, default=0.2, help="Sleep seconds between AMap requests")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temp working dirs")
    return parser.parse_args()


def run(cmd, env=None):
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, env=env)


def copy_results(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        src = os.path.join(src_dir, name)
        dst = os.path.join(dst_dir, name)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def main():
    args = parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.abspath(os.path.join(script_dir, "..", "assets", "model", "best_model.pt"))
    default_pipeline = os.path.abspath(os.path.join(script_dir, "..", "assets", "model", "pipeline.pkl"))
    python_exe = sys.executable

    with tempfile.TemporaryDirectory(prefix="air_skill_") as tmp_root:
        align_dir = os.path.join(tmp_root, "align_data")
        exp_dir = os.path.join(tmp_root, "exp_data")
        run_dir = os.path.join(tmp_root, "run_outputs")
        station_dir = args.station_path
        satellite_dir = args.satellite_path
        satellite_filtered = False

        env = os.environ.copy()
        env["PYTHONPYCACHEPREFIX"] = os.path.join(tmp_root, "pycache")

        if args.satellite_format in ["auto", "nc"]:
            nc_files = []
            for root, _, files in os.walk(args.satellite_path):
                for name in files:
                    if name.lower().endswith(".nc"):
                        nc_files.append(os.path.join(root, name))
                        if args.satellite_format == "nc":
                            break
                if nc_files and args.satellite_format == "nc":
                    break
            if nc_files:
                satellite_dir = os.path.join(tmp_root, "satellite_csv")
                nc_cmd = [
                    python_exe,
                    os.path.join(script_dir, "nc_to_csv_geojson.py"),
                    "--in-dir",
                    args.satellite_path,
                    "--out-dir",
                    satellite_dir,
                ]
                if args.geojson:
                    nc_cmd += ["--geojson", args.geojson]
                    satellite_filtered = True
                if args.region_name:
                    nc_cmd += ["--region-name", args.region_name]
                run(nc_cmd, env=env)
            elif args.satellite_format == "nc":
                raise RuntimeError("satellite-format=nc but no .nc files found")

        if args.geojson:
            station_dir = os.path.join(tmp_root, "station_filtered")
            if not satellite_filtered:
                satellite_dir = os.path.join(tmp_root, "satellite_filtered")

            station_filter_cmd = [
                python_exe,
                os.path.join(script_dir, "filter_by_geojson.py"),
                "--in-dir",
                args.station_path,
                "--out-dir",
                station_dir,
                "--geojson",
                args.geojson,
                "--lat-col",
                args.station_lat_col,
                "--lon-col",
                args.station_lon_col,
                "--pattern",
                args.station_pattern,
            ]
            run(station_filter_cmd, env=env)

            if not satellite_filtered:
                satellite_filter_cmd = [
                    python_exe,
                    os.path.join(script_dir, "filter_by_geojson.py"),
                    "--in-dir",
                    satellite_dir,
                    "--out-dir",
                    satellite_dir,
                    "--geojson",
                    args.geojson,
                    "--lat-col",
                    args.satellite_lat_col,
                    "--lon-col",
                    args.satellite_lon_col,
                    "--pattern",
                    args.satellite_pattern,
                ]
                run(satellite_filter_cmd, env=env)

        # Normalize station columns to match model expectations
        station_norm_dir = os.path.join(tmp_root, "station_normalized")
        norm_cmd = [
            python_exe,
            os.path.join(script_dir, "normalize_station_csv.py"),
            "--in-dir",
            station_dir,
            "--out-dir",
            station_norm_dir,
            "--pattern",
            args.station_pattern,
            "--city",
            args.station_city,
        ]
        if args.use_gaode:
            norm_cmd.append("--use-gaode")
            norm_cmd += ["--gaode-sleep", str(args.gaode_sleep)]
        run(norm_cmd, env=env)
        station_dir = station_norm_dir

        align_cmd = [
            python_exe,
            os.path.join(script_dir, "align_satellite.py"),
            "--station-path",
            station_dir,
            "--satellite-path",
            satellite_dir,
            "--out-dir",
            align_dir,
        ]
        if args.years:
            align_cmd += ["--years"] + [str(y) for y in args.years]
        run(align_cmd, env=env)

        # If aligned data follows chinavis_* folders, use split_by_year.
        # Otherwise, place all aligned files into exp_data/test for inference-only.
        has_chinavis = False
        for name in os.listdir(align_dir):
            if name.startswith("chinavis_"):
                has_chinavis = True
                break

        if has_chinavis:
            split_cmd = [
                python_exe,
                os.path.join(script_dir, "split_by_year.py"),
                "--align-dir",
                align_dir,
                "--out-dir",
                exp_dir,
            ]
            run(split_cmd, env=env)
        else:
            test_dir = os.path.join(exp_dir, "test")
            os.makedirs(test_dir, exist_ok=True)
            for root, _, files in os.walk(align_dir):
                for fname in files:
                    if not fname.lower().endswith(".csv"):
                        continue
                    src = os.path.join(root, fname)
                    rel = os.path.relpath(src, align_dir)
                    dst = os.path.join(test_dir, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
            print(f"Aligned data copied to {test_dir} for inference-only.")

        model_path = args.model_path or default_model
        pipeline_path = args.pipeline_path or default_pipeline
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(pipeline_path):
            raise FileNotFoundError(f"Pipeline not found: {pipeline_path}")

        infer_cmd = [
            python_exe,
            os.path.join(script_dir, "infer_lstm.py"),
            "--base-dir",
            exp_dir,
            "--split",
            "test",
            "--model-path",
            model_path,
            "--pipeline-path",
            pipeline_path,
            "--out-dir",
            run_dir,
        ]
        run(infer_cmd, env=env)

        copy_results(run_dir, args.results_dir)

        if args.keep_temp:
            keep_dir = os.path.join(args.results_dir, "_temp_workdir")
            shutil.copytree(tmp_root, keep_dir, dirs_exist_ok=True)
            print(f"Temp data kept at: {keep_dir}")

    print("Done. Results in:", args.results_dir)


if __name__ == "__main__":
    main()
