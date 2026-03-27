# split_by_year.py
import argparse
import glob
import os
import random
import shutil
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser(description="Split aligned data by year into train/val/test.")
    parser.add_argument("--align-dir", required=True, help="Aligned data root (contains chinavis_* folders)")
    parser.add_argument("--out-dir", required=True, help="Output exp_data directory")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def extract_date_from_filename(filepath: str):
    filename = os.path.basename(filepath)
    try:
        date_str = filename.split("_")[1]
        return datetime.strptime(date_str, "%Y%m%d")
    except Exception:
        return datetime.min


def create_dirs(base_out: str):
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(base_out, split), exist_ok=True)


def split_year_files(files, train_ratio, val_ratio):
    files_sorted = sorted(files, key=extract_date_from_filename)
    n_total = len(files_sorted)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio))
    n_test = n_total - n_train - n_val

    if n_test <= 0:
        n_test = 1
        n_train = max(1, n_total - n_val - n_test)

    random.shuffle(files_sorted)

    train_files = files_sorted[:n_train]
    val_files = files_sorted[n_train : n_train + n_val]
    test_files = files_sorted[n_train + n_val :]
    return train_files, val_files, test_files


def copy_files(files, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    for file_path in files:
        filename = os.path.basename(file_path)
        shutil.copy2(file_path, os.path.join(dest_dir, filename))


def main():
    args = parse_args()
    random.seed(args.seed)

    create_dirs(args.out_dir)

    year_folders = glob.glob(os.path.join(args.align_dir, "chinavis_*"))
    if not year_folders:
        raise RuntimeError(f"No year folders found under {args.align_dir}")

    split_info = {}
    total_processed = 0

    for year_folder in sorted(year_folders):
        folder_name = os.path.basename(year_folder)
        try:
            year = int(folder_name.split("_")[1])
        except Exception:
            print(f"Skip folder with unknown year: {folder_name}")
            continue

        files = glob.glob(os.path.join(year_folder, "*.csv"))
        if not files:
            continue

        train_files, val_files, test_files = split_year_files(
            files, args.train_ratio, args.val_ratio
        )

        year_train_dir = os.path.join(args.out_dir, "train", str(year))
        year_val_dir = os.path.join(args.out_dir, "val", str(year))
        year_test_dir = os.path.join(args.out_dir, "test", str(year))

        copy_files(train_files, year_train_dir)
        copy_files(val_files, year_val_dir)
        copy_files(test_files, year_test_dir)

        total_processed += len(train_files) + len(val_files) + len(test_files)
        split_info[year] = {
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
            "total": len(files),
        }

        print(
            f"Year {year}: train={len(train_files)} val={len(val_files)} test={len(test_files)}"
        )

    report_file = os.path.join(args.out_dir, "data_split_report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("Data split report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"train_ratio={args.train_ratio}\n")
        f.write(f"val_ratio={args.val_ratio}\n")
        f.write(f"test_ratio={args.test_ratio}\n\n")
        total_train = total_val = total_test = 0
        for year in sorted(split_info.keys()):
            info = split_info[year]
            f.write(
                f"{year}: train={info['train']} val={info['val']} test={info['test']} total={info['total']}\n"
            )
            total_train += info["train"]
            total_val += info["val"]
            total_test += info["test"]
        f.write("\nSummary\n")
        f.write(f"train={total_train} val={total_val} test={total_test}\n")
        f.write(f"total={total_train + total_val + total_test}\n")

    print(f"\nSplit finished. Total files: {total_processed}")
    print(f"Report saved: {report_file}")


if __name__ == "__main__":
    main()
