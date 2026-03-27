# feature_enginnering.py
import os
import glob
import pickle
from typing import Optional

import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

from config import cfg


def load_split_data_recursive(base_dir: str, split: str) -> pd.DataFrame:
    split_dir = os.path.join(base_dir, split)
    if not os.path.exists(split_dir):
        print(f"Warning: {split_dir} not found.")
        return pd.DataFrame()

    patterns = [
        os.path.join(split_dir, "**", "*.csv"),
        os.path.join(split_dir, "**", "*.xlsx"),
    ]

    dfs = []
    for pattern in patterns:
        for file in glob.glob(pattern, recursive=True):
            try:
                if file.lower().endswith(".csv"):
                    df = pd.read_csv(file)
                else:
                    df = pd.read_excel(file)
                dfs.append(df)
            except Exception as e:
                print(f"Failed to read {file}: {e}")

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Loaded split={split}, files={len(dfs)}, rows={len(combined)}")
    return combined


def fit_feature_pipeline(
    train_df: pd.DataFrame,
    numeric_cols,
    categorical_cols,
    date_col: str = "date",
    target_col: Optional[str] = None,
):
    pipeline: dict = {}

    df = train_df.copy()
    df = df.dropna(axis=1, how="all")

    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # numeric
    numeric_available = [c for c in numeric_cols if c in df.columns]
    numeric_fill = df[numeric_available].mean(numeric_only=True).to_dict()
    pipeline["numeric_fill"] = numeric_fill

    df[numeric_available] = df[numeric_available].fillna(
        df[numeric_available].mean(numeric_only=True)
    )
    scaler = StandardScaler()
    scaler.fit(df[numeric_available])

    pipeline["scaler"] = scaler
    pipeline["numeric_cols"] = numeric_available

    # categorical mapping
    cat_maps = {}
    present_cats = []
    for col in categorical_cols:
        if col in df.columns:
            cats = df[col].astype("category").cat.categories.tolist()
            cat_maps[col] = {v: i for i, v in enumerate(cats)}
            present_cats.append(col)

    pipeline["cat_maps"] = cat_maps
    pipeline["categorical_cols"] = present_cats

    pipeline["date_col"] = date_col if date_col in df.columns else None
    pipeline["target_col"] = target_col if (target_col is not None and target_col in df.columns) else None

    return pipeline


def transform_with_pipeline(df: pd.DataFrame, pipeline: dict, add_time_features: bool = True):
    df = df.copy()
    df = df.dropna(axis=1, how="all")

    date_col = pipeline.get("date_col")
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

        if add_time_features:
            df["year"] = df[date_col].dt.year
            df["month"] = df[date_col].dt.month
            df["day"] = df[date_col].dt.day
            df["dayofweek"] = df[date_col].dt.dayofweek

    # numeric
    numeric_cols = pipeline["numeric_cols"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = df[c].fillna(pipeline["numeric_fill"].get(c, 0.0))

    present_numeric = [c for c in numeric_cols if c in df.columns]
    if len(present_numeric) > 0:
        df[present_numeric] = pipeline["scaler"].transform(df[present_numeric])

    # categorical
    cat_maps = pipeline["cat_maps"]
    for col, mapping in cat_maps.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(-1).astype(int)

    cols_final: list[str] = []
    cols_final.extend([c for c in numeric_cols if c in df.columns])
    cols_final.extend([c for c in pipeline["categorical_cols"] if c in df.columns])

    for tcol in ["year", "month", "day", "dayofweek"]:
        if tcol in df.columns and tcol not in cols_final:
            cols_final.append(tcol)

    target_col = pipeline.get("target_col")
    y = df[target_col].values if target_col and target_col in df.columns else None

    X = df[cols_final].copy()
    return X, y, cols_final


def create_sequences(X_df: pd.DataFrame, y_arr, seq_length: int):
    Xs, ys = [], []
    Xvals = X_df.values

    if y_arr is None:
        for i in range(len(Xvals) - seq_length + 1):
            Xs.append(Xvals[i: i + seq_length])
        return np.array(Xs), None

    for i in range(len(Xvals) - seq_length):
        Xs.append(Xvals[i: i + seq_length])
        ys.append(y_arr[i + seq_length])

    return np.array(Xs), np.array(ys)


class AirQualityDataset(Dataset):
    def __init__(self, X_seq, y_seq=None):
        self.X = torch.tensor(X_seq, dtype=torch.float32)
        self.y = torch.tensor(y_seq, dtype=torch.float32) if y_seq is not None else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


def prepare_dataloaders(
    base_dir: Optional[str] = None,
    seq_length: Optional[int] = None,
    batch_size: Optional[int] = None,
    shuffle_train: bool = True,
    use_residual_target: bool = False,
):
    """
    use_residual_target=True 时，训练目标为
    pm25_residual = PM2.5(站点) - satellite_pm25
    """
    base_dir = base_dir if base_dir is not None else cfg.base_dir
    seq_length = seq_length if seq_length is not None else cfg.seq_len
    batch_size = batch_size if batch_size is not None else cfg.batch_size

    train_df = load_split_data_recursive(base_dir, "train")
    val_df = load_split_data_recursive(base_dir, "val")
    test_df = load_split_data_recursive(base_dir, "test")

    if train_df.empty:
        raise RuntimeError("Train split is empty - cannot fit pipeline.")

    def add_residual(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df
        if cfg.target_col not in df.columns or "satellite_pm25" not in df.columns:
            raise RuntimeError("需要列 PM2.5(μg/m³) 和 satellite_pm25 才能构造残差标签")
        df = df.copy()
        df["pm25_residual"] = df[cfg.target_col] - df["satellite_pm25"]
        return df

    if use_residual_target:
        print("✅ 使用残差标签: pm25_residual = PM2.5(站点) - satellite_pm25")
        train_df = add_residual(train_df)
        if not val_df.empty:
            val_df = add_residual(val_df)
        if not test_df.empty:
            test_df = add_residual(test_df)
        target_col = "pm25_residual"
    else:
        target_col = cfg.target_col

    pipeline = fit_feature_pipeline(
        train_df,
        cfg.numeric_cols,
        cfg.categorical_cols,
        date_col="date",
        target_col=target_col,
    )

    X_train, y_train, cols = transform_with_pipeline(train_df, pipeline)
    X_val, y_val, _ = (None, None, None)
    X_test, y_test, _ = (None, None, None)

    if not val_df.empty:
        X_val, y_val, _ = transform_with_pipeline(val_df, pipeline)

    if not test_df.empty:
        X_test, y_test, _ = transform_with_pipeline(test_df, pipeline)

    Xs_train, ys_train = create_sequences(X_train, y_train, seq_length)
    Xs_val, ys_val = (None, None)
    Xs_test, ys_test = (None, None)

    if X_val is not None and y_val is not None:
        Xs_val, ys_val = create_sequences(X_val, y_val, seq_length)
    elif X_val is not None:
        Xs_val, ys_val = create_sequences(X_val, None, seq_length)

    if X_test is not None and y_test is not None:
        Xs_test, ys_test = create_sequences(X_test, y_test, seq_length)
    elif X_test is not None:
        Xs_test, ys_test = create_sequences(X_test, None, seq_length)

    datasets: dict = {}
    loaders: dict = {}

    if Xs_train is not None and len(Xs_train) > 0:
        datasets["train"] = AirQualityDataset(Xs_train, ys_train)
        loaders["train"] = DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=cfg.num_workers,
        )

    if Xs_val is not None and len(Xs_val) > 0 and ys_val is not None:
        datasets["val"] = AirQualityDataset(Xs_val, ys_val)
        loaders["val"] = DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )

    if Xs_test is not None and len(Xs_test) > 0:
        datasets["test"] = AirQualityDataset(Xs_test, ys_test)
        loaders["test"] = DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
        )

    pipeline["feature_columns"] = cols
    pipeline["seq_length"] = seq_length

    return loaders, pipeline, datasets


def save_pipeline(pipeline: dict, path: str = "pipeline.pkl"):
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Saved pipeline to {path}")


def load_pipeline(path: str = "pipeline.pkl") -> dict:
    with open(path, "rb") as f:
        pipeline = pickle.load(f)
    return pipeline


if __name__ == "__main__":
    loaders, pipeline, datasets = prepare_dataloaders(use_residual_target=False)
    print("Pipeline feature columns:", pipeline.get("feature_columns"))

    if "train" in loaders:
        for Xb, yb in loaders["train"]:
            print("train batch X:", Xb.shape, "y:", yb.shape)
            break

    save_pipeline(pipeline, "pipeline.pkl")