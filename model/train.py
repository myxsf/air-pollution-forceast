# train.py
import os
import time
import shutil
import random
import pickle

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

from config import cfg
from feature_enginnering import prepare_dataloaders
from model import build_model_from_cfg


# -------------------------
# utilities
# -------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mkdir_if_not(dirpath: str):
    if not os.path.exists(dirpath):
        os.makedirs(dirpath, exist_ok=True)


# -------------------------
# metrics
# -------------------------
def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))

    return {"mae": float(mae), "rmse": float(rmse)}


# -------------------------
# training / validation loops
# -------------------------
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    n = 0
    criterion = nn.MSELoss()

    for Xb, yb in loader:
        Xb = Xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        preds = model(Xb)
        preds = preds.view_as(yb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * Xb.size(0)
        n += Xb.size(0)

    return total_loss / max(1, n)


def evaluate(model, loader, device):
    model.eval()
    ys = []
    yps = []

    criterion = nn.MSELoss()
    total_loss = 0.0
    n = 0

    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(device)
            yb = yb.to(device)

            preds = model(Xb)
            preds = preds.view_as(yb)
            loss = criterion(preds, yb)

            total_loss += loss.item() * Xb.size(0)
            n += Xb.size(0)

            ys.append(yb.detach().cpu().numpy())
            yps.append(preds.detach().cpu().numpy())

    if n == 0:
        return None

    ys = np.concatenate(ys).reshape(-1)
    yps = np.concatenate(yps).reshape(-1)

    metrics = compute_metrics(ys, yps)
    metrics["mse_loss"] = total_loss / n
    return metrics


def predict_testset(model, loader, device):
    model.eval()
    preds_all = []

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                Xb = batch[0]
            else:
                Xb = batch

            Xb = Xb.to(device)
            preds = model(Xb)
            preds_all.append(preds.detach().cpu().numpy())

    if len(preds_all) == 0:
        return np.array([])

    return np.concatenate(preds_all).reshape(-1)


# -------------------------
# helper: pipeline pickle
# -------------------------
def save_pipeline_pickle(pipeline, path: str):
    mkdir_if_not(os.path.dirname(path) or ".")
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Saved pipeline (pickle) to {path}")


def load_pipeline_pickle(path: str):
    with open(path, "rb") as f:
        pipeline = pickle.load(f)
    return pipeline


# -------------------------
# plotting
# -------------------------
def plot_training_curves(train_losses, val_rmses, out_dir: str):
    mkdir_if_not(out_dir)
    epochs = list(range(1, len(train_losses) + 1))

    # train loss
    plt.figure()
    plt.plot(epochs, train_losses)
    plt.xlabel("Epoch")
    plt.ylabel("Train MSE Loss")
    plt.title("Training Loss")
    plt.grid(True)
    plt.tight_layout()
    path1 = os.path.join(out_dir, "train_loss.png")
    plt.savefig(path1)
    plt.close()

    # val rmse
    plt.figure()
    plt.plot(epochs, val_rmses)
    plt.xlabel("Epoch")
    plt.ylabel("Validation RMSE")
    plt.title("Validation RMSE")
    plt.grid(True)
    plt.tight_layout()
    path2 = os.path.join(out_dir, "val_rmse.png")
    plt.savefig(path2)
    plt.close()

    print(f"Saved training curves to {path1} and {path2}")


# -------------------------
# main
# -------------------------
def main():
    set_seed(cfg.random_seed)
    device = torch.device(cfg.device)
    print("Device:", device)

    # 1) 数据
    print("Preparing dataloaders...")
    loaders, pipeline, datasets = prepare_dataloaders(
        base_dir=cfg.base_dir,
        seq_length=cfg.seq_len,
        batch_size=cfg.batch_size,
        shuffle_train=True,
    )

    feat_cols = pipeline.get("feature_columns", None)
    if feat_cols is None:
        raise RuntimeError("pipeline did not provide feature_columns.")

    cfg.input_dim = len(feat_cols)
    print("Feature dim (input_dim):", cfg.input_dim,
          "seq_length:", pipeline.get("seq_length"))

    # 2) 模型
    model = build_model_from_cfg(cfg).to(device)
    print(model)

    optimizer = Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    try:
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
        )
    except Exception as e:
        print("[Warning] ReduceLROnPlateau unavailable:", e)
        scheduler = None

    mkdir_if_not(cfg.save_dir)
    mkdir_if_not(cfg.log_dir)

    best_val_rmse = float("inf")
    best_epoch = -1
    wait = 0

    train_losses = []
    val_rmses = []

    # 3) 训练循环
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        train_loss = None
        val_metrics = None

        if "train" in loaders:
            train_loss = train_one_epoch(model, loaders["train"], optimizer, device)

        if "val" in loaders:
            val_metrics = evaluate(model, loaders["val"], device)

        if scheduler is not None:
            if val_metrics is not None:
                scheduler.step(val_metrics["mse_loss"])
            else:
                scheduler.step(train_loss if train_loss is not None else 0.0)

        val_rmse = val_metrics["rmse"] if val_metrics is not None else float("nan")

        train_losses.append(train_loss)
        val_rmses.append(val_rmse if not np.isnan(val_rmse) else None)

        dt = time.time() - t0
        print(
            f"Epoch {epoch}/{cfg.epochs} "
            f"time {dt:.1f}s "
            f"train_loss={train_loss:.6f} "
            f"val_rmse={val_rmse:.6f}"
        )

        # 保存最好模型
        if val_metrics is not None and val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_epoch = epoch
            wait = 0

            ckpt_path = os.path.join(cfg.save_dir, f"best_model_epoch{epoch}.pt")
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }
            torch.save(ckpt, ckpt_path)

            best_ckpt_path = os.path.join(cfg.save_dir, "best_model.pt")
            try:
                shutil.copyfile(ckpt_path, best_ckpt_path)
            except Exception:
                mkdir_if_not(os.path.dirname(best_ckpt_path) or ".")
                shutil.copyfile(ckpt_path, best_ckpt_path)

            pipeline_path = os.path.join(cfg.save_dir, "pipeline.pkl")
            save_pipeline_pickle(pipeline, pipeline_path)

            print(
                f"Saved new best model to {ckpt_path} "
                f"and pipeline to {pipeline_path} "
                f"(RMSE={best_val_rmse:.4f})"
            )
        else:
            wait += 1

        # 早停
        if wait >= cfg.early_stop_patience:
            print(
                f"Early stopping at epoch {epoch}, "
                f"best_epoch={best_epoch}, "
                f"best_val_rmse={best_val_rmse}"
            )
            break

    # 4) 训练曲线
    plot_training_curves(
        train_losses,
        [r if r is not None else np.nan for r in val_rmses],
        cfg.save_dir,
    )

    # 5) 测试集
    if "test" in loaders:
        print("Running inference on test set using best model...")

        best_ckpt_path = os.path.join(cfg.save_dir, "best_model.pt")
        pipeline_path = os.path.join(cfg.save_dir, "pipeline.pkl")

        if os.path.exists(best_ckpt_path):
            ckpt = torch.load(best_ckpt_path, map_location=device)
            if "model_state" in ckpt:
                model.load_state_dict(ckpt["model_state"])
                print(f"Loaded model weights from {best_ckpt_path}")
            else:
                print("[Warning] best_model.pt loaded but no 'model_state' key found.")
        else:
            print("Best model not found; using current model weights.")

        if os.path.exists(pipeline_path):
            try:
                _ = load_pipeline_pickle(pipeline_path)
                print(f"Loaded pipeline from {pipeline_path}")
            except Exception as e:
                print(f"[Warning] Failed to load pipeline pickle: {e}")

        preds = predict_testset(model, loaders["test"], device)
        out_path = os.path.join(cfg.save_dir, "test_predictions.npy")
        np.save(out_path, preds)
        print(f"Saved test predictions to {out_path}, shape={preds.shape}")

    print("Training complete.")


if __name__ == "__main__":
    main()