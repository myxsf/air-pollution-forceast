# train_lstm.py
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error

from config import cfg
from feature_engineering import prepare_dataloaders, save_pipeline
from model_embedding import build_model_from_cfg


def parse_args():
    parser = argparse.ArgumentParser(description="Train Embedding + BiLSTM + Attention for PM2.5 forecasting")
    parser.add_argument("--base-dir", required=True, help="exp_data root (train/val/test subdirs)")
    parser.add_argument("--out-dir", required=True, help="output directory for checkpoints and pipeline")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seq-len", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--early-stop", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-quantile-loss", action="store_true")
    parser.add_argument("--quantile-alpha", type=float, default=0.9)
    parser.add_argument("--quantile-weight", type=float, default=0.0)
    parser.add_argument("--quantile-threshold", type=float, default=None)
    return parser.parse_args()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {"mae": float(mae), "rmse": float(rmse)}


def quantile_loss_under_adaptive(preds, targets, alpha: float = 0.9):
    preds = preds.view_as(targets)

    thr = getattr(cfg, "high_pm25_threshold", 150.0)
    base_margin = 22.0
    slope = 0.05
    min_margin = 10.0

    over_thr = torch.clamp(targets - thr, min=0.0)
    dynamic_margin = base_margin - slope * over_thr
    dynamic_margin = torch.clamp(dynamic_margin, min=min_margin)

    diff = targets - preds
    diff_excess = diff - dynamic_margin

    mask = diff_excess > 0
    if not mask.any():
        return torch.tensor(0.0, device=preds.device)

    loss = alpha * diff_excess[mask]
    return loss.mean()


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    n = 0

    high_thr = getattr(cfg, "high_pm25_threshold", None)
    high_weight = getattr(cfg, "high_pm25_weight", 1.0)
    use_q = getattr(cfg, "use_quantile_loss", False)
    q_alpha = getattr(cfg, "quantile_alpha", 0.9)
    q_w = getattr(cfg, "quantile_loss_weight", 0.0)
    q_high_thr = getattr(cfg, "quantile_high_threshold", None)

    for Xb, yb in loader:
        Xb = Xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        preds = model(Xb)

        preds_view = preds.view_as(yb)
        sq_err = (preds_view - yb) ** 2

        weights = torch.ones_like(sq_err)
        if high_thr is not None and high_weight is not None and high_weight > 1.0:
            high_mask = yb >= high_thr
            weights[high_mask] = high_weight

        weighted_mse = (sq_err * weights).mean()
        loss = weighted_mse

        if use_q and q_w > 0.0 and q_high_thr is not None:
            mask_q = yb >= q_high_thr
            if mask_q.any():
                qloss = quantile_loss_under_adaptive(preds_view[mask_q], yb[mask_q], alpha=q_alpha)
                loss = loss + q_w * qloss

        loss.backward()
        if cfg.gradient_clip is not None and cfg.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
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
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                Xb, yb = batch
            else:
                continue

            Xb = Xb.to(device)
            yb = yb.to(device)

            preds = model(Xb)
            preds_view = preds.view_as(yb)
            loss = criterion(preds_view, yb)

            total_loss += loss.item() * Xb.size(0)
            n += Xb.size(0)

            ys.append(yb.detach().cpu().numpy())
            yps.append(preds_view.detach().cpu().numpy())

    if n == 0:
        return None

    ys = np.concatenate(ys).reshape(-1)
    yps = np.concatenate(yps).reshape(-1)

    metrics = compute_metrics(ys, yps)
    metrics["mse_loss"] = total_loss / n

    high_thr = getattr(cfg, "high_pm25_threshold", None)
    if high_thr is not None:
        mask_high = ys >= high_thr
        if mask_high.any():
            metrics["mae_high"] = float(mean_absolute_error(ys[mask_high], yps[mask_high]))
            metrics["rmse_high"] = float(np.sqrt(mean_squared_error(ys[mask_high], yps[mask_high])))
            metrics["n_high"] = int(mask_high.sum())

    return metrics


def main():
    args = parse_args()

    cfg.base_dir = args.base_dir
    cfg.out_dir = args.out_dir
    cfg.epochs = args.epochs
    cfg.seq_len = args.seq_len
    cfg.seq_length = args.seq_len
    cfg.batch_size = args.batch_size
    cfg.learning_rate = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.early_stop_patience = args.early_stop
    cfg.num_workers = args.num_workers
    cfg.use_quantile_loss = args.use_quantile_loss
    cfg.quantile_alpha = args.quantile_alpha
    cfg.quantile_loss_weight = args.quantile_weight
    cfg.quantile_high_threshold = args.quantile_threshold

    cfg.best_model_path = os.path.join(cfg.out_dir, "best_model.pt")
    cfg.pipeline_path = os.path.join(cfg.out_dir, "pipeline.pkl")

    os.makedirs(cfg.out_dir, exist_ok=True)

    set_seed(args.seed)

    loaders, pipeline, _ = prepare_dataloaders(
        base_dir=cfg.base_dir,
        seq_length=cfg.seq_len,
        batch_size=cfg.batch_size,
        shuffle_train=True,
        use_residual_target=False,
    )

    if "train" not in loaders or "val" not in loaders:
        raise RuntimeError("train/val loaders are missing. Check data splits.")

    input_dim = len(pipeline.get("feature_columns", []))
    cfg.input_dim = input_dim

    numeric_cols = pipeline.get("numeric_cols", [])
    cat_cols = pipeline.get("categorical_cols", [])
    cat_maps = pipeline.get("cat_maps", {})

    cfg.num_numeric = len(numeric_cols)
    cfg.categorical_cols_effective = cat_cols
    cfg.cat_cardinalities = [len(cat_maps.get(c, {})) + 1 for c in cat_cols]

    save_pipeline(pipeline, cfg.pipeline_path)

    device = torch.device(cfg.device)
    model = build_model_from_cfg(cfg).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    best_val = float("inf")
    best_epoch = -1
    patience = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, device)
        val_metrics = evaluate(model, loaders["val"], device)

        if val_metrics is None:
            raise RuntimeError("Validation loader is empty.")

        val_loss = val_metrics["mse_loss"]
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} mae={val_metrics['mae']:.4f} rmse={val_metrics['rmse']:.4f} "
            f"time={elapsed:.1f}s"
        )

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            patience = 0
            torch.save({"model_state_dict": model.state_dict()}, cfg.best_model_path)
            print(f"  ✅ Saved best model at epoch {epoch}")
        else:
            patience += 1

        if patience >= cfg.early_stop_patience:
            print(f"Early stopping at epoch {epoch}, best_epoch={best_epoch}")
            break

    print(f"Training finished. Best val loss: {best_val:.4f} at epoch {best_epoch}")
    print(f"Model saved to: {cfg.best_model_path}")
    print(f"Pipeline saved to: {cfg.pipeline_path}")


if __name__ == "__main__":
    main()
