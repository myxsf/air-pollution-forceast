# config.py
import os
from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class Config:
    # data
    base_dir: str = "./exp_data"
    seq_len: int = 7
    seq_length: int = 7
    batch_size: int = 64
    num_workers: int = 4

    target_col: str = "PM2.5(μg/m³)"

    categorical_cols: List[str] = field(
        default_factory=lambda: [
            "city",
            "district",
            "street",
            "station_id",
        ]
    )

    numeric_cols: List[str] = field(
        default_factory=lambda: [
            "PM10(μg/m³)",
            "SO2(μg/m³)",
            "NO2(μg/m³)",
            "CO(mg/m³)",
            "O3(μg/m³)",
            "U(m/s)",
            "V(m/s)",
            "TEMP(K)",
            "RH(%)",
            "PSFC(Pa)",
            "lat",
            "lon",
            "nearest_distance",
            "satellite_pm25",
        ]
    )

    # model
    input_dim: Optional[int] = None
    d_model: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    output_dim: int = 1

    # training
    epochs: int = 80
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    early_stop_patience: int = 15
    gradient_clip: float = 1.0

    # high pollution handling
    high_pm25_threshold: float = 150.0
    high_pm25_weight: float = 2.3

    # optional quantile loss
    use_quantile_loss: bool = False
    quantile_alpha: float = 0.9
    quantile_loss_weight: float = 0.0
    quantile_high_threshold: Optional[float] = None

    # output
    out_dir: str = "./run_outputs"
    best_model_path: str = "./run_outputs/best_model.pt"
    pipeline_path: str = "./run_outputs/pipeline.pkl"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # runtime
    save_plots: bool = True
    random_seed: int = 42


cfg = Config()
