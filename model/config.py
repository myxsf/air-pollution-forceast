# config.py
import os
from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class Config:
    # ==============================
    # 1️⃣ 模式与基础设置
    # ==============================
    mode: str = "train"  # 可选: "train" 或 "test"
    random_seed: int = 42

    # ==============================
    # 2️⃣ 数据路径配置
    # ==============================
    # ⚠️ 这里换成服务器上的数据路径
    #    内部仍然假设下面有 train / val / test 三个子目录
    base_dir: str ="/Users/xiangzai/Desktop/中科院/final/data/exp_data"
        # "/home/gaochao/final"   # TODO: 改成服务器上的实际路径

    # ==============================
    # 3️⃣ 数据加载与特征配置
    # ==============================
    seq_len: int = 7        # 时间序列长度
    seq_length: int = 7     # ✅ 同义字段, 兼容 inference.py

    batch_size: int = 64    # 服务器显卡可以适当加大
    num_workers: int = 4

    target_col: str = "PM2.5(μg/m³)"   # 原始站点 PM2.5 列名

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
            "nearest_dis",      # 保持你之前用的列名
            "satellite_pm25",
        ]
    )

    # ==============================
    # 4️⃣ 模型超参数
    # ==============================
    input_dim: Optional[int] = None  # 由 pipeline 自动设置
    d_model: int = 128
    nhead: int = 4           # 现在不用 transformer，但保留字段
    num_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1
    output_dim: int = 1

    # ==============================
    # 5️⃣ 训练相关
    # ==============================
    epochs: int = 250
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    early_stop_patience: int = 20
    gradient_clip: float = 1.0
    log_interval: int = 10

    # ==============================
    # 6️⃣ 保存与日志路径
    # ==============================
    save_dir: str = "./base"

    checkpoints_dir: str = "./base"
    checkpoint_dir: str = "./base"

    log_dir: str = "./logs"

    best_model_path: str = os.path.join("./base", "best_model.pt")
    pipeline_path: str = os.path.join("./base", "pipeline.pkl")

    # ==============================
    # 7️⃣ 设备配置（服务器 GPU）
    # ==============================
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # ==============================
    # 8️⃣ 可视化与结果控制
    # ==============================
    save_plots: bool = True
    debug: bool = False


cfg = Config()