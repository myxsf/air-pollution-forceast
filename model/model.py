# model.py
import torch
import torch.nn as nn

from config import cfg


class TimeSeriesLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_dim: int = 1,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout,
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)      # (batch, seq_len, hidden_dim)
        out = lstm_out[:, -1, :]        # 取最后一个时间步
        out = self.fc(out)              # (batch, output_dim)
        return out.squeeze(-1)


def build_model_from_cfg(cfg):
    input_dim = cfg.input_dim
    if input_dim is None:
        raise ValueError("cfg.input_dim is None; please set it from pipeline first.")

    model = TimeSeriesLSTM(
        input_dim=input_dim,
        hidden_dim=cfg.d_model,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        output_dim=cfg.output_dim,
    )
    return model


if __name__ == "__main__":
    if cfg.input_dim is None:
        cfg.input_dim = 21
        print(f"[Info] cfg.input_dim not set, using default={cfg.input_dim} for debug.")

    model = build_model_from_cfg(cfg)
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")