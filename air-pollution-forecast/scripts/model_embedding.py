# model_embedding.py
from typing import List

import torch
import torch.nn as nn

from config import cfg


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor):
        e = self.score(h)
        alpha = torch.softmax(e.squeeze(-1), dim=1)
        alpha_unsq = alpha.unsqueeze(-1)
        context = torch.sum(alpha_unsq * h, dim=1)
        return context, alpha


class TimeSeriesBiLSTMAttn(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_dim: int = 1,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        attn_dim = hidden_dim * 2
        self.attn = TemporalAttention(attn_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(attn_dim, attn_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(attn_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor):
        h, _ = self.bilstm(x)
        context, _ = self.attn(h)
        y = self.head(context)
        if self.output_dim == 1:
            return y.squeeze(-1)
        return y


class TimeSeriesBiLSTMAttnWithEmbedding(nn.Module):
    def __init__(
        self,
        numeric_dim: int,
        cat_cardinalities: List[int],
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_dim: int = 1,
    ):
        super().__init__()
        self.numeric_dim = numeric_dim
        self.num_cats = len(cat_cardinalities)
        self.output_dim = output_dim

        emb_dims = []
        self.emb_layers = nn.ModuleList()
        for card in cat_cardinalities:
            emb_dim = min(16, max(4, card // 4))
            emb_dims.append(emb_dim)
            self.emb_layers.append(nn.Embedding(card + 1, emb_dim))
        self.total_emb_dim = sum(emb_dims)

        lstm_input_dim = self.numeric_dim + self.total_emb_dim
        self.bilstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        attn_dim = hidden_dim * 2
        self.attn = TemporalAttention(attn_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(attn_dim, attn_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(attn_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor):
        x_num = x[..., : self.numeric_dim]

        if self.num_cats > 0:
            x_cat_idx = x[..., self.numeric_dim : self.numeric_dim + self.num_cats].long()
            emb_list = [emb(x_cat_idx[..., i]) for i, emb in enumerate(self.emb_layers)]
            x_cat_emb = torch.cat(emb_list, dim=-1)
            lstm_in = torch.cat([x_num, x_cat_emb], dim=-1)
        else:
            lstm_in = x_num

        h, _ = self.bilstm(lstm_in)
        context, _ = self.attn(h)
        y = self.head(context)
        if self.output_dim == 1:
            return y.squeeze(-1)
        return y


def build_model_from_cfg(cfg):
    cat_cards = getattr(cfg, "cat_cardinalities", None)
    num_numeric = getattr(cfg, "num_numeric", None)

    if not cat_cards or num_numeric is None:
        input_dim = cfg.input_dim
        model = TimeSeriesBiLSTMAttn(
            input_dim=input_dim,
            hidden_dim=cfg.d_model,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            output_dim=cfg.output_dim,
        )
        print("[build_model_from_cfg] Using BiLSTM + Temporal Attention (no embedding)")
        return model

    model = TimeSeriesBiLSTMAttnWithEmbedding(
        numeric_dim=num_numeric,
        cat_cardinalities=cat_cards,
        hidden_dim=cfg.d_model,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        output_dim=cfg.output_dim,
    )
    print(
        "[build_model_from_cfg] Using Embedding + BiLSTM + Temporal Attention: "
        f"numeric_dim={num_numeric}, cat_cardinalities={cat_cards}"
    )
    return model


if __name__ == "__main__":
    if cfg.input_dim is None:
        cfg.input_dim = 21
    model = build_model_from_cfg(cfg)
    print(model)
