from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..data.sequence import SequenceBatch
from ..data.sequence import PAD

@dataclass(frozen=True)
class SASRecConfig:
    num_items: int
    d: int = 64
    num_layers: int = 2
    num_heads: int = 2
    max_len: int = 200
    dropout: float = 0.2


class SASRec(nn.Module):
    def __init__(self, cfg: SASRecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(cfg.num_items + 1, cfg.d, padding_idx=PAD)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d,
            nhead=cfg.num_heads,
            dim_feedforward=4 * cfg.d,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(layer, cfg.num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d)
        self.drop = nn.Dropout(cfg.dropout)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[PAD].zero_()