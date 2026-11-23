import math
from dataclasses import dataclass

import torch
from torch import nn

from .hstu_layer import HSTULayer


@dataclass(frozen=True)
class HSTUConfig:
    d: int = 64  # model dim
    num_layers: int = 2  # L
    num_heads: int = 2  # h
    d_qk: int = 32
    d_v: int = 32
    max_len: int = 20
    num_pos_buckets: int = 128
    num_time_buckets: int = 32
    time_unit_seconds: float = 60.0 
    time_bucket_base: float = 2.0
    dropout: float = 0.0
    final_layernorm: bool = True


@dataclass
class EncoderOutput:
    tokens: torch.Tensor  # [B,2T,d] 
    item_states: torch.Tensor  # [B,T,d] 
    action_states: torch.Tensor  # [B,T,d] 
    token_mask: torch.Tensor  # [B,2T]


def interleave(item_emb: torch.Tensor, action_emb: torch.Tensor) -> torch.Tensor:
    B, T, d = item_emb.shape
    return torch.stack([item_emb, action_emb], dim=2).reshape(B, 2 * T, d)


class HSTUEncoder(nn.Module):
    def __init__(self, cfg: HSTUConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(
            HSTULayer(
                d=cfg.d,
                num_heads=cfg.num_heads,
                d_qk=cfg.d_qk,
                d_v=cfg.d_v,
                num_pos_buckets=cfg.num_pos_buckets,
                num_time_buckets=cfg.num_time_buckets,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.num_layers)
        )
        self.norm_out = nn.LayerNorm(cfg.d) if cfg.final_layernorm else nn.Identity()

    def _buckets(self, ts_tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        seq = ts_tok.shape[1]
        idx = torch.arange(seq, device=ts_tok.device)
        pos = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, cfg.num_pos_buckets - 1)
        dt = (ts_tok.unsqueeze(2) - ts_tok.unsqueeze(1)).clamp(min=0).float()
        time = (
            (torch.log1p(dt / cfg.time_unit_seconds) / math.log(cfg.time_bucket_base))
            .floor()
            .long()
            .clamp(0, cfg.num_time_buckets - 1)
        )
        return pos, time

    def forward(
        self,
        item_emb: torch.Tensor,  # [B,T,d]
        action_emb: torch.Tensor,  # [B,T,d]
        ts: torch.Tensor,  # [B,T]
        pad_mask: torch.Tensor,  # [B,T] 
    ) -> EncoderOutput:
        x = interleave(item_emb, action_emb)  # [B,S,d], S = 2T
        tok_mask = pad_mask.repeat_interleave(2, dim=1)  # [B,S]
        ts_tok = ts.repeat_interleave(2, dim=1)  # [B,S]
        seq = x.shape[1]

        causal = torch.ones(seq, seq, dtype=torch.bool, device=x.device).tril()
        attn_mask = (causal.unsqueeze(0) & tok_mask.unsqueeze(1)).unsqueeze(1)  # [B,1,S,S]
        n_valid = tok_mask.sum(dim=1)

        pos_buckets, time_buckets = self._buckets(ts_tok)
        for layer in self.layers:
            x = layer(x, attn_mask, n_valid, pos_buckets, time_buckets)
        x = self.norm_out(x)

        return EncoderOutput(
            tokens=x,
            item_states=x[:, 0::2],
            action_states=x[:, 1::2],
            token_mask=tok_mask,
        )
