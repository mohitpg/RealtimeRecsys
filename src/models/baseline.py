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

    def encode(self, batch: SequenceBatch) -> torch.Tensor:
        items = batch.item_ids
        b, t = items.shape
        pos = torch.arange(t, device=items.device).clamp(max=self.cfg.max_len - 1)
        x = self.drop(self.item_emb(items) + self.pos_emb(pos).unsqueeze(0))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=items.device), diagonal=1)
        x = self.encoder(x, mask=causal, src_key_padding_mask=~batch.pad_mask)
        return self.norm(x)

    def item_table(self) -> torch.Tensor:
        return self.item_emb.weight

    def user_states(self, batch: SequenceBatch) -> torch.Tensor: # returns last state
        states = self.encode(batch)
        last_state = (batch.lengths-1).clamp(min=0)
        return states[torch.arange(len(last_state)),last_state]

    def retrieval_scores(self, batch: SequenceBatch) -> torch.Tensor:
        scores = self.user_states(batch) @ self.item_table().T
        scores[:, PAD] = float("-inf")
        return scores

    def training_losses(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        """Full-softmax next-item CE over supervised (positive-next) positions."""
        states = self._encode(batch)  # [B,T,d]
        logits = states @ self.item_table().T  # [B,T,N]
        logits[..., PAD] = float("-inf")
        targets = batch.retrieval_targets  # [B,T]; PAD where no positive next item
        valid = (targets != PAD) & batch.pad_mask
        if not torch.any(valid):
            loss = states.sum() * 0.0
        else:
            loss = F.cross_entropy(logits[valid], targets[valid])
        return {"retrieval": loss, "total": loss}

    @torch.no_grad()
    def recommend(self, batch: SequenceBatch, k: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.retrieval_scores(batch)
        if batch.item_ids.numel():
            scores.scatter_(1, batch.item_ids, float("-inf"))  # exclude history
        return torch.topk(scores, k, dim=-1)
