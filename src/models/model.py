from dataclasses import dataclass, field, replace
import torch
from torch import nn
from ..data.sequence import SequenceBatch
from ..features.embeddings import Embeddings
from .encoder import EncoderOutput, HSTUConfig, HSTUEncoder
from .heads import RankingHead, RetrievalHead
from ..features.zch import ZCHRemapper

NUM_ACTIONS = 3

@dataclass(frozen=True)
class GRModelConfig:
    zch_size: int
    eviction_interval: int = 100
    hstu: HSTUConfig = field(default_factory=HSTUConfig)
    ranking_hidden: tuple[int, ...] = (64,)
    num_tasks: int = 1
    retrieval_temperature: float = 0.1


@dataclass
class GRModelOutput:
    encoder: EncoderOutput
    ranking_logits: torch.Tensor
    retrieval_queries: torch.Tensor


class GRModel(nn.Module):
    def __init__(self, cfg: GRModelConfig, device: str = "cuda") -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hstu.d
        self.remap = ZCHRemapper(cfg.zch_size, cfg.eviction_interval, device)
        self.embeddings = Embeddings(num_items=cfg.zch_size, action_vocab=NUM_ACTIONS, dim=d)
        self.encoder = HSTUEncoder(cfg.hstu)
        self.ranking_head = RankingHead(d, cfg.ranking_hidden, cfg.num_tasks)
        self.retrieval_head = RetrievalHead(d, temperature=cfg.retrieval_temperature)

    def remap_ids(self, t: torch.Tensor) -> torch.Tensor:
        return self.remap(t)

    def remap_batch(self, batch: SequenceBatch) -> SequenceBatch:
        parts = [batch.item_ids, batch.retrieval_targets, batch.target_item]
        rows = self.remap(torch.cat([p.reshape(-1) for p in parts])).split([p.numel() for p in parts])
        item, ret, tgt = (r.view_as(p) for r, p in zip(rows, parts))
        return replace(batch, item_ids=item, retrieval_targets=ret, target_item=tgt)

    def item_table(self) -> torch.Tensor:
        return self.embeddings.item_table()

    def retrieval_scores(self, batch: SequenceBatch) -> torch.Tensor:
        out = self(batch)
        last = (batch.lengths - 1).clamp(min=0)
        queries = out.retrieval_queries[torch.arange(len(last), device=last.device), last]
        return self.retrieval_head.scores(queries, self.item_table())

    def forward(self, batch: SequenceBatch) -> GRModelOutput:
        emb = self.embeddings(batch.features())
        enc = self.encoder(emb["item"], emb["action"], batch.ts, batch.pad_mask)
        return GRModelOutput(
            encoder=enc,
            ranking_logits=self.ranking_head(enc.item_states),
            retrieval_queries=self.retrieval_head(enc.action_states),
        )

    def forward_rows(self, rows: SequenceBatch) -> GRModelOutput:
        emb = self.embeddings(rows.features())
        enc = self.encoder(emb["item"], emb["action"], rows.ts, rows.pad_mask)
        return GRModelOutput(
            encoder=enc,
            ranking_logits=self.ranking_head(enc.item_states),
            retrieval_queries=self.retrieval_head(enc.action_states),
        )
    
    def training_losses_rows(self, rows: SequenceBatch) -> dict[str, torch.Tensor]:
        out = self.forward_rows(rows)
        ranking = self.ranking_head.loss(out.ranking_logits, rows.labels_ranking, rows.pad_mask)
        retrieval = self.retrieval_head.in_batch_softmax_loss(
            out.retrieval_queries, rows.retrieval_targets, self.item_table(), rows.pad_mask
        )
        return {"ranking": ranking, "retrieval": retrieval, "total": ranking + retrieval}

    def _last_queries(self, rows: SequenceBatch) -> torch.Tensor:
        out = self.forward_rows(rows)
        last = (rows.lengths - 1).clamp(min=0)
        return out.retrieval_queries[torch.arange(len(last), device=last.device), last]

    def forward(self, batch: SequenceBatch) -> GRModelOutput:
        return self.forward_rows(self.remap_batch(batch))

    def training_losses(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        return self.training_losses_rows(self.remap_batch(batch))

    def retrieval_scores(self, batch: SequenceBatch) -> torch.Tensor:
        queries = self._last_queries(self.remap_batch(batch))
        return self.retrieval_head.scores(queries, self.item_table())

    @torch.no_grad()
    def recommend(self, batch: SequenceBatch, k: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self.remap_batch(batch)
        queries = self._last_queries(rows)
        return self.retrieval_head.topk(queries, self.item_table(), k=k, exclude=rows.item_ids)
