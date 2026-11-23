from dataclasses import dataclass, field
import torch
from torch import nn
from ..data.sequence import SequenceBatch
from ..features.embeddings import Embeddings
from .encoder import EncoderOutput, HSTUConfig, HSTUEncoder
from .heads import RankingHead, RetrievalHead
NUM_ACTIONS = 3

@dataclass(frozen=True)
class GRModelConfig:
    num_items: int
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
    def __init__(self, cfg: GRModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hstu.d
        self.embeddings = Embeddings(num_items=cfg.num_items, action_vocab=NUM_ACTIONS, dim=d)
        self.encoder = HSTUEncoder(cfg.hstu)
        self.ranking_head = RankingHead(d, cfg.ranking_hidden, cfg.num_tasks)
        self.retrieval_head = RetrievalHead(d, temperature=cfg.retrieval_temperature)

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

    def training_losses(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        out = self(batch)
        ranking = self.ranking_head.loss(out.ranking_logits, batch.labels_ranking, batch.pad_mask)
        retrieval = self.retrieval_head.in_batch_softmax_loss(
            out.retrieval_queries, batch.retrieval_targets, self.item_table(), batch.pad_mask
        )
        return {"ranking": ranking, "retrieval": retrieval, "total": ranking + retrieval}

    @torch.no_grad()
    def recommend(self, batch: SequenceBatch, k: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
        out = self(batch)
        last = (batch.lengths - 1).clamp(min=0)
        queries = out.retrieval_queries[torch.arange(len(last)), last]  # [B,d]
        return self.retrieval_head.topk(queries, self.item_table(), k=k, exclude=batch.item_ids)
