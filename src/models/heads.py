import torch
import torch.nn.functional as F
from torch import nn

from ..data.sequence import PAD


class RankingHead(nn.Module):
    def __init__(self, d: int, hidden_dims: tuple[int, ...] = (64,), num_tasks: int = 1) -> None:
        super().__init__()
        self.num_tasks = num_tasks
        dims = (d, *hidden_dims)
        layers: list[nn.Module] = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.SiLU()]
        layers.append(nn.Linear(dims[-1], num_tasks))
        self.mlp = nn.Sequential(*layers)

    def forward(self, item_states: torch.Tensor) -> torch.Tensor:
        logits = self.mlp(item_states)
        return logits.squeeze(-1) if self.num_tasks == 1 else logits

    def probabilities(self, item_states: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(item_states))

    @staticmethod
    def loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        per_pos = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        mask = mask.to(per_pos.dtype)
        return (per_pos * mask).sum() / mask.sum().clamp(min=1)


class RetrievalHead(nn.Module):
    def __init__(self, d: int, item_dim: int | None = None, temperature: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(d, item_dim or d)
        self.temperature = temperature

    def forward(self, action_states: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(action_states), dim=-1)

    def scores(self, queries: torch.Tensor, item_table: torch.Tensor) -> torch.Tensor:
        logits = queries @ F.normalize(item_table, dim=-1).t() / self.temperature
        logits[..., PAD] = float("-inf")
        return logits

    def topk(
        self,
        queries: torch.Tensor,  # [B, dq]
        item_table: torch.Tensor,  # [N, dq]
        k: int = 10,
        exclude: torch.Tensor | None = None,  # [B, T] item ids to mask 
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ranked candidate list: (scores [B,k], item_ids [B,k])."""
        logits = self.scores(queries, item_table)
        if exclude is not None:
            logits.scatter_(1, exclude, float("-inf"))
        return torch.topk(logits, k, dim=-1)

    def in_batch_softmax_loss(
        self,
        queries: torch.Tensor,  # [B,T,dq] 
        targets: torch.Tensor,  # [B,T]
        item_table: torch.Tensor,  # [N, dq]
        mask: torch.Tensor | None = None,  # [B,T]
    ) -> torch.Tensor:
        valid = targets != PAD
        if mask is not None:
            valid = valid & mask
        if not torch.any(valid):
            return queries.sum() * 0.0

        q = queries[valid]  # [M, dq]
        t = targets[valid]  # [M]
        cand = F.normalize(item_table[t], dim=-1)  # [M, dq]
        logits = q @ cand.t() / self.temperature  # [M, M]

        same_target = t.unsqueeze(0) == t.unsqueeze(1)  # [M, M]
        false_neg = same_target & ~torch.eye(len(t), dtype=torch.bool, device=t.device)
        logits = logits.masked_fill(false_neg, float("-inf"))

        labels = torch.arange(len(t), device=logits.device)
        return F.cross_entropy(logits, labels)
