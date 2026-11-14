"""Offline metrics."""

import math

import torch

from ..data.sequence import PAD


def target_ranks(
    scores: torch.Tensor,  # [B, N] higher = better; PAD column already -inf
    targets: torch.Tensor,  # [B] target item id
    exclude: torch.Tensor | None = None,  # [B, T] history item ids to mask out
) -> torch.Tensor:
    """0-based rank of each target = number of items scoring strictly higher."""
    scores = scores.clone()
    if exclude is not None:
        scores.scatter_(1, exclude, float("-inf"))
    target_scores = scores.gather(1, targets.view(-1, 1))  # target is never in exclude
    return (scores > target_scores).sum(dim=1)


def hit_rate_at_k(ranks: torch.Tensor, k: int) -> float:
    return (ranks < k).float().mean().item()


def ndcg_at_k(ranks: torch.Tensor, k: int) -> float:
    hit = ranks < k
    gain = torch.where(hit, 1.0 / torch.log2(ranks.float() + 2.0), torch.zeros_like(ranks, dtype=torch.float))
    return gain.mean().item()


def log_perplexity(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-example NLL of the true next item under the full-item softmax.

    Returns the [B] vector so callers can pool across batches before meaning.
    """
    logprobs = torch.log_softmax(scores, dim=1)
    return -logprobs.gather(1, targets.view(-1, 1)).squeeze(1)


def normalized_entropy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Cross-entropy of predictions divided by the entropy of the base rate.

    NE < 1 means the model beats always-predicting the mean (Monolith's metric).
    """
    p = probs.clamp(1e-7, 1 - 1e-7)
    y = labels.float()
    ce = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean().item()
    base = y.mean().clamp(1e-7, 1 - 1e-7).item()
    entropy = -(base * math.log(base) + (1 - base) * math.log(1 - base))
    return ce / entropy if entropy > 0 else float("nan")


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Rank-based AUC (Mann-Whitney U); average ranks handle ties."""
    labels = labels.bool()
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = torch.empty_like(scores, dtype=torch.double)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.double)
    # average ranks within tie groups so AUC is exact under duplicate scores
    sorted_scores = scores[order].double()
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2.0  # mean of 1-based ranks
        i = j + 1
    auc = (ranks[labels].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return auc


def retrieval_metrics(ranks: torch.Tensor, nll: torch.Tensor, ks=(10, 50, 200)) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ks:
        out[f"HR@{k}"] = hit_rate_at_k(ranks, k)
        out[f"NDCG@{k}"] = ndcg_at_k(ranks, k)
    out["log_perplexity"] = nll.mean().item()
    return out


__all__ = [
    "PAD",
    "target_ranks",
    "hit_rate_at_k",
    "ndcg_at_k",
    "log_perplexity",
    "normalized_entropy",
    "roc_auc",
    "retrieval_metrics",
]
