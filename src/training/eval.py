import torch
from torch.utils.data import DataLoader

from ..data.sequence import PAD, ACTION_PAD, SequenceBatch, SequenceDataset, collate_sequences
from . import metrics

def append_(batch: SequenceBatch) -> tuple[SequenceBatch, torch.Tensor]:
    B, T = batch.item_ids.shape
    new_t = T + 1
    rows = torch.arange(B, device=batch.item_ids.device)
    pos = batch.lengths

    def grow(src: torch.Tensor, pad_value) -> torch.Tensor:
        out = torch.full((B, new_t), pad_value, dtype=src.dtype, device=src.device)
        out[:, :T] = src
        return out

    items = grow(batch.item_ids, PAD)
    actions = grow(batch.action_ids, ACTION_PAD)
    ts = grow(batch.ts, 0)
    labels_ranking = grow(batch.labels_ranking, 0.0)
    retrieval_targets = grow(batch.retrieval_targets, PAD)
    pad_mask = grow(batch.pad_mask.to(torch.long), 0).bool()

    last = (batch.lengths - 1).clamp(min=0)
    items[rows, pos] = batch.target_item
    ts[rows, pos] = batch.ts[rows, last] 
    pad_mask[rows, pos] = True

    grown = SequenceBatch(
        user_ids=batch.user_ids,
        item_ids=items,
        action_ids=actions,
        ts=ts,
        lengths=batch.lengths + 1,
        pad_mask=pad_mask,
        labels_ranking=labels_ranking,
        retrieval_targets=retrieval_targets,
        target_item=batch.target_item,
        target_label=batch.target_label,
    )
    return grown, pos


def _loader(dataset: SequenceDataset, batch_size: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_sequences)


@torch.no_grad()
def evaluate_retrieval(
    model,
    dataset: SequenceDataset,
    ks=(10, 50, 200),
    batch_size: int = 256,
    device: str = "cuda",
    exclude_history: bool = True,
) -> dict[str, float]:
    model.eval().to(device)
    ranks, nlls = [], []
    for batch in _loader(dataset, batch_size):
        batch = batch.to(device)
        scores = model.retrieval_scores(batch)
        target, history = batch.target_item, batch.item_ids
        if hasattr(model, "remap_ids"):  # GR scores ZCH rows, not ids
            target, history = model.remap_ids(target), model.remap_ids(history)
        exclude = history if exclude_history else None
        ranks.append(metrics.target_ranks(scores, target, exclude).cpu())
        nlls.append(metrics.log_perplexity(scores, target).cpu())
    return metrics.retrieval_metrics(torch.cat(ranks), torch.cat(nlls), ks=ks)


@torch.no_grad()
def evaluate_ranking(
    model, dataset: SequenceDataset, batch_size: int = 256, device: str = "cpu"
) -> dict[str, float]:
    model.eval().to(device)
    probs, labels = [], []
    for batch in _loader(dataset, batch_size):
        batch = batch.to(device)
        grown, pos = append_(batch)
        out = model(grown)
        rows = torch.arange(len(pos), device=pos.device)
        logit = out.ranking_logits[rows, pos]
        probs.append(torch.sigmoid(logit).cpu())
        labels.append(batch.target_label.cpu())
    probs, labels = torch.cat(probs), torch.cat(labels)
    return {"NE": metrics.normalized_entropy(probs, labels), "AUC": metrics.roc_auc(probs, labels)}


def evaluate(
    model,
    dataset: SequenceDataset,
    ks=(10, 50, 200),
    batch_size: int = 256,
    device: str = "cpu",
) -> dict[str, float]:
    """All applicable metrics; ranking is skipped for retrieval-only baselines."""
    out = evaluate_retrieval(model, dataset, ks=ks, batch_size=batch_size, device=device)
    if getattr(model, "ranking_head", None) is not None:
        out.update(evaluate_ranking(model, dataset, batch_size=batch_size, device=device))
    return out