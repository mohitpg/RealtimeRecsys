import torch

def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
    sparse_optimizer: str = "adamw",
    sparse_lr: float = 0.05,
) -> torch.optim.Optimizer:
    if sparse_optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper

    params = dict(model.named_parameters())
    sparse = {k: p for k, p in params.items() if k.startswith("embeddings.")}
    dense = {k: p for k, p in params.items() if not k.startswith("embeddings.")}
    return CombinedOptimizer(
        [
            ("sparse", KeyedOptimizerWrapper(sparse, lambda ps: torch.optim.Adagrad(ps, lr=sparse_lr, weight_decay=0.0))),
            ("dense", KeyedOptimizerWrapper(dense, lambda ps: torch.optim.AdamW(ps, lr=lr, weight_decay=weight_decay))),
        ]
    )