from dataclasses import dataclass
from pathlib import Path
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from ..data.sequence import SequenceDataset, collate_sequences
from .optimizer import build_optimizer

@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "cpu"
    log_every: int = 50
    ckpt_path: str | None = None
    sparse_optimizer: str = "adamw"
    sparse_lr: float = 0.05

def save_checkpoint(path: str, model, opt, epoch: int, step: int):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "step": step},
        path,
    )

def load_checkpoint(path: str, model, opt, map_location="cuda") -> dict:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if opt is not None and hasattr(opt, "init_state"):
        opt.init_state()
        opt.zero_grad(set_to_none=True)
    model.load_state_dict(ckpt["model"])
    if opt is not None and "opt" in ckpt:
        opt.load_state_dict(ckpt["opt"])
    return {"epoch": ckpt.get("epoch", 0), "step": ckpt.get("step", 0)}

def train(
        model,
        cfg: TrainConfig,
        train_set: SequenceDataset,
        val_set: SequenceDataset | None = None,
        evaluate_fn = None,
        resume_path: str | Path | None = None,
) -> torch.nn.Module:
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    model.to(device)

    loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_sequences)
    opt = build_optimizer(model, cfg.lr, cfg.weight_decay, cfg.sparse_optimizer, cfg.sparse_lr)

    start_epoch, step = 0, 0
    if resume_path is not None:
        state = load_checkpoint(resume_path, model, opt, map_location=device)
        start_epoch, step = state["epoch"] + 1, state["step"]
        print(f"resumed from {resume_path} at epoch {start_epoch}, step {step}")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        running: dict[str, float] = {}
        for batch in loader:
            batch = batch.to(device)
            losses = model.training_losses(batch)
            opt.zero_grad()
            losses["total"].backward()
            clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            step += 1

            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v)
            if step % cfg.log_every == 0:
                msg = " ".join(f"{k}={v:.4f}" for k, v in losses.items())
                print(f"epoch {epoch} step {step} {msg}")

        if val_set is not None and evaluate_fn is not None:
            metrics = evaluate_fn(model, val_set)
            print(f"[epoch {epoch}] val " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        if cfg.ckpt_path is not None:
            save_checkpoint(cfg.ckpt_path, model, opt, epoch, step)

    return model
    


