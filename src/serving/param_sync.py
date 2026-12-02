import torch
import json
import os
import time
from pathlib import Path
from .store import ServingStore

_NOT_DENSE = ("embeddings.", "remap.")

def embedding_tables(model) -> dict[str, torch.Tensor]:
    return {name: emb.weight for name, emb in model.embeddings.ec.embeddings.items()}

def dense_state(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith(_NOT_DENSE)}

class ParamSync:
    def __init__(self, model, store: ServingStore, dense_dir: str, log_path: str) -> None:
        self.model = model
        self.store = store
        self.dense_dir = Path(dense_dir)
        self.dense_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("")  # one log per run
        self.touched: set[int] = set()
        self.sparse_version = 0
        self.dense_version = 0
        self.last: dict = {}

    def touch(self, rows: torch.Tensor) -> None:
        rows = rows[rows > 0]  # never PAD
        self.touched.update(rows.unique().tolist())

    @torch.no_grad()
    def _write_sparse(self, watermark: int) -> dict:
        tables = embedding_tables(self.model)
        rows = sorted(self.touched)
        item_values = tables["item"][rows].float().cpu().numpy()
        self.store.put_rows("item", rows, item_values)
        action = tables["action"].float().cpu().numpy()
        self.store.put_rows("action", range(len(action)), action)
        zch = self.model.remap.state_bytes()
        self.store.put_zch(zch)
        self.store.add_sync_log(self.sparse_version, rows)
        self.store.set_meta(sparse_version=self.sparse_version, watermark=watermark)
        self.touched.clear()
        return self._log(
            kind="sparse",
            version=self.sparse_version,
            watermark=watermark,
            rows=len(rows),
            bytes=item_values.nbytes + action.nbytes,
            zch_bytes=len(zch),
            full_table_bytes=tables["item"].numel() * 4,
        )

    def _write_dense(self, watermark: int) -> dict:
        path = self.dense_dir / f"dense_v{self.dense_version}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dense_state(self.model), tmp)
        os.replace(tmp, path)
        self.store.set_meta(dense_version=self.dense_version, dense_path=str(path), watermark=watermark)
        return self._log(
            kind="dense", version=self.dense_version, watermark=watermark, bytes=path.stat().st_size
        )

    def _log(self, **stats) -> dict:
        stats["wall_time"] = time.time()
        with self.log_path.open("a") as f:
            f.write(json.dumps(stats) + "\n")
        self.last = stats
        return stats

    def export_sparse(self, watermark: int) -> dict:
        self.sparse_version += 1
        return self._write_sparse(watermark)

    def export_dense(self, watermark: int) -> dict:
        self.dense_version += 1
        return self._write_dense(watermark)

    def export_full(self, watermark: int = -1) -> None:
        self.touched = set(range(1, self.model.item_table().shape[0]))
        self._write_sparse(watermark)
        self._write_dense(watermark)
