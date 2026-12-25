from dataclasses import replace

import numpy as np
import torch

from ..data.sequence import collate_sequences, make_train_example
from ..streaming.sequence_state import SequenceState
from ..training.eval import append_
from .param_sync import embedding_tables
from .store import ServingStore
from ..models.model import GRModel, GRModelConfig


class ServingModel:
    def __init__(self, run_id: str, redis, device: str = "cuda") -> None:
        self.device = torch.device(device)
        self.model = GRModel(GRModelConfig(zch_size=4000, eviction_interval=100)).to(self.device).eval()
        self.max_len = 200
        self.store = ServingStore(redis, run_id)
        if not self.store.meta():
            raise RuntimeError(f"run {run_id!r} has no synced params; start train_online.py first")
        self.seq = SequenceState(redis)
        self.dense_version: int | None = None
        self.row_to_id = self.model.remap.row_to_id()
        self.last_log_id = self.store.last_log_id()
        tables = embedding_tables(self.model)
        for name in tables:
            rows, values = self.store.get_all(name)
            self._write_rows(name, rows, values)
        self._load_zch()
        self._load_dense()

    @torch.no_grad()
    def _write_rows(self, table: str, rows: np.ndarray, values: np.ndarray) -> None:
        idx = torch.as_tensor(rows, device=self.device)
        embedding_tables(self.model)[table][idx] = torch.from_numpy(values.copy()).to(self.device)

    def _load_zch(self) -> None:
        self.model.remap.load_state_bytes(self.store.get_zch())
        self.row_to_id = self.model.remap.row_to_id().cpu()

    def _load_dense(self) -> None:
        version = int(self.store.meta()["dense_version"])
        if version != self.dense_version:
            state = torch.load(self.store.dense_path(), map_location=self.device, weights_only=True)
            self.model.load_state_dict(state, strict=False)
            self.dense_version = version

    def refresh(self) -> int:
        entries = self.store.read_sync_log(self.last_log_id)
        if not entries:
            return 0
        rows = np.unique(np.concatenate([r for _, _, r in entries]))
        if len(rows):
            self._write_rows("item", rows, self.store.get_rows("item", rows))
        action_rows, action = self.store.get_all("action")
        self._write_rows("action", action_rows, action)
        self._load_zch()
        self._load_dense()
        self.last_log_id = entries[-1][0]
        return len(rows)

    def meta(self) -> dict[str, str]:
        return self.store.meta()

    @torch.no_grad()
    def score_at(self, requests: list[tuple[int, int, int]]) -> np.ndarray:
        if not requests:
            return np.zeros(0, dtype=np.float32)
        windows = self.seq.get_windows([(u, s) for u, _, s in requests], self.max_len)
        examples = []
        for (user, item, seq_idx), (wi, wl, wt) in zip(requests, windows):
            if len(wi) == 0:
                raise ValueError(f"user {user} has no history before seq_idx {seq_idx}")
            examples.append(replace(make_train_example(user, wi, wl, wt, self.max_len), target_item=item))
        grown, pos = append_(collate_sequences(examples).to(self.device))
        logits = self.model(grown).ranking_logits[torch.arange(len(pos), device=pos.device), pos]
        return torch.sigmoid(logits).cpu().numpy()

    def score(self, user: int, items: list[int]) -> np.ndarray:
        n = self.seq.length(user)
        return self.score_at([(user, item, n) for item in items])

    @torch.no_grad()
    def recommend(self, user: int, k: int, candidates: int) -> tuple[list[int], np.ndarray]:
        n = self.seq.length(user)
        wi, wl, wt = self.seq.get_window(user, n, n)  # full history
        if len(wi) == 0:
            raise ValueError(f"user {user} has no history")
        batch = collate_sequences([make_train_example(user, wi, wl, wt, self.max_len)]).to(self.device)
        k_fetch = min(candidates + max(0, n - self.max_len), self.model.item_table().shape[0])
        _, rows = self.model.recommend(batch, k=k_fetch)
        ids = self.row_to_id[rows[0].cpu()]
        ids = ids[(ids > 0) & ~torch.isin(ids, torch.from_numpy(wi))]  # drop rows that hold no id, and seen items
        ids = ids[:candidates].tolist()
        probs = self.score(user, ids)
        top = np.argsort(-probs, kind="stable")[:k]
        return [ids[i] for i in top], probs[top]
