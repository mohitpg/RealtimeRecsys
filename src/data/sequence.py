from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

PAD = 0
ACTION_PAD = 0

@dataclass(frozen=True)
class UserSequence:
    user_id: int
    item_ids: np.ndarray
    labels: np.ndarray
    ts: np.ndarray

@dataclass(frozen=True)
class SplitSequences:
    users: list[UserSequence]
    num_val: int
    num_test: int

def build_user_sequences(df: pd.DataFrame, num_val: int = 1, num_test: int = 1, min_train_len: int = 1) -> SplitSequences:
    seqs = []
    for user_id, group in df.groupby("user_id",sort=True):
        seqs.append(
            UserSequence(
                user_id=int(user_id),
                item_ids=group["item_id"].to_numpy(dtype=np.int32),
                labels=group["label"].to_numpy(dtype=np.int8),
                ts=group["ts"].to_numpy(dtype=np.int64),
            )
        )
    min_history = num_val + num_test + min_train_len
    final = [s for s in seqs if len(s.item_ids) >= min_history]
    return SplitSequences(users = final, num_val = num_val, num_test = num_test)

@dataclass
class SequenceItem:
    user_id: int
    item_ids: np.ndarray
    action_ids: np.ndarray
    ts: np.ndarray
    labels_ranking: np.ndarray
    retrieval_targets: np.ndarray
    target_item: int = PAD
    target_label: int = 0

def make_train_example(
    user_id: int,
    items: Sequence[int] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    ts: Sequence[int] | np.ndarray,
    max_len: int,
) -> SequenceItem:
    items = np.asarray(items, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    ts = np.asarray(ts, dtype=np.int64)
    start = max(0, len(items) - max_len)
    items, labels, ts = items[start:], labels[start:], ts[start:]
    t = len(items)
    retrieval = np.zeros(t, dtype=np.int64)
    if t > 1:
        retrieval[:-1] = np.where(labels[:-1] == 1, items[1:], PAD)
    return SequenceItem(
        user_id=int(user_id),
        item_ids=items,
        action_ids=labels + 1,
        ts=ts,
        labels_ranking=labels.astype(np.float32),
        retrieval_targets=retrieval,
    )


class SequenceDataset(Dataset):

    def __init__(self, split: SplitSequences, mode: str, max_len: int = 200):
        if max_len < 1:
            raise ValueError("max_len must be >= 1")
        self.split = split
        self.mode = mode
        self.max_len = max_len
        self.eval_cases: list[tuple[int, int]] = []
        if mode != "train":
            tot = split.num_test + split.num_val
            for userid, _ in enumerate(split.users):
                if mode == "val":
                    for pos in range(tot, split.num_test, -1):
                        self.eval_cases.append((userid, pos))
                if mode == "test":
                    for pos in range(split.num_test, 0, -1):
                        self.eval_cases.append((userid, pos))

    def __len__(self) -> int:
        return len(self.split.users) if self.mode == "train" else len(self.eval_cases)

    def __getitem__(self, idx: int) -> SequenceItem:
        if self.mode == "train":
            user = self.split.users[idx]
            end = len(user.item_ids) - (self.split.num_test + self.split.num_val)
            return make_train_example(
                user.user_id,
                user.item_ids[:end],
                user.labels[:end],
                user.ts[:end],
                self.max_len,
            )
        
        userid, pos = self.eval_cases[idx]
        user = self.split.users[userid]
        end = len(user.item_ids) - pos
        return self.make_eval_prefix(user, end)
    
    def window(self, user: UserSequence, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        start = max(0, end - self.max_len)
        return (
            user.item_ids[start:end].astype(np.int64),
            user.labels[start:end].astype(np.int64),
            user.ts[start:end].astype(np.int64),
        )


    def make_eval_prefix(self, user: UserSequence, end: int) -> SequenceItem:
        items, labels, ts = self.window(user, end)
        n = len(items)

        return SequenceItem(
            user_id=user.user_id,
            item_ids=items,
            action_ids=labels + 1,
            ts=ts,
            labels_ranking=np.zeros(n, dtype=np.float32),
            retrieval_targets=np.zeros(n, dtype=np.int64),
            target_item=int(user.item_ids[end]),
            target_label=int(user.labels[end]),
        )

def make_datasets(
    df: pd.DataFrame,
    max_len: int = 200,
    num_val: int = 1,
    num_test: int = 1,
    min_train_len: int = 1,
) -> tuple[SequenceDataset, SequenceDataset, SequenceDataset]:

    split = build_user_sequences(df=df, num_test=num_test, num_val=num_val, min_train_len=min_train_len)
    return (
        SequenceDataset(split, "train", max_len),
        SequenceDataset(split, "val", max_len),
        SequenceDataset(split, "test", max_len),
    )

@dataclass
class SequenceBatch:
    user_ids: torch.Tensor  # [B] int64
    item_ids: torch.Tensor  # [B,T] int64
    action_ids: torch.Tensor  # [B,T] int64
    ts: torch.Tensor  # [B,T] int64
    lengths: torch.Tensor  # [B] int64
    pad_mask: torch.Tensor  # [B,T] bool
    labels_ranking: torch.Tensor  # [B,T] float32
    retrieval_targets: torch.Tensor  # [B,T] int64
    target_item: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    target_label: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))

    def features(self) -> dict[str, torch.Tensor]:
        return {"item":self.item_ids, "action":self.action_ids}
    
    def to(self, device: torch.device | str) -> "SequenceBatch":
        move = lambda t: t.to(device)
        return SequenceBatch(**{k: move(v) for k, v in self.__dict__.items()})

def collate_sequences(items: list[SequenceItem]) -> SequenceBatch:
    B = len(items)
    T = torch.tensor([len(i.item_ids) for i in items], dtype=torch.long)
    T_max = int(T.max().item()) if B else 0

    def pad(attr: str, dtype: torch.dtype, pad_val: float = PAD) -> torch.Tensor:
        out = torch.full((B, T_max), pad_val, dtype=dtype)
        for i, item in enumerate(items):
            arr = torch.as_tensor(getattr(item, attr))
            out[i,:len(arr)] = arr

        return out
    
    pad_mask = torch.arange(T_max).unsqueeze(0) < T.unsqueeze(1)
    return SequenceBatch(
        user_ids=torch.tensor([i.user_id for i in items], dtype=torch.long),
        item_ids=pad("item_ids", torch.long),
        action_ids=pad("action_ids", torch.long, pad_val=ACTION_PAD),
        ts=pad("ts", torch.long, pad_val=0),
        lengths=T,
        pad_mask=pad_mask,
        labels_ranking=pad("labels_ranking", torch.float32, pad_val=0.0),
        retrieval_targets=pad("retrieval_targets", torch.long, pad_val=PAD),
        target_item=torch.tensor([i.target_item for i in items], dtype=torch.long),
        target_label=torch.tensor([i.target_label for i in items], dtype=torch.long),
    )
