import hashlib
from typing import Iterable, Sequence

import numpy as np

RECORD_BYTES = 16
RECORD_DTYPE = np.dtype(
    {
        "names": ["item", "label", "ts"],
        "formats": ["<i4", "i1", "<i8"],
        "offsets": [0, 4, 8],
        "itemsize": RECORD_BYTES,
    }
)

SEQ_PREFIX = "seq:"


def encode_records(items: Sequence[int], labels: Sequence[int], ts: Sequence[int]) -> bytes:
    n = len(items)
    rec = np.zeros(n, dtype=RECORD_DTYPE)
    rec["item"] = np.asarray(items, dtype=np.int32)
    rec["label"] = np.asarray(labels, dtype=np.int8)
    rec["ts"] = np.asarray(ts, dtype=np.int64)
    return rec.tobytes()


def decode_records(buf: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(buf) % RECORD_BYTES:
        raise ValueError(f"sequence buffer length {len(buf)} is not a multiple of {RECORD_BYTES}")
    rec = np.frombuffer(buf, dtype=RECORD_DTYPE)
    return (
        rec["item"].astype(np.int64),
        rec["label"].astype(np.int64),
        rec["ts"].astype(np.int64),
    )


def emit_window(emit_seed: int, user_id: int, seq_idx: int) -> bool:
    """Attach a training window with probability ``1/n_u`` (``n_u = seq_idx + 1``)"""
    n_u = seq_idx + 1
    h = hashlib.blake2b(f"{emit_seed}:{user_id}:{seq_idx}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") * n_u < (1 << 64)


class SequenceState:
    def __init__(self, redis, prefix: str = SEQ_PREFIX) -> None:
        self.r = redis
        self.prefix = prefix

    def key(self, user_id: int) -> str:
        return f"{self.prefix}{int(user_id)}"


    def append(self, user_id: int, item_id: int, label: int, ts: int) -> int:
        new_len = self.r.append(self.key(user_id), encode_records([item_id], [label], [ts]))
        return int(new_len)//RECORD_BYTES - 1

    def append_many(self, events: Iterable[tuple[int, int, int, int]]) -> list[int]:
        pipe = self.r.pipeline(transaction=False)
        n = 0
        for user, item, label, ts in events:
            pipe.append(self.key(user), encode_records([item], [label], [ts]))
            n += 1
        if n == 0:
            return []
        return [int(x)//RECORD_BYTES - 1 for x in pipe.execute()]

    def put_history(self, pipe, user_id: int, items, labels, ts) -> None:
        pipe.append(self.key(user_id), encode_records(items, labels, ts))

    def seed_histories(self, df, users_per_pipeline: int = 1000) -> tuple[int, int]:
        pipe = self.r.pipeline(transaction=False)
        n_users = n_events = 0
        for user_id, g in df.groupby("user_id", sort=True):
            self.put_history(
                pipe, int(user_id), g["item_id"].to_numpy(), g["label"].to_numpy(), g["ts"].to_numpy()
            )
            n_users += 1
            n_events += len(g)
            if n_users % users_per_pipeline == 0:
                pipe.execute()
        pipe.execute()
        return n_users, n_events


    def length(self, user_id: int) -> int:
        return int(self.r.strlen(self.key(user_id))) // RECORD_BYTES

    @staticmethod
    def _range(end_idx: int, max_len: int) -> tuple[int, int]:
        start = max(0, end_idx - max_len)
        return start * RECORD_BYTES, end_idx * RECORD_BYTES - 1

    def get_window(
        self, user_id: int, end_idx: int, max_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if end_idx <= 0 or max_len <= 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty.copy(), empty.copy()
        lo, hi = self._range(end_idx, max_len)
        return decode_records(self.r.getrange(self.key(user_id), lo, hi))

    def get_windows(
        self, requests: Sequence[tuple[int, int]], max_len: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        out = [decode_records(b"") for _ in requests]
        todo = [(j, u, e) for j, (u, e) in enumerate(requests) if e > 0 and max_len > 0]
        if not todo:
            return out
        pipe = self.r.pipeline(transaction=False)
        for _, user, end_idx in todo:
            pipe.getrange(self.key(user), *self._range(end_idx, max_len))
        for (j, _, _), buf in zip(todo, pipe.execute()):
            out[j] = decode_records(buf)
        return out