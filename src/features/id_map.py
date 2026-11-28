from typing import Iterable
import pandas as pd
SEED_CHUNK = 10000

class IdMap:
    def __init__(self, redis, kind: str) -> None:
        if kind not in ("user", "item"):
            raise ValueError(f"kind must be 'user' or 'item', got {kind!r}")
        self.r = redis
        self.kind = kind
        self.key = f"idmap:{kind}"
        self.next_key = f"idmap:{kind}:next"
        self.rev_key = f"idmap:{kind}:rev" if kind == "item" else None
        self._cache: dict[str, int] = {}

    def seed_from_parquet(self, df: pd.DataFrame) -> int:
        pairs = df[[f"raw_{self.kind}_id", f"{self.kind}_id"]].drop_duplicates()
        raws = pairs.iloc[:, 0].astype(str).tolist()
        ids = pairs.iloc[:, 1].astype(int).tolist()

        for s in range(0, len(raws), SEED_CHUNK):
            chunk = dict(zip(raws[s : s + SEED_CHUNK], ids[s : s + SEED_CHUNK]))
            pipe = self.r.pipeline(transaction=False)
            pipe.hset(self.key, mapping=chunk)
            if self.rev_key is not None:
                pipe.hset(self.rev_key, mapping={i: raw for raw, i in chunk.items()})
            pipe.execute()

        max_id = max(ids) if ids else 0
        cur = self.r.get(self.next_key)
        if cur is None or int(cur) < max_id + 1:
            self.r.set(self.next_key, max_id + 1)
        return len(raws)

    def get(self, raw) -> int | None:
        k = str(raw)
        hit = self._cache.get(k)
        if hit is not None:
            return hit
        v = self.r.hget(self.key, k)
        if v is None:
            return None
        self._cache[k] = int(v)
        return self._cache[k]

    def get_or_assign(self, raw) -> int:
        k = str(raw)
        hit = self.get(k)
        if hit is not None:
            return hit
        if self.r.get(self.next_key) is None:
            self.r.set(self.next_key,1)
        new = int(self.r.incr(self.next_key)) - 1
        if self.r.hsetnx(self.key, k, new):
            if self.rev_key is not None:
                self.r.hset(self.rev_key, new, k)
            out = new
        else:
            out = int(self.r.hget(self.key, k))
        self._cache[k] = out
        return out

    def get_or_assign_many(self, raws: Iterable) -> list[int]:
        keys = [str(x) for x in raws]
        misses = list(dict.fromkeys(k for k in keys if k not in self._cache))
        if misses:
            for k, v in zip(misses, self.r.hmget(self.key, misses)):
                if v is not None:
                    self._cache[k] = int(v)
            for k in misses:
                if k not in self._cache:
                    self.get_or_assign(k)
        return [self._cache[k] for k in keys]

    def raw_of(self, id_: int) -> int | None:
        if self.rev_key is None:
            raise ValueError("reverse map is only kept for items")
        v = self.r.hget(self.rev_key, int(id_))
        return int(v) if v is not None else None

    def next_id(self) -> int:
        v = self.r.get(self.next_key)
        return int(v) if v is not None else 1
        