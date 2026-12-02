import numpy as np
_CHUNK = 5_000

class ServingStore:
    def __init__(self, redis, run_id: str) -> None:
        self.r = redis
        self.run_id = run_id

    def key(self, name: str) -> str:
        return f"{self.run_id}:{name}"

    def clear(self) -> None:
        names = ("emb:item", "emb:action", "sync:sparse_rows", "sync:metadata", "zch:state")
        self.r.delete(*[self.key(n) for n in names])

    def put_rows(self, table: str, rows, values: np.ndarray) -> None:
        values = np.ascontiguousarray(values, dtype="<f4")
        rows = [int(x) for x in rows]
        pipe = self.r.pipeline(transaction=False)
        for s in range(0, len(rows), _CHUNK):
            chunk = {r: values[s + i].tobytes() for i, r in enumerate(rows[s : s + _CHUNK])}
            pipe.hset(self.key(f"emb:{table}"), mapping=chunk)
        pipe.execute()

    def get_rows(self, table: str, rows) -> np.ndarray:
        rows = [int(x) for x in rows]
        out = []
        for s in range(0, len(rows), _CHUNK):
            got = self.r.hmget(self.key(f"emb:{table}"), rows[s : s + _CHUNK])
            missing = [r for r, b in zip(rows[s : s + _CHUNK], got) if b is None]
            if missing:
                raise KeyError(f"{self.key(f'emb:{table}')} has no rows {missing[:10]}")
            out += [np.frombuffer(b, dtype="<f4") for b in got]
        return np.stack(out)

    def get_all(self, table: str) -> tuple[np.ndarray, np.ndarray]:
        h = self.r.hgetall(self.key(f"emb:{table}"))
        rows = np.array([int(k) for k in h], dtype=np.int64)
        return rows, np.stack([np.frombuffer(v, dtype="<f4") for v in h.values()])

    def add_sync_log(self, version: int, rows) -> None:
        self.r.xadd(
            self.key("sync:sparse_rows"),
            {"version": int(version), "rows": np.asarray(rows, dtype="<i8").tobytes()},
        )

    def read_sync_log(self, since_id="0-0") -> list[tuple[bytes, int, np.ndarray]]:
        got = self.r.xread({self.key("sync:sparse_rows"): since_id})
        if not got:
            return []
        return [(eid, int(f[b"version"]), np.frombuffer(f[b"rows"], dtype="<i8")) for eid, f in got[0][1]]

    def last_log_id(self):
        last = self.r.xrevrange(self.key("sync:sparse_rows"), count=1)
        return last[0][0] if last else "0-0"

    def set_meta(self, **fields) -> None:
        self.r.hset(self.key("sync:metadata"), mapping=fields)

    def meta(self) -> dict[str, str]:
        return {k.decode(): v.decode() for k, v in self.r.hgetall(self.key("sync:metadata")).items()}

    def dense_path(self) -> str | None:
        p = self.r.hget(self.key("sync:metadata"), "dense_path")
        return p.decode() if p is not None else None

    def put_zch(self, b: bytes) -> None:
        self.r.set(self.key("zch:state"), b)

    def get_zch(self) -> bytes | None:
        return self.r.get(self.key("zch:state"))
