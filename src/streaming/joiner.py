import time
from dataclasses import asdict, dataclass
from typing import Callable, NamedTuple, Union, Self
from ..features.id_map import IdMap
from .schema import ActionEvent, ExampleRecord, FeatureEvent, Window
from .sequence_state import SequenceState, emit_window
from .transport import Message
from cachetools import LRUCache

Event = Union[FeatureEvent, ActionEvent]
PENDING = "join:pending"
_OTHER = {"feat": "act", "act": "feat"}

def _key(side: str, rid: str) -> str:
    return f"join:{side}:{rid}"

def _parse(side: str, value) -> Event:
    return FeatureEvent.from_json(value) if side == "feat" else ActionEvent.from_json(value)

@dataclass
class JoinerConfig:
    features_topic: str = "features"
    actions_topic: str = "actions"
    examples_topic: str = "examples"
    mem_capacity: int = 100000
    max_lag_s: int = 604800
    emit_seed: int = 0
    max_len: int = 200
    poll_batch: int = 1000
    poll_timeout_s: float = 1.0

@dataclass
class JoinerStats:
    consumed: int = 0
    joined: int = 0
    windows: int = 0
    spilled: int = 0
    redis_hits: int = 0
    expired_feat: int = 0
    expired_act: int = 0
    duplicates: int = 0

    @property
    def expired(self) -> int:
        return self.expired_feat + self.expired_act

class _Entry(NamedTuple):
    event: Event
    topic: str
    offset: int


class _Orphans(LRUCache):
    def __init__(self, maxsize: int) -> None:
        super().__init__(maxsize)
        self.spilled: dict[tuple[str, str], Event] = {}

    def popitem(self):
        key, entry = super().popitem()
        self.spilled[key] = entry.event
        return key, entry

class Joiner:
    def __init__(self, source, sink, redis, cfg: JoinerConfig) -> None:
        self.source = source
        self.sink = sink
        self.r = redis
        self.cfg = cfg
        self.user_map = IdMap(redis, "user")
        self.item_map = IdMap(redis, "item")
        self.seq = SequenceState(redis)
        self._side_of = {cfg.features_topic: "feat", cfg.actions_topic: "act"}
        self._mem = _Orphans(cfg.mem_capacity)
        self.watermark: int | None = None
        self._topic_max: dict[str, int] = {}  # max event ts seen per input topic
        self.stats = JoinerStats()

    def mem_size(self) -> int:
        return len(self._mem)

    def format_stats(self) -> str:
        s = asdict(self.stats)
        return (
            f"[joiner] consumed={s['consumed']:,} joined={s['joined']:,} windows={s['windows']:,} "
            f"orphans(mem={self.mem_size():,} redis={self.r.zcard(PENDING):,}) "
            f"spilled={s['spilled']:,} expired(feat={s['expired_feat']:,} act={s['expired_act']:,}) "
            f"dup={s['duplicates']:,} watermark={self.watermark}"
        )

    def step(self) -> int:
        msgs = self.source.poll(self.cfg.poll_batch, self.cfg.poll_timeout_s)
        if msgs:
            self.process_batch(msgs)
        return len(msgs)

    def run(
        self,
        idle_exit_s: float | None = None,
        log_every_s: float = 10.0,
        should_stop: Callable[[], bool] = lambda: False,
        log: Callable[[str], None] = print,
    ) -> JoinerStats:
        last_msg = last_log = time.monotonic()
        while not should_stop():
            n = self.step()
            now = time.monotonic()
            if n:
                last_msg = now
            elif idle_exit_s is not None and now - last_msg >= idle_exit_s:
                break
            if log_every_s and now - last_log >= log_every_s:
                log(self.format_stats())
                last_log = now
        self.close()
        log(self.format_stats())
        return self.stats

    def close(self) -> None:
        while self._mem:
            self._mem.popitem()
        self._write_spills()
        self.sink.flush()
        self.source.commit({t: self.source.position(t) for t in self._side_of})

    def process_batch(self, msgs: list[Message]) -> None:
        parsed = []
        for m in msgs:
            side = self._side_of[m.topic]
            parsed.append((side, _parse(side, m.value), m))
        for _, ev, m in parsed:
            self._topic_max[m.topic] = max(self._topic_max.get(m.topic, ev.ts), ev.ts)
        if len(self._topic_max) == len(self._side_of):
            self.watermark = min(self._topic_max.values())
        self.stats.consumed += len(parsed)

        need = list(dict.fromkeys((_OTHER[side], ev.request_id) for side, ev, _ in parsed if (_OTHER[side], ev.request_id) not in self._mem))

        redis_hits = {}
        if need:
            redis_hits = {k: v for k, v in zip(need, self.r.mget([_key(*k) for k in need])) if v is not None}

        spilled = self._mem.spilled
        redis_matched: list[tuple[str, str]] = []
        joined: list[tuple[FeatureEvent, ActionEvent]] = []

        for side, ev, m in parsed:
            own, other = (side, ev.request_id), (_OTHER[side], ev.request_id)
            if other in self._mem:
                match = self._mem.pop(other).event
            elif other in spilled:
                match = spilled.pop(other)
            elif other in redis_hits:
                match = _parse(other[0], redis_hits.pop(other))
                redis_matched.append(other)
                self.stats.redis_hits += 1
            elif own in self._mem or own in spilled:
                self.stats.duplicates += 1
                continue
            else:
                self._mem[own] = _Entry(ev, m.topic, m.offset)
                continue
            joined.append((ev, match) if side == "feat" else (match, ev))

        self._emit(joined)
        self._write_spills()
        self._expire(keep={f"{s}:{rid}" for s, rid in redis_matched})
        self.sink.flush()
        self.source.commit(self._commit_offsets())

        pipe = self.r.pipeline(transaction=False)
        for side, rid in redis_matched:
            pipe.delete(_key(side, rid)) # delete matched Redis orphans only after the commit
            pipe.zrem(PENDING, f"{side}:{rid}")
        pipe.execute()

    def _write_spills(self) -> None:
        pipe = self.r.pipeline(transaction=False)
        for (side, rid), ev in self._mem.spilled.items():
            pipe.set(_key(side, rid), ev.to_json())
            pipe.zadd(PENDING, {f"{side}:{rid}": ev.ts})
        pipe.execute()
        self.stats.spilled += len(self._mem.spilled)
        self._mem.spilled.clear()

    def _expire(self, keep: set[str]) -> None:
        if self.watermark is None:
            return
        thr = self.watermark - self.cfg.max_lag_s
        for key in [k for k, e in self._mem.items() if e.event.ts < thr]:
            del self._mem[key]
            self._count_expired(key[0])

        members = [m.decode() for m in self.r.zrangebyscore(PENDING, "-inf", f"({thr}")]
        members = [m for m in members if m not in keep]
        if members:
            pipe = self.r.pipeline(transaction=False)
            for m in members:
                side, rid = m.split(":", 1)
                pipe.delete(_key(side, rid))
                self._count_expired(side)
            pipe.zrem(PENDING, *members)
            pipe.execute()

    def _count_expired(self, side: str) -> None:
        if side == "feat":
            self.stats.expired_feat += 1
        else:
            self.stats.expired_act += 1

    def _commit_offsets(self) -> dict[str, int]:
        out = {t: self.source.position(t) for t in self._side_of}
        for e in self._mem.values():
            out[e.topic] = min(out[e.topic], e.offset)
        return out

    def _emit(self, joined: list[tuple[FeatureEvent, ActionEvent]]) -> None:
        if not joined:
            return
        users = self.user_map.get_or_assign_many([f.raw_user_id for f, _ in joined])
        items = self.item_map.get_or_assign_many([f.raw_item_id for f, _ in joined])
        seq_idxs = self.seq.append_many(
            (u, i, a.label, f.ts) for (f, a), u, i in zip(joined, users, items)
        )
        want = [
            j for j, (u, s) in enumerate(zip(users, seq_idxs)) if emit_window(self.cfg.emit_seed, u, s)
        ]
        windows: dict[int, Window] = {}
        if want:
            got = self.seq.get_windows([(users[j], seq_idxs[j] + 1) for j in want], self.cfg.max_len)
            for j, (wi, wl, wt) in zip(want, got):
                windows[j] = Window(tuple(wi.tolist()), tuple(wl.tolist()), tuple(wt.tolist()))
        for j, (f, a) in enumerate(joined):
            rec = ExampleRecord(
                request_id=f.request_id,
                user_id=users[j],
                item_id=items[j],
                label=a.label,
                ts=f.ts,
                seq_idx=seq_idxs[j],
                window=windows.get(j),
            )
            self.sink.emit(self.cfg.examples_topic, str(users[j]), rec.to_json())
        self.stats.joined += len(joined)
        self.stats.windows += len(windows)
    