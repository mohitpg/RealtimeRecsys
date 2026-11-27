import time
from dataclasses import dataclass
from typing import Callable, Iterator, Union

import numpy as np
import pandas as pd

from .schema import ActionEvent, FeatureEvent, request_id

Event = Union[FeatureEvent, ActionEvent]

FEATURE, ACTION = 0, 1

def replay_events(post: pd.DataFrame, label_lag_mean_s: float = 0.0, seed: int = 0) -> Iterator[Event]:
    rows = post.sort_values(["ts", "user_id", "item_id"], kind="stable").reset_index(drop=True)
    n = len(rows)
    ts = rows["ts"].to_numpy(dtype=np.int64)
    raw_u = rows["raw_user_id"].to_numpy(dtype=np.int64)
    raw_i = rows["raw_item_id"].to_numpy(dtype=np.int64)
    labels = rows["label"].to_numpy(dtype=np.int64)

    if label_lag_mean_s > 0:
        rng = np.random.default_rng(seed)
        lag = np.rint(rng.exponential(label_lag_mean_s, size=n)).astype(np.int64)
    else:
        lag = np.zeros(n, dtype=np.int64)

    ev_ts = np.concatenate([ts, ts + lag])
    kind = np.concatenate([np.full(n, FEATURE), np.full(n, ACTION)])
    row = np.concatenate([np.arange(n), np.arange(n)])
    order = np.lexsort((row, kind, ev_ts))

    for i in order:
        r = int(row[i])
        user, item, t = int(raw_u[r]), int(raw_i[r]), int(ts[r])
        rid = request_id(user, item, t)
        if kind[i] == FEATURE:
            yield FeatureEvent(request_id=rid, raw_user_id=user, raw_item_id=item, ts=int(ev_ts[i]))
        else:
            yield ActionEvent(request_id=rid, raw_user_id=user, raw_item_id=item, label=int(labels[r]), ts=int(ev_ts[i]))

@dataclass
class ProduceStats:
    features: int = 0
    actions: int = 0
    first_ts: int | None = None
    last_ts: int | None = None
    wall_s: float = 0.0

class ReplayProducer:
    def __init__(
        self,
        sink,
        features_topic: str = "features",
        actions_topic: str = "actions",
        rate: float = 0.0,
        flush_every: int = 100000,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self.sink = sink
        self.features_topic = features_topic
        self.actions_topic = actions_topic
        self.rate = rate
        self.flush_every = flush_every
        self.clock = clock
        self.sleep = sleep

    def run(self, events: Iterator[Event], log_every: int = 0, log: Callable[[str], None] = print) -> ProduceStats:
        stats = ProduceStats()
        t0 = self.clock()
        n = 0
        for ev in events:
            if self.rate > 0:
                wait = t0 + n / self.rate - self.clock()
                if wait > 0:
                    self.sleep(wait)
                    
            if isinstance(ev, FeatureEvent):
                self.sink.emit(self.features_topic, ev.request_id, ev.to_json())
                stats.features += 1
            else:
                self.sink.emit(self.actions_topic, ev.request_id, ev.to_json())
                stats.actions += 1
            if stats.first_ts is None:
                stats.first_ts = ev.ts
            stats.last_ts = ev.ts
            n += 1
            if self.flush_every and n % self.flush_every == 0:
                self.sink.flush()
            if log_every and n % log_every == 0:
                el = max(self.clock() - t0, 1e-9)
                log(f"[produce] {n:,} events | {n / el:,.0f} msg/s | event ts {ev.ts}")
        self.sink.flush()
        stats.wall_s = self.clock() - t0
        return stats


