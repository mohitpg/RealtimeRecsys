import math
import time
from typing import Callable
from torch.nn.utils import clip_grad_norm_
from ..data.sequence import SequenceExample, collate_sequences, make_train_example
from ..serving.param_sync import ParamSync
from ..streaming.schema import ExampleRecord
from ..streaming.transport import Message

class OnlineTrainer:
    def __init__(
        self,
        model,
        opt,
        sync: ParamSync,
        online: bool,
        batch_size: int,
        grad_clip: float,
        max_len: int,
        sparse_interval_s: int,
        dense_interval_s: int,
        device: str = "cuda",
    ) -> None:
        self.model = model
        self.opt = opt
        self.sync = sync
        self.online = online
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.max_len = max_len
        self.sparse_interval_s = sparse_interval_s
        self.dense_interval_s = dense_interval_s
        self.device = device
        self.buffer: list[SequenceExample] = []
        self.watermark: int | None = None
        self.next_sparse: int | None = None
        self.next_dense: int | None = None
        self.records = self.windows = self.steps = 0
        self.loss_sum = 0.0
        self.loss_n = 0

    def process(self, msgs: list[Message]) -> None:
        for m in msgs:
            rec = ExampleRecord.from_json(m.value)
            self.records += 1
            self._advance_clock(rec.ts)
            if self.online and rec.window is not None:
                w = rec.window
                self.buffer.append(make_train_example(rec.user_id, w.item_ids, w.labels, w.timestamps, self.max_len))
                self.windows += 1
                if len(self.buffer) >= self.batch_size:
                    self._train_step()

    def next_boundary(self, ts: int, interval_s: int) -> int:
        return (ts // interval_s + 1) * interval_s

    def _advance_clock(self, ts: int) -> None:
        if self.watermark is None:
            self.watermark = ts
            self.next_sparse = self.next_boundary(ts, self.sparse_interval_s)
            self.next_dense = self.next_boundary(ts, self.dense_interval_s)
            return
        wm = max(self.watermark, ts)
        sparse_due, dense_due = wm >= self.next_sparse, wm >= self.next_dense
        if self.online and (sparse_due or dense_due):
            self._train_step()
            if sparse_due:
                self.sync.export_sparse(self.watermark)
            if dense_due:
                self.sync.export_dense(self.watermark)
        if sparse_due:
            self.next_sparse = self.next_boundary(wm, self.sparse_interval_s)
        if dense_due:
            self.next_dense = self.next_boundary(wm, self.dense_interval_s)
        self.watermark = wm

    def _train_step(self) -> None:
        if not self.buffer:
            return
        batch = collate_sequences(self.buffer).to(self.device)
        self.buffer = []
        rows = self.model.remap_batch(batch)  # ZCH uses here (train mode)
        losses = self.model.training_losses_rows(rows)
        self.opt.zero_grad()
        losses["total"].backward()
        clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.opt.step()
        self.sync.touch(rows.item_ids)
        self.sync.touch(self.model.remap.evicted_rows())
        total = float(losses["total"])
        if not math.isfinite(total):
            raise FloatingPointError(f"non-finite loss {total} at step {self.steps}")
        self.steps += 1
        self.loss_sum += total
        self.loss_n += 1

    def finish(self) -> None:
        if self.online and self.watermark is not None:
            self._train_step()
            self.sync.export_sparse(self.watermark)
            self.sync.export_dense(self.watermark)

    def format_stats(self, elapsed_s: float) -> str:
        loss = self.loss_sum / self.loss_n if self.loss_n else float("nan")
        self.loss_sum, self.loss_n = 0.0, 0
        last = self.sync.last
        return (
            f"[online] records={self.records:,} windows={self.windows:,} steps={self.steps:,} "
            f"loss={loss:.4f} rec/s={self.records / max(elapsed_s, 1e-9):,.0f} watermark={self.watermark} "
            f"sparse_v={self.sync.sparse_version} dense_v={self.sync.dense_version} "
            f"last_sync={last.get('kind')}:{last.get('rows', '-')} rows/{last.get('bytes', 0):,} B"
        )

    def run(
        self,
        source,
        poll_batch: int = 1000,
        poll_timeout_s: float = 1.0,
        idle_exit_s: float | None = None,
        log_every_s: float = 10.0,
        should_stop: Callable[[], bool] = lambda: False,
        log: Callable[[str], None] = print,
    ) -> None:
        self.model.train(self.online)
        start = last_msg = last_log = time.monotonic()
        while not should_stop():
            msgs = source.poll(poll_batch, poll_timeout_s)
            now = time.monotonic()
            if msgs:
                self.process(msgs)
                last_msg = now
            elif idle_exit_s is not None and now - last_msg >= idle_exit_s:
                break
            if log_every_s and now - last_log >= log_every_s:
                log(self.format_stats(now - start))
                last_log = now
        self.finish()
        log(self.format_stats(time.monotonic() - start))