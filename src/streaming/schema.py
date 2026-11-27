import json
from dataclasses import asdict, dataclass, field
from typing import Self

SEP = (",", ":")

def _dumps(d: dict) -> str:
    return json.dumps(d, separators=SEP)

@dataclass
class FeatureEvent:
    request_id: str
    raw_user_id: int
    raw_item_id: int
    ts: int
    features: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return _dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> Self:
        d = json.loads(s)
        return cls(
            request_id=d["request_id"],
            raw_user_id=int(d["raw_user_id"]),
            raw_item_id=int(d["raw_item_id"]),
            ts=int(d["ts"]),
            features=d.get("features") or {},
        )

@dataclass
class ActionEvent:
    request_id: str
    raw_user_id: int
    raw_item_id: int
    label: int
    ts: int

    def to_json(self) -> str:
        return _dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> Self:
        d = json.loads(s)
        return cls(
            request_id=d["request_id"],
            raw_user_id=int(d["raw_user_id"]),
            raw_item_id=int(d["raw_item_id"]),
            label=int(d["label"]),
            ts=int(d["ts"]),
        )

@dataclass
class Window:
    item_ids: tuple[int, ...]
    labels: tuple[int, ...]
    ts: tuple[int, ...]

    def __post_init__(self) -> None:
        if not (len(self.item_ids) == len(self.labels) == len(self.ts)):
            raise ValueError("Window fields must have equal length")

    def __len__(self) -> int:
        return len(self.item_ids)

    def to_dict(self) -> dict:
        return {
            "item_ids": list(self.item_ids),
            "labels": list(self.labels),
            "ts": list(self.ts),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        return cls(
            item_ids=tuple(int(x) for x in d["item_ids"]),
            labels=tuple(int(x) for x in d["labels"]),
            ts=tuple(int(x) for x in d["ts"]),
        )

@dataclass
class ExampleRecord:
    request_id: str
    user_id: int
    item_id: int
    label: int
    ts: int
    seq_idx: int
    window: Window | None = None

    def to_json(self) -> str:
        d = {
            "request_id": self.request_id,
            "user_id": self.user_id,
            "item_id": self.item_id,
            "label": self.label,
            "ts": self.ts,
            "seq_idx": self.seq_idx,
            "window": self.window.to_dict() if self.window is not None else None,
        }
        return _dumps(d)

    @classmethod
    def from_json(cls, s: str) -> Self:
        d = json.loads(s)
        w = d.get("window")
        return cls(
            request_id=d["request_id"],
            user_id=int(d["user_id"]),
            item_id=int(d["item_id"]),
            label=int(d["label"]),
            ts=int(d["ts"]),
            seq_idx=int(d["seq_idx"]),
            window=Window.from_dict(w) if w is not None else None,
        )

def request_id(raw_user_id: int, raw_item_id: int, ts: int) -> str:
    return f"{raw_user_id}:{raw_item_id}:{ts}"