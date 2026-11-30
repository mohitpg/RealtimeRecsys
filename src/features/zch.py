import io

import torch
from torch import nn
from torchrec.modules.mc_modules import LRU_EvictionPolicy, MCHManagedCollisionModule
from torchrec.sparse.jagged_tensor import JaggedTensor

from ..data.sequence import PAD

_EMPTY = torch.iinfo(torch.int64).max


class ZCHRemapper(nn.Module):
    def __init__(self, zch_size: int, eviction_interval: int, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.zch_size = zch_size
        self.mch = MCHManagedCollisionModule(
            zch_size=zch_size,
            device=torch.device(device),
            eviction_policy=LRU_EvictionPolicy(),
            eviction_interval=eviction_interval,
            input_hash_size=2**63 - 1,
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1)
        mask = flat != PAD
        values = flat[mask]
        rows = torch.zeros_like(flat)
        if values.numel() == 0:  # MCH sizes its history buffer from the first call; never feed it 0
            return rows.view_as(ids)
        lengths = torch.tensor([values.numel()], device=values.device)
        slots = self.mch({"item": JaggedTensor(values=values, lengths=lengths)})["item"].values()
        rows[mask] = slots + 1
        return rows.view_as(ids)

    def evicted_rows(self) -> torch.Tensor:
        slots = self.mch.evict()
        if slots is None:
            return torch.empty(0, dtype=torch.long)
        return slots.long() + 1

    def row_to_id(self) -> torch.Tensor:
        raw = self.mch._mch_sorted_raw_ids
        slots = self.mch._mch_remapped_ids_mapping
        used = raw != _EMPTY
        out = torch.full((self.zch_size + 1,), -1, dtype=torch.long, device=raw.device)
        out[slots[used] + 1] = raw[used]
        return out

    def state_bytes(self) -> bytes:
        buf = io.BytesIO()
        torch.save({k: v.cpu() for k, v in self.state_dict().items()}, buf)
        return buf.getvalue()

    def load_state_bytes(self, b: bytes) -> None:
        self.load_state_dict(torch.load(io.BytesIO(b), map_location="cpu", weights_only=True))
