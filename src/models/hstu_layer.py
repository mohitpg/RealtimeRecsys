import torch
import torch.nn.functional as F
from torch import nn


class RelativeAttentionBias(nn.Module):
    def __init__(self, num_heads: int, num_pos_buckets: int, num_time_buckets: int) -> None:
        super().__init__()
        self.pos_bias = nn.Embedding(num_pos_buckets, num_heads)
        self.time_bias = nn.Embedding(num_time_buckets, num_heads)
        nn.init.zeros_(self.pos_bias.weight)
        nn.init.zeros_(self.time_bias.weight)

    def forward(self, pos_buckets: torch.Tensor, time_buckets: torch.Tensor) -> torch.Tensor:
        p = self.pos_bias(pos_buckets).permute(2, 0, 1).unsqueeze(0)
        t = self.time_bias(time_buckets).permute(0, 3, 1, 2)
        return p + t


class HSTULayer(nn.Module):
    def __init__(
        self,
        d: int,
        num_heads: int,
        d_qk: int,
        d_v: int,
        num_pos_buckets: int,
        num_time_buckets: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d, self.h, self.d_qk, self.d_v = d, num_heads, d_qk, d_v
        self.norm_in = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, 2 * num_heads * d_v + 2 * num_heads * d_qk) # single mlp for U,V,Q,K
        self.norm_av = nn.LayerNorm(num_heads * d_v)
        self.f2 = nn.Linear(num_heads * d_v, d)
        self.rab = RelativeAttentionBias(num_heads, num_pos_buckets, num_time_buckets)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,  # [B,S,d] = [B,2*T,d]
        attn_mask: torch.Tensor,  # [B,1,S,S]
        n_valid: torch.Tensor,  # [B]
        pos_buckets: torch.Tensor,  # [S,S]
        time_buckets: torch.Tensor,  # [B,S,S]
    ) -> torch.Tensor:
        B, S, _ = x.shape
        h, d_qk, d_v = self.h, self.d_qk, self.d_v

        uvqk = F.silu(self.f1(self.norm_in(x)))
        u, v, q, k = uvqk.split([h * d_v, h * d_v, h * d_qk, h * d_qk], dim=-1)
        q = q.view(B, S, h, d_qk)
        k = k.view(B, S, h, d_qk)
        v = v.view(B, S, h, d_v)

        scores = torch.einsum("bihd,bjhd->bhij", q, k)
        weights = F.silu(scores + self.rab(pos_buckets, time_buckets))
        weights = weights * attn_mask
        weights = weights / n_valid.clamp(min=1).view(-1, 1, 1, 1).to(weights.dtype)
        av = torch.einsum("bhij,bjhd->bihd", weights, v).reshape(B, S, h * d_v)

        y = self.f2(self.norm_av(av) * u)
        return x + self.dropout(y)
