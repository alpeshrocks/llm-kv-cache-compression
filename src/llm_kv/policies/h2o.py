"""Heavy-Hitter Oracle (H2O) KV-cache eviction policy."""

from __future__ import annotations

import torch
from torch import Tensor

from llm_kv.policies.base import fp16_kv_bytes, reduce_attention_scores, validate_kv_tensors


class H2OKV:
    """Retains top cumulative-attention heavy hitters plus a recent sliding window."""

    def __init__(
        self,
        heavy_hitter_size: int,
        recent_size: int,
        decay: float = 1.0,
        name: str | None = None,
    ) -> None:
        if heavy_hitter_size < 0:
            raise ValueError("heavy_hitter_size must be >= 0.")
        if recent_size < 0:
            raise ValueError("recent_size must be >= 0.")
        if heavy_hitter_size + recent_size < 1:
            raise ValueError("heavy_hitter_size + recent_size must be >= 1.")
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0.0, 1.0].")
        self.heavy_hitter_size = heavy_hitter_size
        self.recent_size = recent_size
        self.decay = decay
        self.name = name or f"h2o_hh{heavy_hitter_size}_r{recent_size}"
        self._k: Tensor | None = None
        self._v: Tensor | None = None
        self._scores: Tensor | None = None
        self._positions: list[int] = []
        self._seen_tokens: int = 0

    @property
    def max_tokens(self) -> int:
        return self.heavy_hitter_size + self.recent_size

    def update(self, k: Tensor, v: Tensor, attn_weights: Tensor | None = None) -> None:
        validate_kv_tensors(k, v)
        new_len = int(k.shape[2])
        if self._k is None or self._v is None or self._scores is None:
            k_cat = k.detach().clone()
            v_cat = v.detach().clone()
            scores = torch.zeros(new_len, dtype=torch.float32, device=k.device)
        else:
            if k.shape[:2] != self._k.shape[:2] or k.shape[3] != self._k.shape[3]:
                raise ValueError("Incompatible tensor shape for existing KV cache.")
            k_cat = torch.cat([self._k, k.detach()], dim=2)
            v_cat = torch.cat([self._v, v.detach()], dim=2)
            new_scores = torch.zeros(new_len, dtype=torch.float32, device=self._scores.device)
            scores = torch.cat([self._scores * self.decay, new_scores], dim=0)

        self._positions.extend(range(self._seen_tokens, self._seen_tokens + new_len))
        self._seen_tokens += new_len

        total = len(self._positions)
        if attn_weights is not None:
            added = reduce_attention_scores(attn_weights, target_len=total)
            scores = scores + added.to(device=scores.device, dtype=torch.float32)

        if total > self.max_tokens:
            if self.recent_size > 0:
                recent_start = max(0, total - self.recent_size)
                recent_idx = list(range(recent_start, total))
                cand_scores = scores[:recent_start]
            else:
                recent_start = total
                recent_idx = []
                cand_scores = scores

            hh_keep = min(self.heavy_hitter_size, recent_start)
            if hh_keep > 0:
                top_vals = torch.topk(cand_scores, k=hh_keep, largest=True, sorted=False).indices
                hh_idx = sorted(int(i) for i in top_vals.tolist())
            else:
                hh_idx = []

            keep_idx = hh_idx + recent_idx
            idx_t = torch.tensor(keep_idx, dtype=torch.long, device=k_cat.device)
            self._k = k_cat.index_select(2, idx_t).contiguous()
            self._v = v_cat.index_select(2, idx_t).contiguous()
            self._scores = scores.index_select(0, idx_t.to(scores.device)).contiguous()
            self._positions = [self._positions[i] for i in keep_idx]
        else:
            self._k = k_cat
            self._v = v_cat
            self._scores = scores

    def read(self) -> tuple[Tensor, Tensor]:
        if self._k is None or self._v is None:
            raise RuntimeError("Cannot read from an empty KV cache.")
        return self._k, self._v

    def bytes_used(self) -> int:
        if self._k is None or self._v is None:
            return 0
        return fp16_kv_bytes(int(self._k.numel()), int(self._v.numel()))

    def num_tokens(self) -> int:
        return len(self._positions)

    def retained_positions(self) -> tuple[int, ...]:
        return tuple(self._positions)

    def reset(self) -> None:
        self._k = None
        self._v = None
        self._scores = None
        self._positions = []
        self._seen_tokens = 0
