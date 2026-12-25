"""Full unEvicted FP16-accounted reference KV cache."""

from __future__ import annotations

import torch
from torch import Tensor

from llm_kv.policies.base import fp16_kv_bytes, validate_kv_tensors


class FullKV:
    """Exact reference KV cache retaining every token, accounted at FP16 bytes."""

    def __init__(self, name: str = "full_fp16") -> None:
        self.name = name
        self._k: Tensor | None = None
        self._v: Tensor | None = None
        self._positions: list[int] = []
        self._seen_tokens: int = 0

    def update(self, k: Tensor, v: Tensor, attn_weights: Tensor | None = None) -> None:
        del attn_weights
        validate_kv_tensors(k, v)
        new_len = int(k.shape[2])
        if self._k is None or self._v is None:
            self._k = k.detach().clone()
            self._v = v.detach().clone()
        else:
            if k.shape[:2] != self._k.shape[:2] or k.shape[3] != self._k.shape[3]:
                raise ValueError("Incompatible tensor shape for existing KV cache.")
            self._k = torch.cat([self._k, k.detach()], dim=2)
            self._v = torch.cat([self._v, v.detach()], dim=2)
        self._positions.extend(range(self._seen_tokens, self._seen_tokens + new_len))
        self._seen_tokens += new_len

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
        self._positions = []
        self._seen_tokens = 0
