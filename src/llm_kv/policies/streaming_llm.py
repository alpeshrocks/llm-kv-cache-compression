"""StreamingLLM KV-cache eviction policy (attention sinks + recent window)."""

from __future__ import annotations

import torch
from torch import Tensor

from llm_kv.policies.base import fp16_kv_bytes, validate_kv_tensors


class StreamingLLMKV:
    """Retains the first ``n_sink`` tokens and the most recent ``window_size`` tokens."""

    def __init__(self, n_sink: int, window_size: int, name: str | None = None) -> None:
        if n_sink < 0:
            raise ValueError("n_sink must be >= 0.")
        if window_size < 0:
            raise ValueError("window_size must be >= 0.")
        if n_sink + window_size < 1:
            raise ValueError("n_sink + window_size must be >= 1.")
        self.n_sink = n_sink
        self.window_size = window_size
        self.name = name or f"streaming_s{n_sink}_w{window_size}"
        self._k: Tensor | None = None
        self._v: Tensor | None = None
        self._positions: list[int] = []
        self._seen_tokens: int = 0

    @property
    def max_tokens(self) -> int:
        return self.n_sink + self.window_size

    def update(self, k: Tensor, v: Tensor, attn_weights: Tensor | None = None) -> None:
        del attn_weights
        validate_kv_tensors(k, v)
        new_len = int(k.shape[2])
        if self._k is None or self._v is None:
            k_cat = k.detach().clone()
            v_cat = v.detach().clone()
        else:
            if k.shape[:2] != self._k.shape[:2] or k.shape[3] != self._k.shape[3]:
                raise ValueError("Incompatible tensor shape for existing KV cache.")
            k_cat = torch.cat([self._k, k.detach()], dim=2)
            v_cat = torch.cat([self._v, v.detach()], dim=2)

        self._positions.extend(range(self._seen_tokens, self._seen_tokens + new_len))
        self._seen_tokens += new_len

        total = len(self._positions)
        if total > self.max_tokens:
            sink_count = min(self.n_sink, total)
            sink_idx = list(range(sink_count))
            if self.window_size > 0:
                recent_start = max(sink_count, total - self.window_size)
                recent_idx = list(range(recent_start, total))
            else:
                recent_idx = []
            keep_idx = sink_idx + recent_idx
            idx_t = torch.tensor(keep_idx, dtype=torch.long, device=k_cat.device)
            self._k = k_cat.index_select(2, idx_t).contiguous()
            self._v = v_cat.index_select(2, idx_t).contiguous()
            self._positions = [self._positions[i] for i in keep_idx]
        else:
            self._k = k_cat
            self._v = v_cat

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
