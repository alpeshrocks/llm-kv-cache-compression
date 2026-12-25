"""SnapKV observation-window pooled-attention eviction policy."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from llm_kv.policies.base import fp16_kv_bytes, validate_kv_tensors


class SnapKVKV:
    """Selects prompt KV tokens using pooled attention from a recent observation window."""

    def __init__(
        self,
        budget: int,
        observation_window: int = 8,
        kernel_size: int = 5,
        name: str | None = None,
    ) -> None:
        if budget < 1:
            raise ValueError("budget must be >= 1.")
        if observation_window < 1:
            raise ValueError("observation_window must be >= 1.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        self.budget = budget
        self.observation_window = min(observation_window, budget)
        self.kernel_size = kernel_size
        self.name = name or f"snapkv_b{budget}_o{self.observation_window}"
        self._k: Tensor | None = None
        self._v: Tensor | None = None
        self._scores: Tensor | None = None
        self._positions: list[int] = []
        self._seen_tokens: int = 0

    @property
    def max_tokens(self) -> int:
        return self.budget

    def _pool_scores(self, raw_scores: Tensor) -> Tensor:
        if raw_scores.numel() <= 1 or self.kernel_size == 1:
            return raw_scores
        pad = self.kernel_size // 2
        pooled = F.avg_pool1d(
            raw_scores.view(1, 1, -1),
            kernel_size=self.kernel_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )
        return pooled.view(-1)

    def _extract_observation_scores(self, attn_weights: Tensor, target_len: int) -> Tensor:
        if attn_weights.ndim != 4:
            raise ValueError(
                f"Expected 4D attn_weights (B, H, Q, K_len), got {tuple(attn_weights.shape)}."
            )
        q_len = int(attn_weights.shape[2])
        kv_len = int(attn_weights.shape[3])
        if kv_len > target_len:
            raise ValueError(
                f"attn_weights key length ({kv_len}) exceeds available token count ({target_len})."
            )
        obs_q = min(self.observation_window, q_len)
        obs_slice = attn_weights[:, :, -obs_q:, :].detach().float()
        mean_mass = obs_slice.mean(dim=(0, 1)).sum(dim=0)
        if kv_len < target_len:
            padded = torch.zeros(target_len, dtype=torch.float32, device=mean_mass.device)
            padded[:kv_len] = mean_mass
            return padded
        return mean_mass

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
            scores = torch.cat([self._scores, new_scores], dim=0)

        self._positions.extend(range(self._seen_tokens, self._seen_tokens + new_len))
        self._seen_tokens += new_len

        total = len(self._positions)
        if attn_weights is not None:
            obs_scores = self._extract_observation_scores(attn_weights, target_len=total)
            scores = scores + obs_scores.to(device=scores.device, dtype=torch.float32)

        if total > self.budget:
            obs_keep = min(self.observation_window, total)
            prefix_len = total - obs_keep
            prefix_keep = self.budget - obs_keep
            recent_idx = list(range(prefix_len, total))

            if prefix_keep > 0 and prefix_len > 0:
                pooled_prefix = self._pool_scores(scores[:prefix_len])
                top_vals = torch.topk(
                    pooled_prefix, k=min(prefix_keep, prefix_len), largest=True, sorted=False
                ).indices
                prefix_idx = sorted(int(i) for i in top_vals.tolist())
            else:
                prefix_idx = []

            keep_idx = prefix_idx + recent_idx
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
