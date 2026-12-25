"""Base protocol, validation helpers, and byte-accounting primitives for KV policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

FP16_BYTES_PER_ELEMENT = 2
FP16_SCALE_ZP_BYTES_PER_GROUP = 4  # 2 bytes scale + 2 bytes zero_point


@dataclass(frozen=True, slots=True)
class ByteBreakdown:
    """Exact byte breakdown for a KV-cache state."""

    code_bytes: int
    metadata_bytes: int
    residual_bytes: int
    fp16_baseline_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.code_bytes + self.metadata_bytes + self.residual_bytes

    @property
    def compression_ratio(self) -> float:
        if self.fp16_baseline_bytes == 0:
            return 0.0
        return self.total_bytes / self.fp16_baseline_bytes


@runtime_checkable
class KVPolicy(Protocol):
    """Unified interface implemented by every KV-cache compression policy.

    All policies operate on canonical 4D KV tensors shaped
    ``(batch, num_heads, seq_len, head_dim)`` and optional attention weight
    tensors shaped ``(batch, num_heads, q_len, kv_len)``.
    """

    name: str

    def update(self, k: Tensor, v: Tensor, attn_weights: Tensor | None = None) -> None:
        """Append new key/value tensors and apply the policy's compression rule."""

    def read(self) -> tuple[Tensor, Tensor]:
        """Return decompressed/retained ``(k, v)`` tensors for attention."""

    def bytes_used(self) -> int:
        """Return exact accounted memory in bytes (packed codes + metadata + residual)."""

    def num_tokens(self) -> int:
        """Return number of token positions currently represented in the cache."""

    def reset(self) -> None:
        """Clear all cached state."""


def fp16_kv_bytes(k_numel: int, v_numel: int) -> int:
    """Exact FP16 byte count for key and value tensors."""
    if k_numel < 0 or v_numel < 0:
        raise ValueError("Element counts must be non-negative.")
    return FP16_BYTES_PER_ELEMENT * (k_numel + v_numel)


def packed_code_bytes(numel: int, bits: int) -> int:
    """Exact byte count required to bit-pack ``numel`` unsigned ``bits``-wide codes."""
    if numel < 0:
        raise ValueError("Element count must be non-negative.")
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported bit width: {bits}. Expected one of (2, 4, 8).")
    return (numel * bits + 7) // 8


def packed_quant_bytes(
    k_numel: int,
    v_numel: int,
    bits: int,
    num_groups_k: int,
    num_groups_v: int,
    residual_k_numel: int = 0,
    residual_v_numel: int = 0,
) -> ByteBreakdown:
    """Compute exact byte breakdown for packed K/V quantization plus FP16 residual."""
    code_bytes = packed_code_bytes(k_numel, bits) + packed_code_bytes(v_numel, bits)
    metadata_bytes = FP16_SCALE_ZP_BYTES_PER_GROUP * (num_groups_k + num_groups_v)
    residual_bytes = fp16_kv_bytes(residual_k_numel, residual_v_numel)
    baseline_bytes = fp16_kv_bytes(k_numel + residual_k_numel, v_numel + residual_v_numel)
    return ByteBreakdown(
        code_bytes=code_bytes,
        metadata_bytes=metadata_bytes,
        residual_bytes=residual_bytes,
        fp16_baseline_bytes=baseline_bytes,
    )


def validate_kv_tensors(k: Tensor, v: Tensor) -> None:
    """Validate that K and V share canonical 4D shape ``(B, H, T, D)``."""
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors (batch, heads, seq_len, head_dim), got k={tuple(k.shape)}, v={tuple(v.shape)}."
        )
    if k.shape != v.shape:
        raise ValueError(f"K and V shapes must match, got k={tuple(k.shape)}, v={tuple(v.shape)}.")
    if k.shape[2] == 0:
        raise ValueError("Sequence length dimension must be non-empty.")


def reduce_attention_scores(attn_weights: Tensor, target_len: int) -> Tensor:
    """Reduce attention weights ``(B, H, Q, K_len)`` to 1D per-token mass ``(K_len,)``.

    Averages across batch and head dimensions and sums across query positions
    so score magnitude reflects total attention mass received per cached token.
    """
    if attn_weights.ndim != 4:
        raise ValueError(
            f"Expected 4D attn_weights (B, H, Q, K_len), got {tuple(attn_weights.shape)}."
        )
    kv_len = int(attn_weights.shape[-1])
    if kv_len > target_len:
        raise ValueError(
            f"attn_weights key length ({kv_len}) exceeds available token count ({target_len})."
        )
    # Mean over (batch, head), sum over queries.
    mass = attn_weights.detach().float().mean(dim=(0, 1)).sum(dim=0)
    if kv_len == target_len:
        return mass
    padded = torch.zeros(target_len, dtype=torch.float32, device=mass.device)
    padded[:kv_len] = mass
    return padded
