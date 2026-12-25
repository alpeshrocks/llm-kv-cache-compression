"""KIVI-style asymmetric KV-cache quantization policy.

Keys are quantized per-channel across token groups of size ``group_size``.
Values are quantized per-token across channel groups of size ``group_size``.
The most recent ``residual_size`` tokens remain in FP16 until a full group
of ``group_size`` tokens overflows and is flushed to bit-packed storage.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from llm_kv.policies.base import (
    ByteBreakdown,
    packed_quant_bytes,
    validate_kv_tensors,
)


def pack_uint_bits(codes: Tensor, bits: int) -> Tensor:
    """Pack unsigned integer codes in ``[0, 2**bits - 1]`` into a 1D ``uint8`` tensor."""
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported bit width: {bits}. Expected one of (2, 4, 8).")
    flat = codes.detach().to(torch.uint8).reshape(-1)
    if bits == 8:
        return flat.contiguous()

    per_byte = 8 // bits
    numel = int(flat.numel())
    rem = numel % per_byte
    if rem != 0:
        pad = torch.zeros(per_byte - rem, dtype=torch.uint8, device=flat.device)
        flat = torch.cat([flat, pad], dim=0)

    grouped = flat.view(-1, per_byte)
    packed = torch.zeros(grouped.shape[0], dtype=torch.uint8, device=flat.device)
    for slot in range(per_byte):
        packed |= grouped[:, slot] << (slot * bits)
    return packed.contiguous()


def unpack_uint_bits(packed: Tensor, bits: int, numel: int) -> Tensor:
    """Unpack a 1D ``uint8`` buffer back into ``numel`` unsigned integer codes."""
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported bit width: {bits}. Expected one of (2, 4, 8).")
    if bits == 8:
        return packed[:numel].to(torch.uint8).contiguous()

    per_byte = 8 // bits
    mask = (1 << bits) - 1
    parts = [((packed >> (slot * bits)) & mask).to(torch.uint8) for slot in range(per_byte)]
    unpacked = torch.stack(parts, dim=1).reshape(-1)
    return unpacked[:numel].contiguous()


@dataclass(slots=True)
class _QuantizedGroup:
    shape: tuple[int, int, int, int]
    k_packed: Tensor
    k_scale: Tensor  # float16 (B, H, 1, D)
    k_zp: Tensor  # float16 (B, H, 1, D)
    k_numel: int
    v_packed: Tensor
    v_scale: Tensor  # float16 (B, H, T_g, num_d_groups, 1)
    v_zp: Tensor  # float16 (B, H, T_g, num_d_groups, 1)
    v_d_group: int
    v_numel: int
    orig_dtype: torch.dtype
    orig_device: torch.device


def _quantize_asymmetric(x: Tensor, dim: int, bits: int) -> tuple[Tensor, Tensor, Tensor]:
    qmax = float((1 << bits) - 1)
    xf = x.float()
    min_val = xf.amin(dim=dim, keepdim=True)
    max_val = xf.amax(dim=dim, keepdim=True)
    scale = ((max_val - min_val) / qmax).clamp(min=1e-8)
    zp = min_val
    codes = torch.round((xf - zp) / scale).clamp(0.0, qmax).to(torch.uint8)
    return codes, scale.to(torch.float16), zp.to(torch.float16)


def _quantize_group(
    k_chunk: Tensor, v_chunk: Tensor, bits: int, group_size: int
) -> _QuantizedGroup:
    bsz, heads, t_len, head_dim = (int(s) for s in k_chunk.shape)
    orig_dtype = k_chunk.dtype
    orig_device = k_chunk.device

    # Keys: asymmetric per-channel across token group (dim=2).
    k_codes, k_scale, k_zp = _quantize_asymmetric(k_chunk, dim=2, bits=bits)
    k_packed = pack_uint_bits(k_codes, bits)

    # Values: asymmetric per-token across channel groups of size min(group_size, head_dim).
    d_group = min(group_size, head_dim)
    if head_dim % d_group == 0:
        v_grouped = v_chunk.view(bsz, heads, t_len, head_dim // d_group, d_group)
        v_codes, v_scale, v_zp = _quantize_asymmetric(v_grouped, dim=4, bits=bits)
    else:
        # Pad head_dim to a multiple of d_group for uniform grouping, trim codes on read.
        num_dg = (head_dim + d_group - 1) // d_group
        pad_d = num_dg * d_group - head_dim
        v_pad = torch.nn.functional.pad(v_chunk, (0, pad_d), value=0.0)
        v_grouped = v_pad.view(bsz, heads, t_len, num_dg, d_group)
        v_codes_pad, v_scale, v_zp = _quantize_asymmetric(v_grouped, dim=4, bits=bits)
        v_codes = v_codes_pad.view(bsz, heads, t_len, -1)[..., :head_dim]

    v_packed = pack_uint_bits(v_codes, bits)

    return _QuantizedGroup(
        shape=(bsz, heads, t_len, head_dim),
        k_packed=k_packed,
        k_scale=k_scale,
        k_zp=k_zp,
        k_numel=int(k_chunk.numel()),
        v_packed=v_packed,
        v_scale=v_scale,
        v_zp=v_zp,
        v_d_group=d_group,
        v_numel=int(v_chunk.numel()),
        orig_dtype=orig_dtype,
        orig_device=orig_device,
    )


def _dequantize_group(group: _QuantizedGroup, bits: int) -> tuple[Tensor, Tensor]:
    bsz, heads, t_len, head_dim = group.shape

    k_codes = unpack_uint_bits(group.k_packed, bits, group.k_numel).view(
        bsz, heads, t_len, head_dim
    )
    k_hat = k_codes.float() * group.k_scale.float() + group.k_zp.float()

    v_codes = unpack_uint_bits(group.v_packed, bits, group.v_numel).view(
        bsz, heads, t_len, head_dim
    )
    d_group = group.v_d_group
    if head_dim % d_group == 0:
        v_codes_g = v_codes.view(bsz, heads, t_len, head_dim // d_group, d_group)
        v_hat = (v_codes_g.float() * group.v_scale.float() + group.v_zp.float()).view(
            bsz, heads, t_len, head_dim
        )
    else:
        num_dg = (head_dim + d_group - 1) // d_group
        pad_d = num_dg * d_group - head_dim
        v_codes_pad = torch.nn.functional.pad(v_codes, (0, pad_d), value=0)
        v_codes_g = v_codes_pad.view(bsz, heads, t_len, num_dg, d_group)
        v_hat_pad = (v_codes_g.float() * group.v_scale.float() + group.v_zp.float()).view(
            bsz, heads, t_len, -1
        )
        v_hat = v_hat_pad[..., :head_dim]

    return (
        k_hat.to(device=group.orig_device, dtype=group.orig_dtype),
        v_hat.to(device=group.orig_device, dtype=group.orig_dtype),
    )


class KIVIKV:
    """KIVI asymmetric KV-cache quantization with FP16 residual buffer."""

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 32,
        residual_size: int = 32,
        name: str | None = None,
    ) -> None:
        if bits not in (2, 4, 8):
            raise ValueError(f"bits must be one of (2, 4, 8), got {bits}.")
        if group_size < 1:
            raise ValueError("group_size must be >= 1.")
        if residual_size < 0:
            raise ValueError("residual_size must be >= 0.")
        self.bits = bits
        self.group_size = group_size
        self.residual_size = residual_size
        self.name = name or f"kivi_b{bits}_g{group_size}_r{residual_size}"
        self._groups: list[_QuantizedGroup] = []
        self._res_k: Tensor | None = None
        self._res_v: Tensor | None = None
        self._res_orig_dtype: torch.dtype = torch.float32
        self._total_tokens: int = 0

    def update(self, k: Tensor, v: Tensor, attn_weights: Tensor | None = None) -> None:
        del attn_weights
        validate_kv_tensors(k, v)
        self._res_orig_dtype = k.dtype
        # Store residual as float16 to match real FP16 buffer precision.
        k_fp16 = k.detach().to(torch.float16)
        v_fp16 = v.detach().to(torch.float16)

        if self._res_k is None or self._res_v is None:
            self._res_k = k_fp16
            self._res_v = v_fp16
        else:
            if k_fp16.shape[:2] != self._res_k.shape[:2] or k_fp16.shape[3] != self._res_k.shape[3]:
                raise ValueError("Incompatible tensor shape for existing KV cache.")
            self._res_k = torch.cat([self._res_k, k_fp16], dim=2)
            self._res_v = torch.cat([self._res_v, v_fp16], dim=2)

        self._total_tokens += int(k.shape[2])
        self._maybe_flush_full_groups()

    def _maybe_flush_full_groups(self) -> None:
        if self._res_k is None or self._res_v is None:
            return
        while int(self._res_k.shape[2]) >= self.residual_size + self.group_size:
            k_chunk = self._res_k[:, :, : self.group_size, :].to(self._res_orig_dtype)
            v_chunk = self._res_v[:, :, : self.group_size, :].to(self._res_orig_dtype)
            self._groups.append(_quantize_group(k_chunk, v_chunk, self.bits, self.group_size))
            rem_k = self._res_k[:, :, self.group_size :, :]
            rem_v = self._res_v[:, :, self.group_size :, :]
            if int(rem_k.shape[2]) == 0:
                self._res_k = None
                self._res_v = None
                break
            self._res_k = rem_k.contiguous()
            self._res_v = rem_v.contiguous()

    def flush(self, *, flush_all: bool = False) -> None:
        """Flush buffered residual tokens into quantized groups.

        When ``flush_all=True``, quantizes every remaining residual token
        (including a final partial group smaller than ``group_size``).
        """
        if not flush_all:
            self._maybe_flush_full_groups()
            return
        if self._res_k is None or self._res_v is None:
            return
        offset = 0
        total_res = int(self._res_k.shape[2])
        while offset < total_res:
            end = min(offset + self.group_size, total_res)
            k_chunk = self._res_k[:, :, offset:end, :].to(self._res_orig_dtype)
            v_chunk = self._res_v[:, :, offset:end, :].to(self._res_orig_dtype)
            self._groups.append(_quantize_group(k_chunk, v_chunk, self.bits, self.group_size))
            offset = end
        self._res_k = None
        self._res_v = None

    def read(self) -> tuple[Tensor, Tensor]:
        k_parts: list[Tensor] = []
        v_parts: list[Tensor] = []
        for group in self._groups:
            kh, vh = _dequantize_group(group, self.bits)
            k_parts.append(kh)
            v_parts.append(vh)
        if self._res_k is not None and self._res_v is not None:
            k_parts.append(self._res_k.to(self._res_orig_dtype))
            v_parts.append(self._res_v.to(self._res_orig_dtype))
        if not k_parts:
            raise RuntimeError("Cannot read from an empty KV cache.")
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def byte_breakdown(self) -> ByteBreakdown:
        k_numel = sum(g.k_numel for g in self._groups)
        v_numel = sum(g.v_numel for g in self._groups)
        num_groups_k = sum(int(g.k_scale.numel()) for g in self._groups)
        num_groups_v = sum(int(g.v_scale.numel()) for g in self._groups)
        res_k_numel = int(self._res_k.numel()) if self._res_k is not None else 0
        res_v_numel = int(self._res_v.numel()) if self._res_v is not None else 0
        return packed_quant_bytes(
            k_numel=k_numel,
            v_numel=v_numel,
            bits=self.bits,
            num_groups_k=num_groups_k,
            num_groups_v=num_groups_v,
            residual_k_numel=res_k_numel,
            residual_v_numel=res_v_numel,
        )

    def bytes_used(self) -> int:
        return self.byte_breakdown().total_bytes

    def num_tokens(self) -> int:
        return self._total_tokens

    def num_quantized_tokens(self) -> int:
        return sum(g.shape[2] for g in self._groups)

    def num_residual_tokens(self) -> int:
        return int(self._res_k.shape[2]) if self._res_k is not None else 0

    def reset(self) -> None:
        self._groups = []
        self._res_k = None
        self._res_v = None
        self._total_tokens = 0
