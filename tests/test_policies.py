"""Property and unit tests for KV-cache compression policies."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm_kv.attention_sim import uncached_causal_attention
from llm_kv.policies import (
    H2OKV,
    KIVIKV,
    FullKV,
    KVPolicy,
    SlidingWindowKV,
    SnapKVKV,
    StreamingLLMKV,
    fp16_kv_bytes,
    pack_uint_bits,
    unpack_uint_bits,
)


def _rand_kv(
    seq_len: int, heads: int = 2, dim: int = 16, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn((1, heads, seq_len, dim), generator=g),
        torch.randn((1, heads, seq_len, dim), generator=g),
    )


def test_full_kv_matches_uncached_causal_attention() -> None:
    g = torch.Generator().manual_seed(123)
    q = torch.randn((1, 4, 32, 16), generator=g)
    k = torch.randn((1, 4, 32, 16), generator=g)
    v = torch.randn((1, 4, 32, 16), generator=g)

    ref_out, ref_w = uncached_causal_attention(q, k, v, causal=True)
    policy = FullKV()
    assert isinstance(policy, KVPolicy)
    policy.update(k, v, attn_weights=ref_w)
    k_c, v_c = policy.read()
    pol_out, _ = uncached_causal_attention(q, k_c, v_c, causal=True)

    assert torch.allclose(pol_out, ref_out, atol=1e-6, rtol=1e-5)
    assert policy.num_tokens() == 32
    assert policy.bytes_used() == fp16_kv_bytes(int(k.numel()), int(v.numel()))


@settings(max_examples=40, deadline=None)
@given(
    chunks=st.lists(st.integers(min_value=1, max_value=12), min_size=1, max_size=10),
    budget=st.integers(min_value=4, max_value=24),
)
def test_eviction_policies_obey_budget_property(chunks: list[int], budget: int) -> None:
    heads, dim = 2, 8
    max_bytes = fp16_kv_bytes(1 * heads * budget * dim, 1 * heads * budget * dim)
    n_sink = min(3, max(1, budget - 1))
    hh = max(1, budget // 2)
    recent = max(1, budget - hh)

    policies = [
        SlidingWindowKV(window_size=budget),
        StreamingLLMKV(n_sink=n_sink, window_size=budget - n_sink),
        H2OKV(heavy_hitter_size=hh, recent_size=recent),
        SnapKVKV(budget=budget, observation_window=min(4, max(1, budget // 2)), kernel_size=3),
    ]

    for pol in policies:
        for step, chunk_len in enumerate(chunks):
            k, v = _rand_kv(chunk_len, heads=heads, dim=dim, seed=step + 7)
            total_after = pol.num_tokens() + chunk_len
            attn = torch.softmax(torch.randn((1, heads, chunk_len, total_after)), dim=-1)
            pol.update(k, v, attn_weights=attn)

            assert pol.num_tokens() <= budget
            assert pol.bytes_used() <= max_bytes
            kc, vc = pol.read()
            assert kc.shape == vc.shape
            assert kc.shape[2] == pol.num_tokens()


def test_streaming_llm_always_retains_sinks_and_recent() -> None:
    n_sink = 4
    window_size = 12
    pol = StreamingLLMKV(n_sink=n_sink, window_size=window_size)
    k, v = _rand_kv(64, heads=2, dim=16, seed=9)
    pol.update(k, v)
    pos = pol.retained_positions()
    assert len(pos) == n_sink + window_size
    assert pos[:n_sink] == (0, 1, 2, 3)
    assert pos[n_sink:] == tuple(range(64 - window_size, 64))

    # Append 5 more tokens one by one and confirm invariants hold.
    for i in range(5):
        ki, vi = _rand_kv(1, heads=2, dim=16, seed=50 + i)
        pol.update(ki, vi)
        pos = pol.retained_positions()
        assert pos[:n_sink] == (0, 1, 2, 3)
        total_seen = 64 + i + 1
        assert pos[n_sink:] == tuple(range(total_seen - window_size, total_seen))


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("numel", [1, 3, 4, 7, 16, 33])
def test_pack_unpack_round_trip(bits: int, numel: int) -> None:
    qmax = (1 << bits) - 1
    codes = torch.randint(0, qmax + 1, (numel,), dtype=torch.uint8)
    packed = pack_uint_bits(codes, bits)
    expected_bytes = (numel * bits + 7) // 8
    assert packed.numel() == expected_bytes
    unpacked = unpack_uint_bits(packed, bits, numel)
    assert torch.equal(codes, unpacked)


def test_kivi_bytes_and_mse_monotonicity() -> None:
    k, v = _rand_kv(256, heads=4, dim=32, seed=42)
    full = FullKV()
    full.update(k, v)
    fp16_bytes = full.bytes_used()

    bytes_by_bits: dict[int, int] = {}
    k_mse_by_bits: dict[int, float] = {}
    v_mse_by_bits: dict[int, float] = {}

    for bits in (8, 4, 2):
        pol = KIVIKV(bits=bits, group_size=32, residual_size=32)
        pol.update(k, v)
        bd = pol.byte_breakdown()
        assert bd.total_bytes == bd.code_bytes + bd.metadata_bytes + bd.residual_bytes
        assert bd.total_bytes == pol.bytes_used()
        k_hat, v_hat = pol.read()
        assert k_hat.shape == k.shape
        assert v_hat.shape == v.shape

        bytes_by_bits[bits] = bd.total_bytes
        k_mse_by_bits[bits] = float(torch.nn.functional.mse_loss(k_hat, k).item())
        v_mse_by_bits[bits] = float(torch.nn.functional.mse_loss(v_hat, v).item())

    assert fp16_bytes > bytes_by_bits[8] > bytes_by_bits[4] > bytes_by_bits[2]
    assert k_mse_by_bits[8] < k_mse_by_bits[4] < k_mse_by_bits[2]
    assert v_mse_by_bits[8] < v_mse_by_bits[4] < v_mse_by_bits[2]


def test_kivi_flush_all_removes_residual_buffer() -> None:
    k, v = _rand_kv(50, heads=2, dim=16, seed=11)
    pol = KIVIKV(bits=4, group_size=16, residual_size=32)
    pol.update(k, v)
    assert pol.num_residual_tokens() == 34
    pol.flush(flush_all=True)
    assert pol.num_residual_tokens() == 0
    assert pol.num_quantized_tokens() == 50
    assert pol.num_tokens() == 50
