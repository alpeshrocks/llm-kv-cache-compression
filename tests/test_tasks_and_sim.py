"""Tests for synthetic tasks, policy separation, and multi-layer block harness."""

from __future__ import annotations

import torch

from llm_kv.attention_sim import evaluate_multilayer_block, evaluate_policy_on_task
from llm_kv.policies import H2OKV, SlidingWindowKV, SnapKVKV
from llm_kv.tasks import (
    build_multihop_prompt,
    build_needle_prompt,
    make_aggregation_task,
    make_associative_recall_task,
    make_multihop_task,
    make_needle_task,
)


def test_task_generators_are_deterministic() -> None:
    t1 = make_needle_task(context_len=128, depth=0.1, seed=42)
    t2 = make_needle_task(context_len=128, depth=0.1, seed=42)
    t3 = make_needle_task(context_len=128, depth=0.1, seed=99)

    assert torch.equal(t1.keys, t2.keys)
    assert torch.equal(t1.values, t2.values)
    assert t1.target_indices == t2.target_indices
    assert not torch.equal(t1.keys, t3.keys)

    m1 = make_multihop_task(context_len=128, seed=7)
    m2 = make_multihop_task(context_len=128, seed=7)
    assert torch.equal(m1.keys, m2.keys)

    a1 = make_associative_recall_task(context_len=128, seed=8)
    a2 = make_associative_recall_task(context_len=128, seed=8)
    assert torch.equal(a1.keys, a2.keys)

    g1 = make_aggregation_task(context_len=128, seed=9)
    g2 = make_aggregation_task(context_len=128, seed=9)
    assert torch.equal(g1.values, g2.values)


def test_h2o_and_snapkv_beat_sliding_window_on_early_needle() -> None:
    budget = 64  # 25% of 256
    sliding_hits = 0
    h2o_hits = 0
    snapkv_hits = 0
    seeds = (42, 43, 44, 45, 46)

    for seed in seeds:
        task = make_needle_task(context_len=256, depth=0.1, seed=seed)
        r_slide = evaluate_policy_on_task(SlidingWindowKV(window_size=budget), task, "25%")
        r_h2o = evaluate_policy_on_task(H2OKV(heavy_hitter_size=32, recent_size=32), task, "25%")
        r_snap = evaluate_policy_on_task(
            SnapKVKV(budget=budget, observation_window=16, kernel_size=5), task, "25%"
        )
        sliding_hits += int(r_slide.recall_hit)
        h2o_hits += int(r_h2o.recall_hit)
        snapkv_hits += int(r_snap.recall_hit)

    assert sliding_hits == 0
    assert h2o_hits > sliding_hits
    assert snapkv_hits > sliding_hits


def test_multilayer_block_runs_all_policies() -> None:
    rows = evaluate_multilayer_block(context_len=128, budget_tokens=32, dim=64, num_heads=2)
    by_name = {r.policy_name: r for r in rows}
    assert "full_fp16" in by_name
    assert by_name["full_fp16"].hidden_cosine_vs_full == 1.0
    assert by_name["full_fp16"].hidden_mse_vs_full == 0.0
    for name in (
        "sliding_window",
        "streaming_llm",
        "h2o",
        "snapkv",
        "kivi_8bit",
        "kivi_4bit",
        "kivi_2bit",
    ):
        assert name in by_name


def test_prompt_builders_contain_expected_answers() -> None:
    prompt1, code1 = build_needle_prompt(approx_tokens=200, depth=0.3, code="COBALT-77", seed=1)
    prompt2, code2 = build_needle_prompt(approx_tokens=200, depth=0.3, code="COBALT-77", seed=1)
    assert prompt1 == prompt2
    assert code1 == code2 == "COBALT-77"
    assert code1 in prompt1

    mp, ans = build_multihop_prompt(approx_tokens=200, hops=3, seed=5)
    assert ans in mp
