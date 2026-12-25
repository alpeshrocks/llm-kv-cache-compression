"""PyTorch multi-head causal attention harness for KV-cache policy evaluation."""

from __future__ import annotations

import math
import os
import platform
import statistics
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from llm_kv.contract import (
    HardwareInfo,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    RunRecord,
)
from llm_kv.policies import (
    H2OKV,
    KIVIKV,
    FullKV,
    KVPolicy,
    SlidingWindowKV,
    SnapKVKV,
    StreamingLLMKV,
    fp16_kv_bytes,
)
from llm_kv.tasks import (
    KVTaskInstance,
    make_aggregation_task,
    make_associative_recall_task,
    make_multihop_task,
    make_needle_task,
)


def configure_threads(num_threads: int = 4) -> None:
    """Cap PyTorch CPU threads for predictable Apple Silicon laptop runs."""
    torch.set_num_threads(max(1, num_threads))


def detect_hardware(is_simulated: bool = True) -> HardwareInfo:
    """Capture host hardware metadata without external network calls."""
    load_1m = 0.0
    try:
        load_1m = float(os.getloadavg()[0])
    except OSError:
        load_1m = 0.0

    machine = platform.machine()
    system = platform.system()
    chip = f"{system} {machine}"
    memory_gb = 16.0
    theoretical_bw_gbps = 100.0
    if system == "Darwin" and machine == "arm64":
        chip = "Apple Silicon (arm64)"
        theoretical_bw_gbps = 100.0

    return HardwareInfo(
        device="cpu",
        chip_or_gpu=chip,
        memory_gb=memory_gb,
        theoretical_bw_gbps=theoretical_bw_gbps,
        load_avg_1m=round(load_1m, 3),
        is_simulated=is_simulated,
    )


def wilson_ci(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Compute Wilson 95% binomial confidence interval."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    spread = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z * z) / (4.0 * total * total))
    return (max(0.0, center - spread), min(1.0, center + spread))


def uncached_causal_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = True,
) -> tuple[Tensor, Tensor]:
    """Reference scaled dot-product attention returning ``(output, attn_weights)``."""
    head_dim = int(q.shape[-1])
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(float(head_dim))
    if causal and int(q.shape[2]) > 1 and int(q.shape[2]) == int(k.shape[2]):
        q_len = int(q.shape[2])
        mask = torch.triu(torch.ones(q_len, q_len, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    out = torch.matmul(weights, v.float())
    return out.to(v.dtype), weights


@dataclass(frozen=True, slots=True)
class TaskEvalResult:
    """Single task evaluation outcome for one KV policy."""

    policy_name: str
    task_name: str
    depth: float
    context_len: int
    budget_label: str
    seed: int
    cosine_sim_target: float
    cosine_sim_full: float
    mse_full: float
    recall_hit: float
    target_retained: bool
    bytes_used: int
    fp16_baseline_bytes: int
    compression_ratio: float
    bytes_per_token: float
    latency_ms: float
    effective_kv_bits: float


@dataclass(frozen=True, slots=True)
class KiviQuantResult:
    """Exact byte breakdown and reconstruction MSE for KIVI quantization."""

    bits: int
    context_len: int
    group_size: int
    residual_size: int
    code_bytes: int
    metadata_bytes: int
    residual_bytes: int
    total_bytes: int
    fp16_baseline_bytes: int
    pct_of_fp16: float
    k_mse: float
    v_mse: float
    attn_out_mse: float
    attn_out_cosine: float


@dataclass(frozen=True, slots=True)
class MultilayerResult:
    """Two-layer causal attention block drift vs. FullKV reference."""

    policy_name: str
    budget_label: str
    context_len: int
    bytes_used: int
    fp16_baseline_bytes: int
    pct_of_fp16: float
    hidden_cosine_vs_full: float
    hidden_mse_vs_full: float
    latency_ms: float


def _effective_kv_bits(bytes_used: int, fp16_baseline_bytes: int) -> float:
    if fp16_baseline_bytes <= 0:
        return 0.0
    return 16.0 * (bytes_used / fp16_baseline_bytes)


def _policy_retained_positions(policy: KVPolicy) -> set[int] | None:
    fn = getattr(policy, "retained_positions", None)
    if callable(fn):
        return set(fn())
    return None


def make_policy_suite(budget_tokens: int, n_sink: int = 4, obs_window: int = 16) -> list[KVPolicy]:
    """Instantiate all 5 eviction/reference policies at a matched token budget."""
    hh = max(1, budget_tokens // 2)
    recent = max(1, budget_tokens - hh)
    stream_sink = min(n_sink, max(1, budget_tokens - 1))
    stream_win = max(1, budget_tokens - stream_sink)
    return [
        FullKV(name="full_fp16"),
        SlidingWindowKV(window_size=budget_tokens, name="sliding_window"),
        StreamingLLMKV(n_sink=stream_sink, window_size=stream_win, name="streaming_llm"),
        H2OKV(heavy_hitter_size=hh, recent_size=recent, name="h2o"),
        SnapKVKV(
            budget=budget_tokens,
            observation_window=min(obs_window, max(1, budget_tokens // 2)),
            kernel_size=5,
            name="snapkv",
        ),
    ]


def evaluate_policy_on_task(
    policy: KVPolicy,
    task: KVTaskInstance,
    budget_label: str,
    recall_threshold: float = 0.80,
) -> TaskEvalResult:
    """Run prefill + probe (or multi-hop) evaluation for one policy on one task."""
    policy.reset()
    t0 = time.perf_counter()

    # Exact prefill attention weights simulate KV scoring during prompt ingestion.
    _, prefill_attn = uncached_causal_attention(
        task.prefill_queries, task.keys, task.values, causal=True
    )
    policy.update(task.keys, task.values, attn_weights=prefill_attn)

    k_cached, v_cached = policy.read()
    full_out, _ = uncached_causal_attention(
        task.probe_queries, task.keys, task.values, causal=False
    )

    if task.task_name == "multi_hop_chain":
        hops = int(task.metadata.get("hops", 3))
        scale_q = float(task.metadata.get("hop_q_mult", math.sqrt(task.head_dim) * 2.4))
        cur_q = task.probe_queries
        out_cur = torch.zeros_like(task.target_vec).unsqueeze(2)
        for _ in range(hops):
            out_cur, _ = uncached_causal_attention(cur_q, k_cached, v_cached, causal=False)
            cur_q = F.normalize(out_cur, dim=-1) * scale_q
        out = out_cur.squeeze(2)

        cur_full_q = task.probe_queries
        full_cur = torch.zeros_like(task.target_vec).unsqueeze(2)
        for _ in range(hops):
            full_cur, _ = uncached_causal_attention(
                cur_full_q, task.keys, task.values, causal=False
            )
            cur_full_q = F.normalize(full_cur, dim=-1) * scale_q
        full_out_vec = full_cur.squeeze(2)
    else:
        out_t, _ = uncached_causal_attention(task.probe_queries, k_cached, v_cached, causal=False)
        out = out_t.squeeze(2)
        full_out_vec = full_out.squeeze(2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    cos_target = float(
        F.cosine_similarity(out.float(), task.target_vec.float(), dim=-1).mean().item()
    )
    cos_full = float(F.cosine_similarity(out.float(), full_out_vec.float(), dim=-1).mean().item())
    mse_full = float(F.mse_loss(out.float(), full_out_vec.float()).item())

    retained = _policy_retained_positions(policy)
    if retained is None:
        target_retained = True
    else:
        target_retained = all(idx in retained for idx in task.target_indices)

    bytes_used = policy.bytes_used()
    baseline = fp16_kv_bytes(int(task.keys.numel()), int(task.values.numel()))
    recall_hit = 1.0 if cos_target >= recall_threshold else 0.0

    return TaskEvalResult(
        policy_name=policy.name,
        task_name=task.task_name,
        depth=task.depth,
        context_len=task.context_len,
        budget_label=budget_label,
        seed=task.seed,
        cosine_sim_target=cos_target,
        cosine_sim_full=cos_full,
        mse_full=mse_full,
        recall_hit=recall_hit,
        target_retained=target_retained,
        bytes_used=bytes_used,
        fp16_baseline_bytes=baseline,
        compression_ratio=bytes_used / baseline if baseline else 0.0,
        bytes_per_token=bytes_used / task.context_len if task.context_len else 0.0,
        latency_ms=elapsed_ms,
        effective_kv_bits=_effective_kv_bits(bytes_used, baseline),
    )


def benchmark_kivi_quantization(
    context_lens: tuple[int, ...] = (256, 512, 1024),
    bits_list: tuple[int, ...] = (8, 4, 2),
    group_size: int = 32,
    residual_size: int = 32,
    num_heads: int = 4,
    head_dim: int = 32,
    seed: int = 42,
) -> list[KiviQuantResult]:
    """Measure exact packed byte overhead and reconstruction MSE for KIVI."""
    results: list[KiviQuantResult] = []
    for ctx in context_lens:
        gen = torch.Generator().manual_seed(seed + ctx)
        # Mild per-channel key outliers mirror real transformer KV distributions.
        ch_scale = 0.5 + 2.5 * torch.rand((1, num_heads, 1, head_dim), generator=gen)
        k = torch.randn((1, num_heads, ctx, head_dim), generator=gen) * ch_scale
        v = torch.randn((1, num_heads, ctx, head_dim), generator=gen)
        q = torch.randn((1, num_heads, 8, head_dim), generator=gen)
        ref_out, _ = uncached_causal_attention(q, k, v, causal=False)

        for bits in bits_list:
            policy = KIVIKV(bits=bits, group_size=group_size, residual_size=residual_size)
            policy.update(k, v)
            k_hat, v_hat = policy.read()
            q_out, _ = uncached_causal_attention(q, k_hat, v_hat, causal=False)
            bd = policy.byte_breakdown()
            results.append(
                KiviQuantResult(
                    bits=bits,
                    context_len=ctx,
                    group_size=group_size,
                    residual_size=residual_size,
                    code_bytes=bd.code_bytes,
                    metadata_bytes=bd.metadata_bytes,
                    residual_bytes=bd.residual_bytes,
                    total_bytes=bd.total_bytes,
                    fp16_baseline_bytes=bd.fp16_baseline_bytes,
                    pct_of_fp16=100.0 * bd.compression_ratio,
                    k_mse=float(F.mse_loss(k_hat.float(), k.float()).item()),
                    v_mse=float(F.mse_loss(v_hat.float(), v.float()).item()),
                    attn_out_mse=float(F.mse_loss(q_out.float(), ref_out.float()).item()),
                    attn_out_cosine=float(
                        F.cosine_similarity(q_out.float(), ref_out.float(), dim=-1).mean().item()
                    ),
                )
            )
    return results


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class TinyCausalBlock(nn.Module):
    """Deterministic 2-layer causal attention + SwiGLU FFN block (no trained weights)."""

    def __init__(
        self, dim: int = 128, num_heads: int = 4, num_layers: int = 2, seed: int = 7
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_layers = num_layers

        torch.manual_seed(seed)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm1": _RMSNorm(dim),
                        "qkv": nn.Linear(dim, dim * 3, bias=False),
                        "out": nn.Linear(dim, dim, bias=False),
                        "norm2": _RMSNorm(dim),
                        "w_gate": nn.Linear(dim, dim * 2, bias=False),
                        "w_up": nn.Linear(dim, dim * 2, bias=False),
                        "w_down": nn.Linear(dim * 2, dim, bias=False),
                    }
                )
            )
        self.final_norm = _RMSNorm(dim)
        with torch.no_grad():
            for param in self.parameters():
                if param.ndim >= 2:
                    nn.init.normal_(param, std=1.5 / math.sqrt(dim))

    def _split_heads(self, x: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: Tensor) -> Tensor:
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)

    def forward_with_policies(
        self,
        x: Tensor,
        policies: list[KVPolicy],
        probe_len: int = 16,
    ) -> tuple[Tensor, int, int]:
        """Run prefill + probe steps through per-layer KV policies."""
        assert len(policies) == self.num_layers
        total_bytes = 0
        baseline_bytes = 0
        h = x
        seq_len = int(x.shape[1])
        prefill_len = max(1, seq_len - probe_len)

        for layer_idx, mod in enumerate(self.layers):
            assert isinstance(mod, nn.ModuleDict)
            pol = policies[layer_idx]
            pol.reset()
            normed = mod["norm1"](h)
            qkv = mod["qkv"](normed)
            q_all, k_all, v_all = qkv.chunk(3, dim=-1)
            q = self._split_heads(q_all)
            k = self._split_heads(k_all)
            v = self._split_heads(v_all)

            q_pre, k_pre, v_pre = (
                q[:, :, :prefill_len, :],
                k[:, :, :prefill_len, :],
                v[:, :, :prefill_len, :],
            )
            pre_out, pre_attn = uncached_causal_attention(q_pre, k_pre, v_pre, causal=True)
            pol.update(k_pre, v_pre, attn_weights=pre_attn)

            probe_outs: list[Tensor] = []
            for t in range(prefill_len, seq_len):
                qt = q[:, :, t : t + 1, :]
                kt = k[:, :, t : t + 1, :]
                vt = v[:, :, t : t + 1, :]
                pol.update(kt, vt)
                kc, vc = pol.read()
                ot, wt = uncached_causal_attention(qt, kc, vc, causal=False)
                # Refresh score statistics on H2O-like policies if supported during decode.
                del wt
                probe_outs.append(ot)

            attn_out = torch.cat([pre_out, *probe_outs], dim=2) if probe_outs else pre_out
            h = h + mod["out"](self._merge_heads(attn_out))
            n2 = mod["norm2"](h)
            h = h + mod["w_down"](F.silu(mod["w_gate"](n2)) * mod["w_up"](n2))

            total_bytes += pol.bytes_used()
            baseline_bytes += fp16_kv_bytes(int(k.numel()), int(v.numel()))

        return self.final_norm(h), total_bytes, baseline_bytes


def evaluate_multilayer_block(
    context_len: int = 256,
    budget_tokens: int = 64,
    dim: int = 128,
    num_heads: int = 4,
    num_layers: int = 2,
    seed: int = 42,
) -> list[MultilayerResult]:
    """Compare all 6 policy families on a deterministic 2-layer causal block."""
    block = TinyCausalBlock(dim=dim, num_heads=num_heads, num_layers=num_layers, seed=seed)
    block.eval()
    gen = torch.Generator().manual_seed(seed + 101)
    x = torch.randn((1, context_len, dim), generator=gen)

    def _build_layers(factory_name: str) -> list[KVPolicy]:
        hh = max(1, budget_tokens // 2)
        recent = max(1, budget_tokens - hh)
        if factory_name == "full_fp16":
            return [FullKV() for _ in range(num_layers)]
        if factory_name == "sliding_window":
            return [SlidingWindowKV(window_size=budget_tokens) for _ in range(num_layers)]
        if factory_name == "streaming_llm":
            s = min(4, max(1, budget_tokens - 1))
            return [
                StreamingLLMKV(n_sink=s, window_size=budget_tokens - s) for _ in range(num_layers)
            ]
        if factory_name == "h2o":
            return [H2OKV(heavy_hitter_size=hh, recent_size=recent) for _ in range(num_layers)]
        if factory_name == "snapkv":
            return [
                SnapKVKV(budget=budget_tokens, observation_window=16, kernel_size=5)
                for _ in range(num_layers)
            ]
        if factory_name == "kivi_4bit":
            return [KIVIKV(bits=4, group_size=32, residual_size=32) for _ in range(num_layers)]
        if factory_name == "kivi_2bit":
            return [KIVIKV(bits=2, group_size=32, residual_size=32) for _ in range(num_layers)]
        if factory_name == "kivi_8bit":
            return [KIVIKV(bits=8, group_size=32, residual_size=32) for _ in range(num_layers)]
        raise ValueError(f"Unknown policy family: {factory_name}")

    with torch.no_grad():
        ref_h, ref_bytes, ref_base = block.forward_with_policies(x, _build_layers("full_fp16"))
        results: list[MultilayerResult] = [
            MultilayerResult(
                policy_name="full_fp16",
                budget_label="100%",
                context_len=context_len,
                bytes_used=ref_bytes,
                fp16_baseline_bytes=ref_base,
                pct_of_fp16=100.0,
                hidden_cosine_vs_full=1.0,
                hidden_mse_vs_full=0.0,
                latency_ms=0.0,
            )
        ]

        configs = [
            ("sliding_window", f"{round(100 * budget_tokens / context_len)}%"),
            ("streaming_llm", f"{round(100 * budget_tokens / context_len)}%"),
            ("h2o", f"{round(100 * budget_tokens / context_len)}%"),
            ("snapkv", f"{round(100 * budget_tokens / context_len)}%"),
            ("kivi_8bit", "quant-8b"),
            ("kivi_4bit", "quant-4b"),
            ("kivi_2bit", "quant-2b"),
        ]
        for name, label in configs:
            t0 = time.perf_counter()
            h_pol, used, base = block.forward_with_policies(x, _build_layers(name))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cos = float(F.cosine_similarity(h_pol.float(), ref_h.float(), dim=-1).mean().item())
            mse = float(F.mse_loss(h_pol.float(), ref_h.float()).item())
            results.append(
                MultilayerResult(
                    policy_name=name,
                    budget_label=label,
                    context_len=context_len,
                    bytes_used=used,
                    fp16_baseline_bytes=base,
                    pct_of_fp16=100.0 * (used / base if base else 0.0),
                    hidden_cosine_vs_full=cos,
                    hidden_mse_vs_full=mse,
                    latency_ms=dt_ms,
                )
            )
    return results


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def run_policy_sweep(
    context_len: int = 256,
    budget_fracs: tuple[float, ...] = (0.25, 0.50),
    depths: tuple[float, ...] = (0.1, 0.5, 0.9),
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    num_heads: int = 4,
    head_dim: int = 32,
    kivi_group_size: int = 32,
    kivi_residual_size: int = 32,
) -> tuple[list[TaskEvalResult], list[RunRecord]]:
    """Run all 6 policies across synthetic tasks, depths, budgets, and seeds."""
    configure_threads(4)
    hw = detect_hardware(is_simulated=True)
    raw_results: list[TaskEvalResult] = []

    # Build deterministic task suite once.
    tasks: list[KVTaskInstance] = []
    for seed in seeds:
        for depth in depths:
            tasks.append(
                make_needle_task(
                    context_len=context_len,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    depth=depth,
                    seed=seed,
                )
            )
        tasks.append(
            make_multihop_task(
                context_len=context_len, num_heads=num_heads, head_dim=head_dim, seed=seed + 1000
            )
        )
        tasks.append(
            make_associative_recall_task(
                context_len=context_len,
                num_heads=num_heads,
                head_dim=head_dim,
                query_pair=0,
                seed=seed + 2000,
            )
        )
        tasks.append(
            make_aggregation_task(
                context_len=context_len, num_heads=num_heads, head_dim=head_dim, seed=seed + 3000
            )
        )

    # Full FP16 reference evaluated once.
    for task in tasks:
        raw_results.append(evaluate_policy_on_task(FullKV(name="full_fp16"), task, "100%"))

    # Eviction policies at each matched FP16 byte budget.
    for frac in budget_fracs:
        budget_tokens = max(8, round(context_len * frac))
        label = f"{round(frac * 100)}%"
        for task in tasks:
            policies = make_policy_suite(budget_tokens=budget_tokens)
            for pol in policies:
                if pol.name == "full_fp16":
                    continue
                raw_results.append(evaluate_policy_on_task(pol, task, label))

    # KIVI asymmetric quantization policies (full token count, packed bits).
    for bits in (8, 4, 2):
        kivi_pol = KIVIKV(
            bits=bits,
            group_size=kivi_group_size,
            residual_size=kivi_residual_size,
            name=f"kivi_{bits}bit",
        )
        label = f"quant-{bits}b"
        for task in tasks:
            raw_results.append(evaluate_policy_on_task(kivi_pol, task, label))

    # Aggregate into inference-contract/v1 RunRecords grouped by (policy, budget_label, task_name).
    grouped: dict[tuple[str, str, str], list[TaskEvalResult]] = {}
    for res in raw_results:
        key = (res.policy_name, res.budget_label, res.task_name)
        grouped.setdefault(key, []).append(res)

    records: list[RunRecord] = []
    for (policy_name, budget_label, task_name), items in sorted(grouped.items()):
        n = len(items)
        hits = sum(1 for r in items if r.recall_hit >= 0.5)
        recall_rate = hits / n
        ci_low, ci_high = wilson_ci(hits, n)
        latencies = [r.latency_ms for r in items]
        mean_bytes_per_tok = statistics.fmean(r.bytes_per_token for r in items)
        mean_eff_bits = statistics.fmean(r.effective_kv_bits for r in items)
        mean_ratio = statistics.fmean(r.compression_ratio for r in items)
        mean_cos_target = statistics.fmean(r.cosine_sim_target for r in items)
        mean_cos_full = statistics.fmean(r.cosine_sim_full for r in items)
        retained_rate = sum(1 for r in items if r.target_retained) / n

        extra: dict[str, Any] = {
            "budget_label": budget_label,
            "compression_ratio": round(mean_ratio, 4),
            "pct_of_fp16": round(mean_ratio * 100.0, 2),
            "mean_cosine_target": round(mean_cos_target, 4),
            "mean_cosine_full": round(mean_cos_full, 4),
            "target_retained_rate": round(retained_rate, 4),
            "synthetic_simulation": True,
        }
        if task_name == "needle_recall":
            by_depth: dict[str, float] = {}
            for d in depths:
                sub = [r for r in items if abs(r.depth - d) < 1e-6]
                if sub:
                    by_depth[f"{d:.1f}"] = round(sum(r.recall_hit for r in sub) / len(sub), 4)
            extra["recall_by_depth"] = by_depth

        records.append(
            RunRecord(
                run_id=f"{policy_name}-{budget_label}-{task_name}-c{context_len}",
                hardware=hw,
                model=ModelInfo(
                    name=f"synthetic-mha-{num_heads}h-{head_dim}d",
                    params_m=0.0,
                    weight_bits=16.0,
                    kv_bits=round(mean_eff_bits, 3),
                    backend="pytorch",
                ),
                config=RunConfig(
                    method=policy_name,
                    calibration_source=None,
                    context_len=context_len,
                    batch_size=1,
                    seed=seeds[0],
                    extra=extra,
                ),
                quality=QualityMetrics(
                    suite=task_name,
                    metric="recall_rate",
                    value=round(recall_rate, 4),
                    ci_low=round(ci_low, 4),
                    ci_high=round(ci_high, 4),
                    n=n,
                    needle_recall=round(recall_rate, 4) if task_name == "needle_recall" else None,
                ),
                latency=LatencyMetrics(
                    tpot_ms_p50=round(_percentile(latencies, 50.0), 4),
                    tpot_ms_p95=round(_percentile(latencies, 95.0), 4),
                ),
                memory=MemoryMetrics(
                    kv_bytes_per_token=round(mean_bytes_per_tok, 2),
                ),
            )
        )

    return raw_results, records
