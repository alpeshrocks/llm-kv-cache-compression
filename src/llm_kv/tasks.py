"""Deterministic synthetic long-context KV-cache tasks and prompt builders."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True, slots=True)
class KVTaskInstance:
    """Structured synthetic attention task for evaluating KV-cache policies."""

    task_name: str
    depth: float
    keys: Tensor  # (1, H, T, D)
    values: Tensor  # (1, H, T, D)
    prefill_queries: Tensor  # (1, H, T, D) causal prompt queries
    probe_queries: Tensor  # (1, H, M, D) final retrieval / hop queries
    target_vec: Tensor  # (1, H, D) expected attention output
    target_indices: tuple[int, ...]
    n_sink: int = 4
    seed: int = 42
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def context_len(self) -> int:
        return int(self.keys.shape[2])

    @property
    def num_heads(self) -> int:
        return int(self.keys.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.keys.shape[3])


def _unit_randn(shape: tuple[int, ...], gen: torch.Generator) -> Tensor:
    x = torch.randn(shape, generator=gen, dtype=torch.float32)
    return F.normalize(x, dim=-1)


def _orthogonal_like_bank(
    num_heads: int, head_dim: int, count: int, gen: torch.Generator
) -> Tensor:
    """Generate ``count`` well-separated unit vectors per head."""
    # Random vectors with slight repulsion via Gram-Schmidt on small subsets.
    vecs: list[Tensor] = []
    raw = _unit_randn((1, num_heads, count, head_dim), gen)
    for i in range(count):
        v = raw[:, :, i, :].clone()
        for prev in vecs[-min(len(vecs), max(1, head_dim - 1)) :]:
            proj = (v * prev).sum(dim=-1, keepdim=True)
            v = v - 0.85 * proj * prev
        vecs.append(F.normalize(v, dim=-1))
    return torch.stack(vecs, dim=2)


def make_needle_task(
    context_len: int = 256,
    num_heads: int = 4,
    head_dim: int = 32,
    depth: float = 0.1,
    n_sink: int = 4,
    obs_window: int = 16,
    seed: int = 42,
    signal_scale: float = 4.5,
) -> KVTaskInstance:
    """Single needle-in-a-haystack task at a controlled relative depth.

    During the trailing observation window of the prefill prompt, queries
    weakly reference the needle key direction so attention-aware eviction
    policies (H2O, SnapKV) can identify and retain it even at early depths.
    """
    if context_len < 32:
        raise ValueError("context_len must be >= 32.")
    if not (0.0 < depth < 1.0):
        raise ValueError("depth must be strictly between 0 and 1.")

    gen = torch.Generator().manual_seed(seed)
    keys = _unit_randn((1, num_heads, context_len, head_dim), gen)
    values = _unit_randn((1, num_heads, context_len, head_dim), gen)
    prefill_queries = _unit_randn((1, num_heads, context_len, head_dim), gen)

    # Reserve early sink positions and trailing observation window.
    min_pos = min(n_sink, context_len - obs_window - 2)
    max_pos = max(min_pos, context_len - obs_window - 2)
    needle_idx = max(min_pos, min(max_pos, round(depth * (context_len - 1))))

    # Strong distinct sink and needle directions.
    special = _orthogonal_like_bank(num_heads, head_dim, 3, gen)
    sink_dir = special[:, :, 0, :]
    needle_k = special[:, :, 1, :]
    needle_v = special[:, :, 2, :]

    for s in range(min(n_sink, needle_idx)):
        keys[:, :, s, :] = sink_dir
        # Moderate sink attention bias across prompt queries.
        prefill_queries[:, :, :, :] = F.normalize(
            prefill_queries + 0.12 * sink_dir.unsqueeze(2), dim=-1
        )

    # Scale keys so dot-product sharpness behaves like trained QK projections.
    keys = keys * 0.45
    keys[:, :, needle_idx, :] = needle_k * signal_scale
    values[:, :, needle_idx, :] = needle_v

    # Observation-window queries (plus sparse intermediate probes) attend toward the needle.
    obs_start = max(needle_idx + 1, context_len - obs_window)
    for t in range(obs_start, context_len):
        prefill_queries[:, :, t, :] = F.normalize(
            0.20 * prefill_queries[:, :, t, :] + 0.98 * needle_k, dim=-1
        )

    # Also place a small number of earlier reminder queries after the needle for H2O.
    span = max(1, obs_start - needle_idx - 1)
    for frac in (0.25, 0.5, 0.75):
        pos = needle_idx + max(1, int(frac * span))
        if pos < obs_start:
            prefill_queries[:, :, pos, :] = F.normalize(
                0.20 * prefill_queries[:, :, pos, :] + 0.98 * needle_k, dim=-1
            )

    q_scale = math.sqrt(head_dim)
    probe_q = (needle_k * 2.2 * q_scale).unsqueeze(2)
    return KVTaskInstance(
        task_name="needle_recall",
        depth=depth,
        keys=keys,
        values=values,
        prefill_queries=prefill_queries * 1.9 * q_scale,
        probe_queries=probe_q,
        target_vec=needle_v,
        target_indices=(needle_idx,),
        n_sink=n_sink,
        seed=seed,
        metadata={"needle_idx": needle_idx, "obs_window": obs_window},
    )


def make_multihop_task(
    context_len: int = 256,
    num_heads: int = 4,
    head_dim: int = 32,
    hops: int = 3,
    n_sink: int = 4,
    obs_window: int = 16,
    seed: int = 42,
) -> KVTaskInstance:
    """Multi-hop key-value pointer chain placed across early, mid, and late context."""
    if context_len < 64:
        raise ValueError("context_len must be >= 64.")
    if hops < 2:
        raise ValueError("hops must be >= 2.")

    gen = torch.Generator().manual_seed(seed)
    keys = _unit_randn((1, num_heads, context_len, head_dim), gen) * 0.45
    values = _unit_randn((1, num_heads, context_len, head_dim), gen)
    prefill_queries = _unit_randn((1, num_heads, context_len, head_dim), gen)

    # Spread hop positions across [0.15, 0.45, 0.75] of the prefix before obs_window.
    usable_end = max(n_sink + hops + 2, context_len - obs_window - 2)
    positions: list[int] = []
    for h in range(hops):
        frac = 0.15 + 0.60 * (h / max(1, hops - 1))
        pos = max(n_sink, min(usable_end - 1, round(frac * usable_end)))
        while pos in positions and pos < usable_end - 1:
            pos += 1
        positions.append(pos)

    bank = _orthogonal_like_bank(num_heads, head_dim, hops + 1, gen)
    signal_scale = 4.2
    for h, pos in enumerate(positions):
        keys[:, :, pos, :] = bank[:, :, h, :] * signal_scale
        values[:, :, pos, :] = bank[:, :, h + 1, :]

    # Observation window queries attend to all hops in the chain.
    obs_start = max(max(positions) + 1, context_len - obs_window)
    for idx, t in enumerate(range(obs_start, context_len)):
        hop_k = bank[:, :, idx % hops, :]
        prefill_queries[:, :, t, :] = F.normalize(
            0.2 * prefill_queries[:, :, t, :] + 0.98 * hop_k, dim=-1
        )

    q_scale = math.sqrt(head_dim)
    hop_q_mult = 2.4 * q_scale
    probe_q = (bank[:, :, 0, :] * hop_q_mult).unsqueeze(2)
    target_v = bank[:, :, hops, :]
    return KVTaskInstance(
        task_name="multi_hop_chain",
        depth=positions[0] / max(1, context_len - 1),
        keys=keys,
        values=values,
        prefill_queries=prefill_queries * 1.9 * q_scale,
        probe_queries=probe_q,
        target_vec=target_v,
        target_indices=tuple(positions),
        n_sink=n_sink,
        seed=seed,
        metadata={
            "hop_positions": positions,
            "hops": hops,
            "obs_window": obs_window,
            "hop_q_mult": hop_q_mult,
        },
    )


def make_associative_recall_task(
    context_len: int = 256,
    num_heads: int = 4,
    head_dim: int = 32,
    num_pairs: int = 4,
    query_pair: int = 0,
    n_sink: int = 4,
    obs_window: int = 16,
    seed: int = 42,
) -> KVTaskInstance:
    """Associative recall over ``num_pairs`` key-value pairs spread across context."""
    gen = torch.Generator().manual_seed(seed)
    keys = _unit_randn((1, num_heads, context_len, head_dim), gen) * 0.45
    values = _unit_randn((1, num_heads, context_len, head_dim), gen)
    prefill_queries = _unit_randn((1, num_heads, context_len, head_dim), gen)

    usable_end = max(n_sink + num_pairs + 2, context_len - obs_window - 2)
    positions = [
        max(
            n_sink,
            min(usable_end - 1, round((0.1 + 0.75 * i / max(1, num_pairs - 1)) * usable_end)),
        )
        for i in range(num_pairs)
    ]
    pair_vecs = _orthogonal_like_bank(num_heads, head_dim, num_pairs * 2, gen)
    signal_scale = 4.2
    for i, pos in enumerate(positions):
        keys[:, :, pos, :] = pair_vecs[:, :, 2 * i, :] * signal_scale
        values[:, :, pos, :] = pair_vecs[:, :, 2 * i + 1, :]

    chosen = query_pair % num_pairs
    chosen_k = pair_vecs[:, :, 2 * chosen, :]
    chosen_v = pair_vecs[:, :, 2 * chosen + 1, :]
    obs_start = max(max(positions) + 1, context_len - obs_window)
    for t in range(obs_start, context_len):
        prefill_queries[:, :, t, :] = F.normalize(
            0.20 * prefill_queries[:, :, t, :] + 0.98 * chosen_k, dim=-1
        )

    q_scale = math.sqrt(head_dim)
    probe_q = (chosen_k * 2.2 * q_scale).unsqueeze(2)
    return KVTaskInstance(
        task_name="associative_recall",
        depth=positions[chosen] / max(1, context_len - 1),
        keys=keys,
        values=values,
        prefill_queries=prefill_queries * 1.9 * q_scale,
        probe_queries=probe_q,
        target_vec=chosen_v,
        target_indices=(positions[chosen],),
        n_sink=n_sink,
        seed=seed,
        metadata={"positions": positions, "query_pair": chosen, "obs_window": obs_window},
    )


def make_aggregation_task(
    context_len: int = 256,
    num_heads: int = 4,
    head_dim: int = 32,
    num_marked: int = 4,
    n_sink: int = 4,
    obs_window: int = 16,
    seed: int = 42,
) -> KVTaskInstance:
    """Aggregate (mean) values over ``num_marked`` keys sharing a category direction."""
    gen = torch.Generator().manual_seed(seed)
    keys = _unit_randn((1, num_heads, context_len, head_dim), gen) * 0.45
    values = _unit_randn((1, num_heads, context_len, head_dim), gen)
    prefill_queries = _unit_randn((1, num_heads, context_len, head_dim), gen)

    usable_end = max(n_sink + num_marked + 2, context_len - obs_window - 2)
    positions = [
        max(
            n_sink,
            min(usable_end - 1, round((0.12 + 0.72 * i / max(1, num_marked - 1)) * usable_end)),
        )
        for i in range(num_marked)
    ]
    bank = _orthogonal_like_bank(num_heads, head_dim, num_marked + 1, gen)
    cat_key = bank[:, :, 0, :]
    signal_scale = 3.8
    marked_vals: list[Tensor] = []
    for i, pos in enumerate(positions):
        keys[:, :, pos, :] = cat_key * signal_scale
        values[:, :, pos, :] = bank[:, :, i + 1, :]
        marked_vals.append(bank[:, :, i + 1, :])

    target_v = F.normalize(torch.stack(marked_vals, dim=0).mean(dim=0), dim=-1)

    obs_start = max(max(positions) + 1, context_len - obs_window)
    for t in range(obs_start, context_len):
        prefill_queries[:, :, t, :] = F.normalize(
            0.20 * prefill_queries[:, :, t, :] + 0.98 * cat_key, dim=-1
        )

    q_scale = math.sqrt(head_dim)
    probe_q = (cat_key * 2.2 * q_scale).unsqueeze(2)
    return KVTaskInstance(
        task_name="key_value_aggregation",
        depth=positions[0] / max(1, context_len - 1),
        keys=keys,
        values=values,
        prefill_queries=prefill_queries * 1.9 * q_scale,
        probe_queries=probe_q,
        target_vec=target_v,
        target_indices=tuple(positions),
        n_sink=n_sink,
        seed=seed,
        metadata={"positions": positions, "num_marked": num_marked, "obs_window": obs_window},
    )


def build_needle_prompt(
    approx_tokens: int = 2048,
    depth: float = 0.5,
    code: str = "VERMILION-4821",
    seed: int = 42,
) -> tuple[str, str]:
    """Build a deterministic text needle-in-a-haystack prompt for real-engine audits."""
    rng = random.Random(seed)
    fillers = [
        "Regional telemetry reports steady throughput across the morning batch window.",
        "Archive indexing completed without schema mismatches on the secondary node.",
        "Periodic thermal logs remained within nominal operating thresholds.",
        "Scheduled compaction released unreferenced segment buffers during idle intervals.",
        "Audit checkpoints verified checksum parity across replicated storage shards.",
    ]
    needle = f"RECORD: The vault verification passphrase is {code}."
    approx_chars = max(200, approx_tokens * 4)
    lines: list[str] = []
    char_count = 0
    while char_count < approx_chars:
        line = rng.choice(fillers)
        lines.append(line)
        char_count += len(line) + 1
    insert_at = max(0, min(len(lines), round(depth * len(lines))))
    lines.insert(insert_at, needle)
    prompt = (
        "Read the following operational log carefully.\n\n"
        + "\n".join(lines)
        + "\n\nQuestion: What is the vault verification passphrase recorded above? "
        "Reply with the passphrase only."
    )
    return prompt, code


def build_multihop_prompt(
    approx_tokens: int = 2048,
    hops: int = 3,
    seed: int = 42,
) -> tuple[str, str]:
    """Build a deterministic multi-hop text prompt for real-engine audits."""
    rng = random.Random(seed)
    tokens = [f"NODE-{rng.randint(100, 999)}-{i}" for i in range(hops + 1)]
    facts = [f"LINK: {tokens[i]} forwards directly to {tokens[i + 1]}." for i in range(hops)]
    filler = "Routine heartbeat confirmed adjacent routing table consistency."
    num_fillers = max(10, approx_tokens // 12)
    lines = [filler for _ in range(num_fillers)]
    for i, fact in enumerate(facts):
        pos = max(0, min(len(lines), round((i + 1) / (hops + 1) * len(lines))))
        lines.insert(pos, fact)
    prompt = (
        "Read the routing log below and follow the forwarding chain.\n\n"
        + "\n".join(lines)
        + f"\n\nQuestion: Starting from {tokens[0]}, what is the final destination node "
        "at the end of the chain? Reply with the node identifier only."
    )
    return prompt, tokens[-1]
