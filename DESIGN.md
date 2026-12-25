# Design

## Scope

`llm-kv-cache-compression` compares KV-cache eviction policies and asymmetric bit-packed quantization under one `KVPolicy` protocol and one measurement schema (`inference-contract/v1`). Local runs use deterministic synthetic PyTorch multi-head causal attention tasks (4-thread CPU cap) without downloading model weights or datasets. Real-model long-context runs (4k to 32k tokens) live in `scripts/run_colab.py` and `notebooks/colab_kv_cache_compression.ipynb`.

## Unified Interface

All policies live in `src/llm_kv/policies/` and implement `KVPolicy`:

- `name: str`
- `update(k: Tensor, v: Tensor, attn_weights: Tensor | None = None) -> None`
- `read() -> tuple[Tensor, Tensor]`
- `bytes_used() -> int`
- `num_tokens() -> int`
- `reset() -> None`

Canonical tensor layout is 4D `(batch, num_heads, seq_len, head_dim)`. Optional `attn_weights` has shape `(batch, num_heads, q_len, kv_len)`.

Eviction policies (`SlidingWindowKV`, `StreamingLLMKV`, `H2OKV`, `SnapKVKV`) reduce attention mass across `(batch, head)` so every head retains the same token positions and `read()` always returns a rectangular tensor. Real serving engines that evict per head require ragged masks or paged block tables; that tradeoff is kept explicit here.

## Policy Mechanics

| Policy | Rule | Token budget | Extra state |
| --- | --- | --- | --- |
| `FullKV` | Retain every token | `T` (unbounded) | None |
| `SlidingWindowKV` | Keep most recent `W` tokens | `W` | None |
| `StreamingLLMKV` | Keep first `n_sink` positions plus recent `W` tokens | `n_sink + W` | Original indices |
| `H2OKV` | Keep top `H` cumulative-attention tokens plus recent `R` tokens (optional decay) | `H + R` | 1D cumulative score vector |
| `SnapKVKV` | Pool attention from last `observation_window` queries via 1D avg-pool (`kernel_size`) and keep top prefix tokens plus observation window | `B` | 1D pooled score vector |
| `KIVIKV` | Keep all `T` tokens; quantize Keys per-channel (grouped over time) and Values per-token (grouped over channels) at 2, 4, or 8 bits with FP16 residual queue | `T` | Bit-packed codes, FP16 scale & zero-point, FP16 residual buffer |

## Exact Byte Accounting

### Eviction policies and reference (`FullKV`)

Every retained element in `K` and `V` is accounted at FP16 precision (2 bytes/element):

```
fp16_kv_bytes = 2 * (k.numel() + v.numel())
```

Internal CPU computation stays in float32 to avoid host FP16 numerical drift, while `bytes_used()` reports the FP16 cache footprint.

### KIVI asymmetric quantization

KIVI splits storage into three components summed by `ByteBreakdown`:

1. `code_bytes`: actual bit-packed `uint8` buffer sizes using `pack_uint_bits`:
   ```
   packed_code_bytes(numel, bits) = ceil(numel * bits / 8)
   ```
2. `metadata_bytes`: FP16 `scale` (2 bytes) and FP16 `zero_point` (2 bytes) per quantization group:
   ```
   metadata_bytes = 4 * (num_groups_k + num_groups_v)
   ```
   With `group_size = 32` and `head_dim = 32`:
   - Keys have 1 `(scale, zp)` pair per `(batch, head, channel)` per 32-token group -> `4 / 32 = 0.125` B/element.
   - Values have 1 `(scale, zp)` pair per `(batch, head, token)` per 32-channel group -> `4 / 32 = 0.125` B/element.
3. `residual_bytes`: unquantized FP16 buffer for recent tokens:
   ```
   residual_bytes = 2 * (res_k.numel() + res_v.numel())
   ```

Flushing follows the KIVI buffering rule: incoming tokens accumulate in FP16 until `pending >= residual_size + group_size`, at which point a full block of `group_size` tokens is quantized and appended to packed storage. This prevents `group_size = 1` metadata blowups during token-by-token decoding.

As a consequence, at short context lengths (for example `T = 256` with `residual_size = 32`), the fixed FP16 residual dominates effective KV size:

- INT8: `224 * 1.125 + 32 * 2 = 316` B/elem vs `512` B/elem FP16 (`61.7%` at `T=256`, vs `56.25%` asymptotically)
- INT4: `224 * 0.625 + 32 * 2 = 204` B/elem vs `512` B/elem FP16 (`39.8%` at `T=256`, vs `31.25%` asymptotically)
- INT2: `224 * 0.375 + 32 * 2 = 148` B/elem vs `512` B/elem FP16 (`28.9%` at `T=256`, vs `18.75%` asymptotically)

Exact values for `context_len = 256, 512, 1024` are measured and saved in `results/kivi_quant.jsonl`.

## Trade-offs

- **Eviction vs. quantization**: Eviction cuts bytes linearly by dropping tokens, which fails irreversibly when a future query asks for an evicted fact. Quantization retains all tokens and degrades smoothly, but incurs scale/zero-point metadata and a fixed FP16 residual buffer that shrinks as context grows.
- **H2O vs. SnapKV**: H2O tracks cumulative attention across the entire history (useful when reminders occur intermittently before the end of the prompt). SnapKV only inspects the trailing observation window (lower runtime state and closer to FlashAttention-compatible prompt compression), so it relies on recent queries surfacing relevant prefix keys.
- **Synthetic vs. real transformers**: Synthetic attention tasks isolate causal mechanisms (early-depth eviction, multi-hop chaining, per-channel key outliers) without weight downloads. They do not capture RoPE phase sensitivity, learned Q/K/V correlations, or GQA head sharing.

## Colab Pro GPU Plan

`scripts/run_colab.py` and `notebooks/colab_kv_cache_compression.ipynb` run real-model needle-in-a-haystack sweeps on ungated `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-7B-Instruct` across context lengths `4096, 8192, 16384, 32768`, writing `inference-contract/v1` JSONL rows to `results/colab/` with CUDA device metadata, `prefill_tok_s`, `tpot_ms_p50`, `decode_tok_s`, and exact `kv_bytes_per_token`.
