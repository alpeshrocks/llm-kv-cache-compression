# llm-kv-cache-compression

Unified Python harness comparing KV-cache eviction policies (Sliding Window, StreamingLLM, H2O, SnapKV) and KIVI-style asymmetric quantization (INT8, INT4, INT2) under exact byte accounting and the `inference-contract/v1` schema.

## What I found

All measured tables below come from deterministic **synthetic multi-head attention simulations** (`is_simulated=true`, 4-thread CPU cap, `context_len=256`, 5 seeds, `results/sweep.jsonl`). No pretrained LLM weights were downloaded or run locally.

### Cross-task recall at matched budgets (synthetic simulation)

<!-- results:summary:start -->
| Policy | Budget | KV % of FP16 | KV B/tok | Needle | Multi-hop | Assoc. Recall | Aggregation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_fp16` | 100% | 100.0% | 512.0 | 100% (n=15) | 100% (n=5) | 100% (n=5) | 100% (n=5) |
| `sliding_window` | 50% | 50.0% | 256.0 | 67% (n=15) | 0% (n=5) | 0% (n=5) | 0% (n=5) |
| `sliding_window` | 25% | 25.0% | 128.0 | 33% (n=15) | 0% (n=5) | 0% (n=5) | 0% (n=5) |
| `streaming_llm` | 50% | 50.0% | 256.0 | 33% (n=15) | 0% (n=5) | 0% (n=5) | 0% (n=5) |
| `streaming_llm` | 25% | 25.0% | 128.0 | 33% (n=15) | 0% (n=5) | 0% (n=5) | 0% (n=5) |
| `h2o` | 50% | 50.0% | 256.0 | 100% (n=15) | 100% (n=5) | 100% (n=5) | 100% (n=5) |
| `h2o` | 25% | 25.0% | 128.0 | 100% (n=15) | 100% (n=5) | 100% (n=5) | 100% (n=5) |
| `snapkv` | 50% | 50.0% | 256.0 | 100% (n=15) | 100% (n=5) | 100% (n=5) | 100% (n=5) |
| `snapkv` | 25% | 25.0% | 128.0 | 100% (n=15) | 100% (n=5) | 100% (n=5) | 100% (n=5) |
| `kivi_8bit` | quant-8b | 61.7% | 316.0 | 100% (n=15) | 100% (n=5) | 100% (n=5) | 100% (n=5) |
| `kivi_4bit` | quant-4b | 39.8% | 204.0 | 100% (n=15) | 100% (n=5) | 100% (n=5) | 100% (n=5) |
| `kivi_2bit` | quant-2b | 28.9% | 148.0 | 100% (n=15) | 100% (n=5) | 100% (n=5) | 100% (n=5) |
<!-- results:summary:end -->

![KV budget vs needle recall](docs/kv_budget_vs_recall.svg)

### Needle-in-a-haystack recall by depth (synthetic simulation)

<!-- results:depth:start -->
| Policy | Budget | KV % of FP16 | Depth 0.1 | Depth 0.5 | Depth 0.9 | Mean Target Cosine | Target Retained |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_fp16` | 100% | 100.0% | 100% | 100% | 100% | 1.000 | 100% |
| `sliding_window` | 25% | 25.0% | 0% | 0% | 100% | 0.383 | 33% |
| `sliding_window` | 50% | 50.0% | 0% | 100% | 100% | 0.675 | 67% |
| `streaming_llm` | 25% | 25.0% | 0% | 0% | 100% | 0.385 | 33% |
| `streaming_llm` | 50% | 50.0% | 0% | 0% | 100% | 0.345 | 33% |
| `h2o` | 25% | 25.0% | 100% | 100% | 100% | 1.000 | 100% |
| `h2o` | 50% | 50.0% | 100% | 100% | 100% | 1.000 | 100% |
| `snapkv` | 25% | 25.0% | 100% | 100% | 100% | 1.000 | 100% |
| `snapkv` | 50% | 50.0% | 100% | 100% | 100% | 1.000 | 100% |
| `kivi_8bit` | quant-8b | 61.7% | 100% | 100% | 100% | 1.000 | 100% |
| `kivi_4bit` | quant-4b | 39.8% | 100% | 100% | 100% | 0.998 | 100% |
| `kivi_2bit` | quant-2b | 28.9% | 100% | 100% | 100% | 0.953 | 100% |
<!-- results:depth:end -->

### KIVI byte accounting and reconstruction MSE

Fixed `group_size=32` and `residual_size=32` across context lengths. Code bytes are measured from actual bit-packed `uint8` buffers, metadata counts 2-byte FP16 scale and 2-byte FP16 zero-point per group, and residual counts unquantized FP16 tokens.

<!-- results:kivi:start -->
| Context Len | Bits | Code Bytes | Meta Bytes | Residual Bytes | Total Bytes | % of FP16 | Key MSE | Value MSE | Attn Out Cosine |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | INT8 | 57344 | 7168 | 16384 | 80896 | 61.7% | 0.00006 | 0.00002 | 1.0000 |
| 256 | INT4 | 28672 | 7168 | 16384 | 52224 | 39.8% | 0.01758 | 0.00533 | 0.9934 |
| 256 | INT2 | 14336 | 7168 | 16384 | 37888 | 28.9% | 0.44991 | 0.13463 | 0.8063 |
| 512 | INT8 | 122880 | 15360 | 16384 | 154624 | 59.0% | 0.00007 | 0.00002 | 1.0000 |
| 512 | INT4 | 61440 | 15360 | 16384 | 93184 | 35.5% | 0.01962 | 0.00569 | 0.9909 |
| 512 | INT2 | 30720 | 15360 | 16384 | 62464 | 23.8% | 0.49230 | 0.14409 | 0.7845 |
| 1024 | INT8 | 253952 | 31744 | 16384 | 302080 | 57.6% | 0.00007 | 0.00002 | 1.0000 |
| 1024 | INT4 | 126976 | 31744 | 16384 | 175104 | 33.4% | 0.01970 | 0.00594 | 0.9903 |
| 1024 | INT2 | 63488 | 31744 | 16384 | 111616 | 21.3% | 0.49525 | 0.15015 | 0.8080 |
<!-- results:kivi:end -->

### 2-layer causal block drift (synthetic simulation)

<!-- results:multilayer:start -->
| Policy | Budget | KV % of FP16 | Hidden Cosine vs Full | Hidden MSE vs Full | Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| `full_fp16` | 100% | 100.0% | 1.0000 | 0.000000 | 0.00 |
| `sliding_window` | 25% | 25.0% | 0.9656 | 0.068871 | 2.15 |
| `streaming_llm` | 25% | 25.0% | 0.9672 | 0.065548 | 2.49 |
| `h2o` | 25% | 25.0% | 0.9727 | 0.054641 | 2.87 |
| `snapkv` | 25% | 25.0% | 0.9693 | 0.061351 | 3.12 |
| `kivi_8bit` | quant-8b | 61.7% | 1.0000 | 0.000003 | 6.67 |
| `kivi_4bit` | quant-4b | 39.8% | 0.9996 | 0.000898 | 11.58 |
| `kivi_2bit` | quant-2b | 28.9% | 0.9883 | 0.023316 | 14.35 |
<!-- results:multilayer:end -->

### Not yet run (Colab Pro GPU / real-engine audits)

The commands below require a CUDA GPU or external engine binaries with local model weights and have not been executed here:

```bash
# Colab Pro L4/A100 long-context sweep (4k-32k) on ungated Qwen2.5 models
python scripts/run_colab.py --model Qwen/Qwen2.5-1.5B-Instruct --context-lens 4096 8192 16384 32768
python scripts/run_colab.py --model Qwen/Qwen2.5-7B-Instruct --context-lens 4096 8192 16384

# Optional local llama.cpp KV quantization audit (if llama-bench is installed)
llama-bench -m <model.gguf> -p 4096 -n 128 -ctk f16,q8_0,q4_0 -ctv f16,q8_0,q4_0

# Optional local mlx-lm KV quantization audit (if mlx_lm and local weights are installed)
python -m mlx_lm.generate --model <local-mlx-model> --kv-bits 4 --kv-group-size 64 --prompt "<prompt>" --max-tokens 32
```

## Quick start

```bash
uv sync --offline || uv sync
OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 uv run llm-kv demo
OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 uv run llm-kv results
uv run llm-kv audit-engines
```

Makefile shortcuts: `make setup`, `make check`, `make demo`, `make results`, `make report`.

## How it works

```mermaid
flowchart LR
    T[Synthetic Tasks<br/>needle / multi-hop / assoc / agg] --> A[Multi-Head Causal<br/>Attention Harness]
    B[TinyCausalBlock<br/>2-layer RMSNorm + SwiGLU] --> A
    A --> P{KVPolicy Protocol}
    P --> F[FullKV<br/>FP16 reference]
    P --> E[Eviction Policies<br/>Sliding / StreamingLLM / H2O / SnapKV]
    P --> K[KIVIKV<br/>per-channel K + per-token V<br/>INT8 / INT4 / INT2 + FP16 residual]
    F --> R[inference-contract/v1<br/>JSONL + ByteBreakdown]
    E --> R
    K --> R
    R --> G[RESULTS.md + SVG + README]
```

## How it was tested

- Hypothesis property tests confirm `SlidingWindowKV`, `StreamingLLMKV`, `H2OKV`, and `SnapKVKV` never exceed their token or FP16 byte budgets under arbitrary chunked updates.
- `FullKV` matches uncached causal scaled dot-product attention within float32 rounding (`atol=1e-6`).
- `StreamingLLMKV` retains sink indices `0..n_sink-1` and the most recent window across streaming token appends.
- `KIVIKV` bit packing round-trips exactly for 2, 4, and 8 bits (including odd lengths), with strictly decreasing total bytes (`FP16 > INT8 > INT4 > INT2`) and strictly increasing reconstruction MSE (`INT8 < INT4 < INT2`).
- H2O and SnapKV beat naive `SlidingWindowKV` on early-depth (`0.1`) needle retrieval at matched 25% byte budget.
- `contract.py` enforces `inference-contract/v1` with `extra="forbid"`; `engine_audit.py` reports missing local binaries cleanly without downloading.

## Limits and failures seen

- Synthetic simulations isolate eviction and quantization mechanics, but do not reproduce RoPE positional effects, grouped-query attention sharing, or learned outlier channels from real LLMs.
- `H2OKV` and `SnapKVKV` pool scores across heads so `read()` returns rectangular tensors; per-head eviction requires ragged masks or paged block tables.
- At short context (`T=256`), `KIVIKV` with `residual_size=32` pays significant FP16 residual overhead, so INT4 uses ~39.8% of FP16 rather than its asymptotic ~31.25% (and INT2 uses ~28.9% rather than ~18.75%).
- `SlidingWindowKV` and `StreamingLLMKV` score 0% on early-depth (`0.1`) needle retrieval once the needle falls behind the retained window. At 50% budget (`T=256`, `needle_idx=128`), reserving 4 sink tokens in `StreamingLLMKV` shrinks the recent window from 128 to 124 tokens (`132..255`), dropping the depth `0.5` needle that `SlidingWindowKV` (`128..255`) narrowly keeps.
- Real-engine audits (`llama-cli`, `llama-bench`, `mlx_lm`) are optional wrappers and have not been run against real weights in this environment.

## Credits

- **StreamingLLM**: Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (2023).
- **H2O**: Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models* (2023).
- **SnapKV**: Li et al., *SnapKV: LLM Knows What You are Looking for Before Generation* (2024).
- **KIVI**: Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* (2024).
- Related repo conventions and contract alignment with `agent-serve`, `llm-quantization-lab`, and `llm-inference-benchmark`.

## License

MIT — Copyright (c) 2026 Alpesh Shinde.
