# Results (Synthetic Attention Simulation)

All numbers below were generated locally on CPU (`OMP_NUM_THREADS=4`, `VECLIB_MAXIMUM_THREADS=4`)
using deterministic synthetic multi-head attention tasks (`is_simulated=true`).
Raw records follow `inference-contract/v1` under `results/`.

Source files:
- `results/sweep.jsonl` — policy sweep across tasks, depths, and seeds
- `results/kivi_quant.jsonl` — KIVI packed-bit byte breakdown and reconstruction MSE
- `results/multilayer.jsonl` — 2-layer causal attention block drift vs. FullKV
- `results/engine_audit.json` — optional local real-engine detection

## Cross-Task Recall at Matched Budgets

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

## Needle-in-a-Haystack Depth Breakdown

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

## KIVI Byte Accounting and Reconstruction MSE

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

## 2-Layer Causal Block Drift (Context 256, Eviction Budget 64 Tokens)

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

## Measured on Colab Pro GPU (Real Open-Weight Models)

Real GPU needle-in-a-haystack runs from `results/colab/*.jsonl` (`is_simulated=false`). `Qwen/Qwen2.5-7B-Instruct` sweeps require >= 30 GB VRAM (A100); optional local `llama.cpp` / `mlx-lm` audits remain unrun where those binaries are absent.

| Model | GPU | Ctx | Method | KV B/tok | KV bits | Recall | Prefill (tok/s) | TPOT (ms) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 2048 | `full_fp16` | 28672.0 | 16.00 | 100% | 665 | 51.18 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 2048 | `sliding_window` | 7166.1 | 4.00 | 33% | 767 | 44.72 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 2048 | `streaming_llm` | 7166.1 | 4.00 | 33% | 761 | 48.57 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 2048 | `kivi_8bit` | 16671.7 | 9.30 | 100% | 756 | 48.65 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 2048 | `kivi_4bit` | 9814.4 | 5.48 | 100% | 743 | 49.81 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 2048 | `kivi_2bit` | 6385.8 | 3.56 | 67% | 735 | 47.19 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 4096 | `full_fp16` | 28672.0 | 16.00 | 67% | 666 | 46.53 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 4096 | `sliding_window` | 7165.1 | 4.00 | 33% | 661 | 48.74 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 4096 | `streaming_llm` | 7165.1 | 4.00 | 33% | 649 | 48.48 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 4096 | `kivi_8bit` | 16338.7 | 9.12 | 100% | 635 | 52.86 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 4096 | `kivi_4bit` | 9291.1 | 5.18 | 100% | 635 | 44.62 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 4096 | `kivi_2bit` | 5767.3 | 3.22 | 67% | 626 | 47.85 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 8192 | `full_fp16` | 28672.0 | 16.00 | 67% | 543 | 53.13 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 8192 | `sliding_window` | 7165.5 | 4.00 | 33% | 547 | 46.70 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 8192 | `streaming_llm` | 7165.5 | 4.00 | 0% | 547 | 49.87 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 8192 | `kivi_8bit` | 16270.1 | 9.08 | 67% | 547 | 51.17 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 8192 | `kivi_4bit` | 9183.3 | 5.12 | 100% | 542 | 54.69 |
| `Qwen/Qwen2.5-1.5B-Instruct` | `Tesla T4` | 8192 | `kivi_2bit` | 5639.9 | 3.15 | 100% | 539 | 53.71 |
