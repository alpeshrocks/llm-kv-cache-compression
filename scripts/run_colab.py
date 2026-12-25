"""Colab Pro GPU sweep script for real long-context KV-cache compression runs.

Intended for L4/A100 GPUs using ungated Qwen2.5-Instruct models.
Supports both legacy ``DynamicCache.key_cache/value_cache`` and newer
``DynamicCache.layers[i].keys/values`` APIs in ``transformers``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from llm_kv.contract import (
    HardwareInfo,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    RunRecord,
)
from llm_kv.policies import KIVIKV, fp16_kv_bytes
from llm_kv.tasks import build_needle_prompt


def _detect_cuda_hardware() -> HardwareInfo:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for run_colab.py.")
    props = torch.cuda.get_device_properties(0)
    mem_gb = round(props.total_memory / (1024**3), 2)
    name = str(props.name)
    bw_gbps = 300.0
    if "A100" in name:
        bw_gbps = 1935.0 if mem_gb >= 70 else 1555.0
    elif "L4" in name:
        bw_gbps = 300.0
    elif "T4" in name:
        bw_gbps = 320.0
    return HardwareInfo(
        device="cuda",
        chip_or_gpu=name,
        memory_gb=mem_gb,
        theoretical_bw_gbps=bw_gbps,
        load_avg_1m=0.0,
        is_simulated=False,
    )


def _get_cache_layer_count(pkv: Any) -> int:
    if hasattr(pkv, "key_cache"):
        return len(pkv.key_cache)
    if hasattr(pkv, "layers"):
        return len(pkv.layers)
    return len(pkv)


def _get_layer_kv(pkv: Any, idx: int) -> tuple[Any, Any]:
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[idx], pkv.value_cache[idx]
    layer = pkv.layers[idx]
    return layer.keys, layer.values


def _set_layer_kv(pkv: Any, idx: int, k: Any, v: Any) -> None:
    if hasattr(pkv, "key_cache"):
        pkv.key_cache[idx] = k
        pkv.value_cache[idx] = v
        return
    layer = pkv.layers[idx]
    layer.keys = k
    layer.values = v


def _compress_cache_for_method(
    past_key_values: Any,
    method: str,
    budget_frac: float,
) -> tuple[Any, float, float]:
    """Apply eviction or KIVI quantization to a transformers DynamicCache.

    Returns ``(modified_cache, kv_bytes_per_token, effective_kv_bits)``.
    """
    import torch

    num_layers = _get_cache_layer_count(past_key_values)
    total_bytes = 0
    total_fp16 = 0
    k0, _ = _get_layer_kv(past_key_values, 0)
    seq_len = int(k0.shape[2])
    budget_tokens = max(16, math.floor(seq_len * budget_frac))

    for layer_idx in range(num_layers):
        k, v = _get_layer_kv(past_key_values, layer_idx)
        total_fp16 += fp16_kv_bytes(int(k.numel()), int(v.numel()))

        if method == "full_fp16":
            total_bytes += fp16_kv_bytes(int(k.numel()), int(v.numel()))
        elif method == "sliding_window":
            k_new = k[:, :, -budget_tokens:, :].contiguous()
            v_new = v[:, :, -budget_tokens:, :].contiguous()
            _set_layer_kv(past_key_values, layer_idx, k_new, v_new)
            total_bytes += fp16_kv_bytes(int(k_new.numel()), int(v_new.numel()))
        elif method == "streaming_llm":
            n_sink = 4
            win = max(1, budget_tokens - n_sink)
            k_new = torch.cat([k[:, :, :n_sink, :], k[:, :, -win:, :]], dim=2).contiguous()
            v_new = torch.cat([v[:, :, :n_sink, :], v[:, :, -win:, :]], dim=2).contiguous()
            _set_layer_kv(past_key_values, layer_idx, k_new, v_new)
            total_bytes += fp16_kv_bytes(int(k_new.numel()), int(v_new.numel()))
        elif method.startswith("kivi_"):
            bits = int(method.split("_")[1].replace("bit", ""))
            pol = KIVIKV(bits=bits, group_size=32, residual_size=32)
            pol.update(k, v)
            k_hat, v_hat = pol.read()
            _set_layer_kv(
                past_key_values,
                layer_idx,
                k_hat.to(device=k.device, dtype=k.dtype).contiguous(),
                v_hat.to(device=v.device, dtype=v.dtype).contiguous(),
            )
            total_bytes += pol.bytes_used()
        else:
            raise ValueError(f"Unsupported Colab sweep method: {method}")

    eff_bits = 16.0 * (total_bytes / total_fp16) if total_fp16 else 16.0
    return past_key_values, total_bytes / max(1, seq_len), eff_bits


def run_colab_sweep(
    model_id: str,
    context_lens: list[int],
    methods: list[str],
    budget_frac: float,
    depths: list[float],
    output_path: Path,
    seed: int = 42,
) -> None:
    """Run real long-context needle retrieval sweeps on a CUDA GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    hw = _detect_cuda_hardware()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for ctx in context_lens:
            for method in methods:
                hits = 0
                prefill_rates: list[float] = []
                decode_tpots: list[float] = []
                kv_b_tok_vals: list[float] = []
                eff_bits_vals: list[float] = []

                for idx, depth in enumerate(depths):
                    code = f"AMBER-{1000 + ctx + idx}"
                    prompt, expected = build_needle_prompt(
                        approx_tokens=ctx, depth=depth, code=code, seed=seed + idx
                    )
                    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
                    prompt_tokens = int(inputs["input_ids"].shape[1])

                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        out = model(**inputs, use_cache=True)
                    torch.cuda.synchronize()
                    prefill_s = max(1e-6, time.perf_counter() - t0)
                    prefill_rates.append(prompt_tokens / prefill_s)

                    pkv, kv_b_tok, eff_bits = _compress_cache_for_method(
                        out.past_key_values, method=method, budget_frac=budget_frac
                    )
                    kv_b_tok_vals.append(kv_b_tok)
                    eff_bits_vals.append(eff_bits)

                    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                    generated: list[int] = [int(next_tok.item())]
                    step_ms: list[float] = []
                    for step in range(24):
                        pos_ids = torch.tensor([[prompt_tokens + step]], device="cuda")
                        torch.cuda.synchronize()
                        ts = time.perf_counter()
                        with torch.no_grad():
                            step_out = model(
                                input_ids=next_tok,
                                position_ids=pos_ids,
                                past_key_values=pkv,
                                use_cache=True,
                            )
                        torch.cuda.synchronize()
                        step_ms.append((time.perf_counter() - ts) * 1000.0)
                        pkv = step_out.past_key_values
                        next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
                        tok_id = int(next_tok.item())
                        generated.append(tok_id)
                        if tok_id == tokenizer.eos_token_id:
                            break

                    text = tokenizer.decode(generated, skip_special_tokens=True)
                    if expected in text:
                        hits += 1
                    if step_ms:
                        decode_tpots.append(sum(step_ms) / len(step_ms))

                n = len(depths)
                mean_kv_b = sum(kv_b_tok_vals) / max(1, n)
                mean_bits = sum(eff_bits_vals) / max(1, n)
                mean_prefill = sum(prefill_rates) / max(1, n)
                mean_tpot = sum(decode_tpots) / max(1, len(decode_tpots))
                rec = RunRecord(
                    run_id=f"{model_id.split('/')[-1]}-{method}-c{ctx}",
                    hardware=hw,
                    model=ModelInfo(
                        name=model_id,
                        params_m=params_m,
                        weight_bits=16.0,
                        kv_bits=round(mean_bits, 3),
                        backend="pytorch",
                    ),
                    config=RunConfig(
                        method=method,
                        context_len=ctx,
                        batch_size=1,
                        seed=seed,
                        extra={"budget_frac": budget_frac, "depths": depths},
                    ),
                    quality=QualityMetrics(
                        suite="needle_recall_real",
                        metric="recall_rate",
                        value=round(hits / max(1, n), 4),
                        n=n,
                        needle_recall=round(hits / max(1, n), 4),
                    ),
                    latency=LatencyMetrics(
                        prefill_tok_s=round(mean_prefill, 2),
                        tpot_ms_p50=round(mean_tpot, 3),
                        decode_tok_s=round(1000.0 / max(1e-6, mean_tpot), 2),
                    ),
                    memory=MemoryMetrics(
                        kv_bytes_per_token=round(mean_kv_b, 2),
                    ),
                )
                fh.write(json.dumps(rec.model_dump()) + "\n")
                fh.flush()
                print(
                    f"[ctx={ctx} {method:<14}] recall={hits}/{n} "
                    f"kv_b/tok={mean_kv_b:.1f} ({mean_bits:.2f}b) "
                    f"prefill={mean_prefill:.0f}tok/s tpot={mean_tpot:.2f}ms"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab Pro GPU KV-cache compression sweep.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--context-lens", nargs="+", type=int, default=[2048, 4096, 8192])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "full_fp16",
            "sliding_window",
            "streaming_llm",
            "kivi_8bit",
            "kivi_4bit",
            "kivi_2bit",
        ],
    )
    parser.add_argument("--budget-frac", type=float, default=0.25)
    parser.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    parser.add_argument("--output", default="results/colab/qwen25_sweep.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_colab_sweep(
        model_id=args.model,
        context_lens=args.context_lens,
        methods=args.methods,
        budget_frac=args.budget_frac,
        depths=args.depths,
        output_path=Path(args.output),
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
