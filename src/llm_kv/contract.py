"""Frozen cross-repo measurement schema (inference-contract/v1)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HardwareInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: Literal["mps", "cpu", "cuda", "simulated"]
    chip_or_gpu: str
    memory_gb: float
    theoretical_bw_gbps: float
    load_avg_1m: float
    is_simulated: bool


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    params_m: float
    weight_bits: float
    kv_bits: float
    backend: Literal["pytorch", "ollama", "llama.cpp", "mlx-lm", "vllm", "fake"]


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: str
    calibration_source: str | None = None
    context_len: int
    batch_size: int = 1
    seed: int = 42
    extra: dict[str, Any] = Field(default_factory=dict)


class QualityMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: str
    metric: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    n: int
    perplexity: float | None = None
    json_valid_rate: float | None = None
    tool_arg_exact_rate: float | None = None
    needle_recall: float | None = None


class LatencyMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ttft_ms_p50: float | None = None
    ttft_ms_p95: float | None = None
    tpot_ms_p50: float | None = None
    tpot_ms_p95: float | None = None
    prefill_tok_s: float | None = None
    decode_tok_s: float | None = None
    goodput_rps: float | None = None


class MemoryMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    peak_ram_mb: float | None = None
    weights_mb: float | None = None
    kv_bytes_per_token: float | None = None
    achieved_bw_gbps: float | None = None
    bw_utilization_pct: float | None = None


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["inference-contract/v1"] = "inference-contract/v1"
    run_id: str
    repo: Literal[
        "llm-quantization-lab",
        "llm-inference-benchmark",
        "llm-kv-cache-compression",
    ] = "llm-kv-cache-compression"
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    hardware: HardwareInfo
    model: ModelInfo
    config: RunConfig
    quality: QualityMetrics | None = None
    latency: LatencyMetrics | None = None
    memory: MemoryMetrics | None = None
