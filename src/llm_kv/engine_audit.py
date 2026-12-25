"""Optional local engine detection for real KV-cache quantization audits.

Never downloads models, weights, or packages. Gracefully reports unavailable
engines and emits ready-to-run commands for machines that have them installed.
"""

from __future__ import annotations

import importlib.util
import shutil
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class EngineStatus:
    """Availability report for one external inference engine."""

    engine: str
    available: bool
    binary_or_module: str
    kv_flags: tuple[str, ...]
    supported_kv_modes: tuple[str, ...]
    suggested_command: str
    notes: str


@dataclass(frozen=True, slots=True)
class EngineAuditReport:
    """Combined local audit report for real-engine KV-cache quantization."""

    engines: tuple[EngineStatus, ...]
    any_available: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "any_available": self.any_available,
            "engines": [asdict(e) for e in self.engines],
        }


def audit_local_engines() -> EngineAuditReport:
    """Detect ``llama-cli``, ``llama-bench``, and ``mlx_lm`` without side effects."""
    llama_cli = shutil.which("llama-cli") is not None
    llama_bench = shutil.which("llama-bench") is not None
    mlx_lm = importlib.util.find_spec("mlx_lm") is not None

    engines = (
        EngineStatus(
            engine="llama.cpp (llama-cli)",
            available=llama_cli,
            binary_or_module="llama-cli",
            kv_flags=("-ctk", "-ctv"),
            supported_kv_modes=("f16", "q8_0", "q4_0"),
            suggested_command=(
                'llama-cli -m <model.gguf> -c 8192 -ctk q4_0 -ctv q4_0 -p "<prompt>" -n 32'
            ),
            notes=(
                "Detected on PATH."
                if llama_cli
                else "Not installed on PATH; install llama.cpp and supply a local GGUF model."
            ),
        ),
        EngineStatus(
            engine="llama.cpp (llama-bench)",
            available=llama_bench,
            binary_or_module="llama-bench",
            kv_flags=("-ctk", "-ctv", "-p", "-n"),
            supported_kv_modes=("f16", "q8_0", "q4_0"),
            suggested_command=(
                "llama-bench -m <model.gguf> -p 4096 -n 128 -ctk f16,q8_0,q4_0 -ctv f16,q8_0,q4_0"
            ),
            notes=(
                "Detected on PATH."
                if llama_bench
                else "Not installed on PATH; install llama.cpp to measure real KV bandwidth."
            ),
        ),
        EngineStatus(
            engine="mlx-lm",
            available=mlx_lm,
            binary_or_module="mlx_lm",
            kv_flags=("--kv-bits", "--kv-group-size", "--quantized-kv-start"),
            supported_kv_modes=("fp16", "8", "4"),
            suggested_command=(
                "python -m mlx_lm.generate --model <local-mlx-model> --kv-bits 4 "
                '--kv-group-size 64 --prompt "<prompt>" --max-tokens 32'
            ),
            notes=(
                "Python module importable."
                if mlx_lm
                else "Module mlx_lm not installed in this environment."
            ),
        ),
    )
    return EngineAuditReport(
        engines=engines,
        any_available=any(e.available for e in engines),
    )


def format_engine_audit_text(report: EngineAuditReport) -> str:
    """Format an engine audit report as plain English text."""
    lines = ["Local real-engine audit (no downloads performed):"]
    for eng in report.engines:
        status = "available" if eng.available else "unavailable"
        lines.append(f"- {eng.engine}: {status} ({eng.notes})")
        lines.append(
            f"  flags: {' '.join(eng.kv_flags)} | modes: {', '.join(eng.supported_kv_modes)}"
        )
        lines.append(f"  command: {eng.suggested_command}")
    return "\n".join(lines)
