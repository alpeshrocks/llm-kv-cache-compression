"""Tests for inference-contract/v1 validation, engine_audit, report, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from llm_kv.cli import main
from llm_kv.contract import (
    HardwareInfo,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    RunRecord,
)
from llm_kv.engine_audit import audit_local_engines, format_engine_audit_text
from llm_kv.report import generate_reports


def test_contract_round_trip_and_strict_fields() -> None:
    rec = RunRecord(
        run_id="test-run",
        hardware=HardwareInfo(
            device="cpu",
            chip_or_gpu="Apple Silicon (arm64)",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=1.2,
            is_simulated=True,
        ),
        model=ModelInfo(
            name="synthetic-mha-4h-32d",
            params_m=0.0,
            weight_bits=16.0,
            kv_bits=4.0,
            backend="pytorch",
        ),
        config=RunConfig(method="kivi_4bit", context_len=256),
        quality=QualityMetrics(
            suite="needle_recall",
            metric="recall_rate",
            value=1.0,
            ci_low=0.56,
            ci_high=1.0,
            n=5,
            needle_recall=1.0,
        ),
        latency=LatencyMetrics(tpot_ms_p50=1.2, tpot_ms_p95=1.5),
        memory=MemoryMetrics(kv_bytes_per_token=204.0),
    )
    assert rec.schema_version == "inference-contract/v1"
    assert rec.repo == "llm-kv-cache-compression"
    raw = rec.model_dump_json()
    reloaded = RunRecord.model_validate_json(raw)
    assert reloaded == rec

    with pytest.raises(ValidationError):
        RunConfig(method="kivi_4bit", context_len=256, unknown_field="nope")  # type: ignore[call-arg]


def test_engine_audit_handles_missing_binaries() -> None:
    with (
        patch("llm_kv.engine_audit.shutil.which", return_value=None),
        patch("llm_kv.engine_audit.importlib.util.find_spec", return_value=None),
    ):
        report = audit_local_engines()
    assert report.any_available is False
    assert len(report.engines) == 3
    text = format_engine_audit_text(report)
    assert "unavailable" in text


def test_cli_demo_and_audit_and_partial_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["demo"]) == 0
    demo_out = capsys.readouterr().out
    assert "full_fp16" in demo_out
    assert "INT4" in demo_out

    assert main(["audit-engines", "--json"]) == 0
    audit_payload = json.loads(capsys.readouterr().out)
    assert "engines" in audit_payload

    # Report generation must work even when results/ is empty.
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Temp\n<!-- results:summary:start -->\nold\n<!-- results:summary:end -->\n",
        encoding="utf-8",
    )
    generate_reports(tmp_path)
    assert (tmp_path / "results" / "RESULTS.md").exists()
    assert (tmp_path / "docs" / "kv_budget_vs_recall.svg").exists()
    assert "No sweep results" in readme.read_text(encoding="utf-8")
