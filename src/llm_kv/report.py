"""Report generator: RESULTS.md, SVG chart, and README table updater."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from llm_kv.contract import RunRecord

_POLICY_ORDER = (
    "full_fp16",
    "sliding_window",
    "streaming_llm",
    "h2o",
    "snapkv",
    "kivi_8bit",
    "kivi_4bit",
    "kivi_2bit",
)

_POLICY_COLORS: dict[str, str] = {
    "full_fp16": "#1f2937",
    "sliding_window": "#dc2626",
    "streaming_llm": "#ea580c",
    "h2o": "#2563eb",
    "snapkv": "#059669",
    "kivi_8bit": "#4f46e5",
    "kivi_4bit": "#7c3aed",
    "kivi_2bit": "#a21caf",
}


def load_run_records(path: Path) -> list[RunRecord]:
    """Load and validate ``inference-contract/v1`` JSONL records if file exists."""
    if not path.exists():
        return []
    records: list[RunRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(RunRecord.model_validate_json(stripped))
    return records


def load_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    """Load arbitrary JSONL dict rows if file exists."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def _sort_key_record(rec: RunRecord) -> tuple[int, str]:
    method = rec.config.method
    try:
        idx = _POLICY_ORDER.index(method)
    except ValueError:
        idx = len(_POLICY_ORDER)
    return (idx, str(rec.config.extra.get("budget_label", "")))


def render_summary_table(records: list[RunRecord]) -> str:
    """Render Markdown summary table across tasks per (policy, budget)."""
    if not records:
        return "_No sweep results found yet. Run `make results`._"

    # Group by (policy, budget_label).
    grouped: dict[tuple[str, str], dict[str, RunRecord]] = {}
    for rec in records:
        if rec.quality is None:
            continue
        key = (rec.config.method, str(rec.config.extra.get("budget_label", "")))
        grouped.setdefault(key, {})[rec.quality.suite] = rec

    lines = [
        "| Policy | Budget | KV % of FP16 | KV B/tok | Needle | Multi-hop | Assoc. Recall | Aggregation |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _order_key(item: tuple[str, str]) -> tuple[int, float]:
        pol, bud = item
        try:
            p_idx = _POLICY_ORDER.index(pol)
        except ValueError:
            p_idx = len(_POLICY_ORDER)
        sample = next(iter(grouped[item].values()))
        pct = float(sample.config.extra.get("pct_of_fp16", 100.0))
        return (p_idx, -pct if bud else 0.0)

    for key in sorted(grouped.keys(), key=_order_key):
        pol, bud = key
        by_task = grouped[key]
        sample = next(iter(by_task.values()))
        pct = float(sample.config.extra.get("pct_of_fp16", 100.0))
        b_tok = (
            sample.memory.kv_bytes_per_token
            if sample.memory and sample.memory.kv_bytes_per_token is not None
            else 0.0
        )

        def _fmt_task(task_name: str, _by_task: dict[str, RunRecord] = by_task) -> str:
            r = _by_task.get(task_name)
            if r is None or r.quality is None:
                return "-"
            return f"{r.quality.value * 100.0:.0f}% (n={r.quality.n})"

        lines.append(
            f"| `{pol}` | {bud} | {pct:.1f}% | {b_tok:.1f} | "
            f"{_fmt_task('needle_recall')} | {_fmt_task('multi_hop_chain')} | "
            f"{_fmt_task('associative_recall')} | {_fmt_task('key_value_aggregation')} |"
        )
    return "\n".join(lines)


def render_depth_table(records: list[RunRecord]) -> str:
    """Render Needle-in-a-Haystack recall broken down by relative depth."""
    needle_recs = [
        r for r in records if r.quality is not None and r.quality.suite == "needle_recall"
    ]
    if not needle_recs:
        return "_No needle depth results found yet. Run `make results`._"

    lines = [
        "| Policy | Budget | KV % of FP16 | Depth 0.1 | Depth 0.5 | Depth 0.9 | Mean Target Cosine | Target Retained |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in sorted(needle_recs, key=_sort_key_record):
        bud = str(rec.config.extra.get("budget_label", ""))
        pct = float(rec.config.extra.get("pct_of_fp16", 100.0))
        by_d = rec.config.extra.get("recall_by_depth", {})
        d01 = f"{float(by_d.get('0.1', 0.0)) * 100.0:.0f}%" if "0.1" in by_d else "-"
        d05 = f"{float(by_d.get('0.5', 0.0)) * 100.0:.0f}%" if "0.5" in by_d else "-"
        d09 = f"{float(by_d.get('0.9', 0.0)) * 100.0:.0f}%" if "0.9" in by_d else "-"
        cos = float(rec.config.extra.get("mean_cosine_target", 0.0))
        ret = float(rec.config.extra.get("target_retained_rate", 0.0)) * 100.0
        lines.append(
            f"| `{rec.config.method}` | {bud} | {pct:.1f}% | {d01} | {d05} | {d09} | {cos:.3f} | {ret:.0f}% |"
        )
    return "\n".join(lines)


def render_kivi_table(rows: list[dict[str, Any]]) -> str:
    """Render KIVI packed-byte accounting and reconstruction MSE table."""
    if not rows:
        return "_No KIVI quantization results found yet. Run `make results`._"

    lines = [
        "| Context Len | Bits | Code Bytes | Meta Bytes | Residual Bytes | Total Bytes | % of FP16 | Key MSE | Value MSE | Attn Out Cosine |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['context_len']} | INT{row['bits']} | {row['code_bytes']} | "
            f"{row['metadata_bytes']} | {row['residual_bytes']} | {row['total_bytes']} | "
            f"{row['pct_of_fp16']:.1f}% | {row['k_mse']:.5f} | {row['v_mse']:.5f} | "
            f"{row['attn_out_cosine']:.4f} |"
        )
    return "\n".join(lines)


def render_multilayer_table(rows: list[dict[str, Any]]) -> str:
    """Render 2-layer causal attention block drift table."""
    if not rows:
        return "_No multi-layer block results found yet. Run `make results`._"

    lines = [
        "| Policy | Budget | KV % of FP16 | Hidden Cosine vs Full | Hidden MSE vs Full | Latency (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['policy_name']}` | {row['budget_label']} | {row['pct_of_fp16']:.1f}% | "
            f"{row['hidden_cosine_vs_full']:.4f} | {row['hidden_mse_vs_full']:.6f} | "
            f"{row['latency_ms']:.2f} |"
        )
    return "\n".join(lines)


def write_budget_recall_svg(records: list[RunRecord], out_path: Path) -> None:
    """Generate a clean dependency-free SVG plot of KV % of FP16 vs. Needle Recall."""
    needle_recs = [
        r for r in records if r.quality is not None and r.quality.suite == "needle_recall"
    ]
    width, height = 720, 400
    pad_l, pad_r, pad_t, pad_b = 70, 175, 42, 60
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_pos(pct: float) -> float:
        clamped = max(0.0, min(105.0, pct))
        return pad_l + (clamped / 105.0) * plot_w

    def y_pos(recall: float) -> float:
        clamped = max(0.0, min(1.05, recall))
        return pad_t + plot_h - (clamped / 1.05) * plot_h

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="24" font-size="15" font-weight="600" fill="#111827">'
        "KV Budget (% of FP16) vs. Needle Recall (Synthetic Attention Simulation)</text>",
    ]

    # Grid lines.
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y_pos(tick)
        svg.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" '
            f'fill="#4b5563">{int(tick * 100)}%</text>'
        )

    for tick_x in (0, 25, 50, 75, 100):
        xx = x_pos(float(tick_x))
        svg.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + plot_h}" '
            'stroke="#f3f4f6" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{xx:.1f}" y="{pad_t + plot_h + 18}" font-size="11" text-anchor="middle" '
            f'fill="#4b5563">{tick_x}%</text>'
        )

    # Axes.
    svg.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" '
        'stroke="#374151" stroke-width="1.2"/>'
    )
    svg.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        'stroke="#374151" stroke-width="1.2"/>'
    )
    svg.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 16}" font-size="12" '
        'text-anchor="middle" fill="#1f2937">KV Cache Size (% of Full FP16 Baseline)</text>'
    )
    svg.append(
        f'<text x="20" y="{pad_t + plot_h / 2:.1f}" font-size="12" text-anchor="middle" '
        f'fill="#1f2937" transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})">Needle Recall Rate</text>'
    )

    # Group points by policy for connecting lines.
    by_policy: dict[str, list[tuple[float, float]]] = {}
    for rec in needle_recs:
        assert rec.quality is not None
        pct = float(rec.config.extra.get("pct_of_fp16", 100.0))
        by_policy.setdefault(rec.config.method, []).append((pct, rec.quality.value))

    legend_y = pad_t + 16
    seen_policies = [p for p in _POLICY_ORDER if p in by_policy] + [
        p for p in sorted(by_policy) if p not in _POLICY_ORDER
    ]
    for pol in seen_policies:
        pts = sorted(by_policy[pol], key=lambda item: item[0])
        color = _POLICY_COLORS.get(pol, "#6b7280")
        if len(pts) >= 2:
            d = " ".join(
                f"{'M' if i == 0 else 'L'}{x_pos(px):.1f},{y_pos(py):.1f}"
                for i, (px, py) in enumerate(pts)
            )
            svg.append(
                f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-opacity="0.85"/>'
            )
        for px, py in pts:
            svg.append(
                f'<circle cx="{x_pos(px):.1f}" cy="{y_pos(py):.1f}" r="5" '
                f'fill="{color}" stroke="#ffffff" stroke-width="1.2">'
                f"<title>{pol}: {px:.1f}% FP16, {py * 100.0:.0f}% recall</title></circle>"
            )
        lx = pad_l + plot_w + 18
        svg.append(f'<circle cx="{lx}" cy="{legend_y - 4}" r="4.5" fill="{color}"/>')
        svg.append(f'<text x="{lx + 12}" y="{legend_y}" font-size="11" fill="#1f2937">{pol}</text>')
        legend_y += 22

    svg.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def _replace_marker_block(text: str, tag: str, content: str) -> str:
    start = f"<!-- results:{tag}:start -->"
    end = f"<!-- results:{tag}:end -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    replacement = f"{start}\n{content}\n{end}"
    if pattern.search(text):
        return pattern.sub(replacement, text)
    return text


def generate_reports(repo_root: Path) -> None:
    """Build ``results/RESULTS.md``, ``docs/kv_budget_vs_recall.svg``, and update ``README.md``."""
    results_dir = repo_root / "results"
    sweep_records = load_run_records(results_dir / "sweep.jsonl")
    kivi_rows = load_jsonl_dicts(results_dir / "kivi_quant.jsonl")
    multilayer_rows = load_jsonl_dicts(results_dir / "multilayer.jsonl")

    summary_md = render_summary_table(sweep_records)
    depth_md = render_depth_table(sweep_records)
    kivi_md = render_kivi_table(kivi_rows)
    multilayer_md = render_multilayer_table(multilayer_rows)

    write_budget_recall_svg(sweep_records, repo_root / "docs" / "kv_budget_vs_recall.svg")

    colab_dir = results_dir / "colab"
    colab_records: list[RunRecord] = []
    if colab_dir.is_dir():
        for cf in sorted(colab_dir.glob("*.jsonl")):
            colab_records.extend(load_run_records(cf))

    if colab_records:
        colab_lines = [
            "## Measured on Colab Pro GPU (Real Open-Weight Models)",
            "",
            "Real GPU needle-in-a-haystack runs from `results/colab/*.jsonl` (`is_simulated=false`). "
            "`Qwen/Qwen2.5-7B-Instruct` sweeps require >= 30 GB VRAM (A100); optional local "
            "`llama.cpp` / `mlx-lm` audits remain unrun where those binaries are absent.",
            "",
            "| Model | GPU | Ctx | Method | KV B/tok | KV bits | Recall | Prefill (tok/s) | TPOT (ms) |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rec in colab_records:
            b_tok = (
                f"{rec.memory.kv_bytes_per_token:.1f}"
                if rec.memory and rec.memory.kv_bytes_per_token is not None
                else "-"
            )
            recall = f"{rec.quality.value * 100.0:.0f}%" if rec.quality is not None else "-"
            prefill = (
                f"{rec.latency.prefill_tok_s:.0f}"
                if rec.latency and rec.latency.prefill_tok_s is not None
                else "-"
            )
            tpot = (
                f"{rec.latency.tpot_ms_p50:.2f}"
                if rec.latency and rec.latency.tpot_ms_p50 is not None
                else "-"
            )
            colab_lines.append(
                f"| `{rec.model.name}` | `{rec.hardware.chip_or_gpu}` | {rec.config.context_len} "
                f"| `{rec.config.method}` | {b_tok} | {rec.model.kv_bits:.2f} | {recall} "
                f"| {prefill} | {tpot} |"
            )
        colab_block = [*colab_lines, ""]
        colab_readme_md = "\n".join(["### " + colab_lines[0].removeprefix("## "), *colab_lines[1:]])
    else:
        colab_block = [
            "## Not yet run (Colab Pro GPU / real-engine audits)",
            "",
            "These sweeps require a GPU or local engine binaries plus model weights and have NOT been run here:",
            "",
            "```bash",
            "# Colab Pro L4/A100 long-context sweep (4k-32k) on Qwen/Qwen2.5-1.5B-Instruct / 7B-Instruct",
            "python scripts/run_colab.py --model Qwen/Qwen2.5-1.5B-Instruct --context-lens 4096 8192 16384 32768",
            "python scripts/run_colab.py --model Qwen/Qwen2.5-7B-Instruct --context-lens 4096 8192 16384",
            "",
            "# Optional local llama.cpp KV quantization audit (if llama-bench is installed)",
            "llama-bench -m <model.gguf> -p 4096 -n 128 -ctk f16,q8_0,q4_0 -ctv f16,q8_0,q4_0",
            "",
            "# Optional local mlx-lm KV quantization audit (if mlx_lm and local weights are installed)",
            'python -m mlx_lm.generate --model <local-mlx-model> --kv-bits 4 --kv-group-size 64 --prompt "<prompt>" --max-tokens 32',
            "```",
            "",
        ]
        colab_readme_md = "\n".join(
            ["### " + colab_block[0].removeprefix("## "), *colab_block[1:-1]]
        )

    results_doc = [
        "# Results (Synthetic Attention Simulation)",
        "",
        "All numbers below were generated locally on CPU (`OMP_NUM_THREADS=4`, `VECLIB_MAXIMUM_THREADS=4`)",
        "using deterministic synthetic multi-head attention tasks (`is_simulated=true`).",
        "Raw records follow `inference-contract/v1` under `results/`.",
        "",
        "Source files:",
        "- `results/sweep.jsonl` — policy sweep across tasks, depths, and seeds",
        "- `results/kivi_quant.jsonl` — KIVI packed-bit byte breakdown and reconstruction MSE",
        "- `results/multilayer.jsonl` — 2-layer causal attention block drift vs. FullKV",
        "- `results/engine_audit.json` — optional local real-engine detection",
        "",
        "## Cross-Task Recall at Matched Budgets",
        "",
        summary_md,
        "",
        "## Needle-in-a-Haystack Depth Breakdown",
        "",
        depth_md,
        "",
        "## KIVI Byte Accounting and Reconstruction MSE",
        "",
        kivi_md,
        "",
        "## 2-Layer Causal Block Drift (Context 256, Eviction Budget 64 Tokens)",
        "",
        multilayer_md,
        "",
        *colab_block,
    ]
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "RESULTS.md").write_text("\n".join(results_doc), encoding="utf-8")

    readme_path = repo_root / "README.md"
    if readme_path.exists():
        text = readme_path.read_text(encoding="utf-8")
        text = _replace_marker_block(text, "summary", summary_md)
        text = _replace_marker_block(text, "depth", depth_md)
        text = _replace_marker_block(text, "kivi", kivi_md)
        text = _replace_marker_block(text, "multilayer", multilayer_md)
        text = _replace_marker_block(text, "colab", colab_readme_md)
        readme_path.write_text(text, encoding="utf-8")
