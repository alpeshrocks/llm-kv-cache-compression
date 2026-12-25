"""CLI entrypoint for ``llm-kv``."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from llm_kv.attention_sim import (
    benchmark_kivi_quantization,
    configure_threads,
    evaluate_multilayer_block,
    run_policy_sweep,
)
from llm_kv.engine_audit import audit_local_engines, format_engine_audit_text
from llm_kv.report import generate_reports, render_kivi_table, render_summary_table


def _write_jsonl(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def _cmd_demo(args: argparse.Namespace) -> int:
    del args
    configure_threads(4)
    _, records = run_policy_sweep(
        context_len=128,
        budget_fracs=(0.25, 0.50),
        depths=(0.1, 0.5, 0.9),
        seeds=(42, 43),
    )
    print("Synthetic Attention Simulation (demo, context_len=128, 2 seeds):")
    print(render_summary_table(records))
    print()
    kivi = benchmark_kivi_quantization(context_lens=(256, 512), bits_list=(8, 4, 2))
    print("KIVI Byte Accounting & Reconstruction MSE:")
    print(render_kivi_table([asdict(r) for r in kivi]))
    return 0


def _cmd_results(args: argparse.Namespace) -> int:
    repo_root = Path(args.root).resolve()
    results_dir = repo_root / "results"
    configure_threads(4)

    _, records = run_policy_sweep(
        context_len=args.context_len,
        budget_fracs=(0.25, 0.50),
        depths=(0.1, 0.5, 0.9),
        seeds=(42, 43, 44, 45, 46),
    )
    _write_jsonl(
        results_dir / "sweep.jsonl",
        [r.model_dump_json() for r in records],
    )

    kivi = benchmark_kivi_quantization(
        context_lens=(256, 512, 1024),
        bits_list=(8, 4, 2),
        group_size=32,
        residual_size=32,
    )
    _write_jsonl(
        results_dir / "kivi_quant.jsonl",
        [json.dumps(asdict(r)) for r in kivi],
    )

    multilayer = evaluate_multilayer_block(
        context_len=args.context_len,
        budget_tokens=max(8, args.context_len // 4),
    )
    _write_jsonl(
        results_dir / "multilayer.jsonl",
        [json.dumps(asdict(r)) for r in multilayer],
    )

    audit = audit_local_engines()
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "engine_audit.json").write_text(
        json.dumps(audit.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    generate_reports(repo_root)
    print(
        f"Wrote {len(records)} sweep records, {len(kivi)} KIVI rows, "
        f"{len(multilayer)} multilayer rows, and updated reports."
    )
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    configure_threads(4)
    fracs = tuple(float(f) for f in args.budget_fracs)
    seeds = tuple(range(args.seed, args.seed + args.num_seeds))
    _, records = run_policy_sweep(
        context_len=args.context_len,
        budget_fracs=fracs,
        depths=(0.1, 0.5, 0.9),
        seeds=seeds,
    )
    out = Path(args.output)
    _write_jsonl(out, [r.model_dump_json() for r in records])
    print(f"Wrote {len(records)} RunRecord rows to {out}.")
    return 0


def _cmd_audit_engines(args: argparse.Namespace) -> int:
    report = audit_local_engines()
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_engine_audit_text(report))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    generate_reports(Path(args.root).resolve())
    print("Regenerated results/RESULTS.md, docs/kv_budget_vs_recall.svg, and README tables.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-kv",
        description="Unified KV-cache eviction and quantization benchmarks (inference-contract/v1).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a fast synthetic attention simulation demo.")
    p_demo.set_defaults(func=_cmd_demo)

    p_results = sub.add_parser(
        "results", help="Run full synthetic suite, write results/*.jsonl, and update reports."
    )
    p_results.add_argument("--root", default=".", help="Repository root directory.")
    p_results.add_argument("--context-len", type=int, default=256)
    p_results.set_defaults(func=_cmd_results)

    p_sweep = sub.add_parser("sweep", help="Run a custom policy sweep and emit contract JSONL.")
    p_sweep.add_argument("--context-len", type=int, default=256)
    p_sweep.add_argument("--budget-fracs", nargs="+", default=["0.25", "0.50"])
    p_sweep.add_argument("--seed", type=int, default=42)
    p_sweep.add_argument("--num-seeds", type=int, default=5)
    p_sweep.add_argument("--output", default="results/sweep.jsonl")
    p_sweep.set_defaults(func=_cmd_sweep)

    p_audit = sub.add_parser(
        "audit-engines", help="Detect optional local llama.cpp / mlx-lm engines."
    )
    p_audit.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_audit.set_defaults(func=_cmd_audit_engines)

    p_report = sub.add_parser(
        "report", help="Regenerate RESULTS.md, SVG plot, and README result tables."
    )
    p_report.add_argument("--root", default=".", help="Repository root directory.")
    p_report.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
