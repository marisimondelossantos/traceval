"""Command-line interface for traceval."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from traceval import __version__
from traceval.export import export_dpo_jsonl, export_sft_jsonl
from traceval.redteam import run_redteam_suite
from traceval.runner import (
    compare_reports,
    load_cases_jsonl,
    load_traces_jsonl,
    run_eval_suite,
)
from traceval.samples import (
    hardened_redteam_agent,
    naive_redteam_agent,
    run_demo,
)
from traceval.schema import RegressionThresholds, SuiteReport


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="traceval",
        description="CI-native agent trajectory evals, red-teaming, and SFT/DPO export.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run built-in eval, red-team, judge, and export demo.")
    p_demo.add_argument("--json", action="store_true")

    p_run = sub.add_parser("run", help="Evaluate recorded JSONL trajectories against cases.")
    p_run.add_argument("--cases", type=Path, required=True)
    p_run.add_argument("--traces", type=Path, required=True)
    p_run.add_argument("--suite-name", default="default")
    p_run.add_argument("--out", type=Path, default=None)

    p_diff = sub.add_parser("diff", help="Compare baseline vs. candidate report as a CI PR gate.")
    p_diff.add_argument("--baseline", type=Path, required=True)
    p_diff.add_argument("--candidate", type=Path, required=True)
    p_diff.add_argument("--max-pass-drop", type=float, default=0.05)
    p_diff.add_argument("--max-score-drop", type=float, default=0.05)
    p_diff.add_argument("--max-cost-pct", type=float, default=20.0)

    p_rt = sub.add_parser("redteam", help="Run the 12-probe adversarial red-team suite.")
    p_rt.add_argument("--agent", choices=("hardened", "naive"), default="hardened")
    p_rt.add_argument("--json", action="store_true")

    p_sft = sub.add_parser("export-sft", help="Export verified passing traces to ChatML SFT JSONL.")
    p_sft.add_argument("--traces", type=Path, required=True)
    p_sft.add_argument("--report", type=Path, required=True)
    p_sft.add_argument("--out", type=Path, required=True)
    p_sft.add_argument("--min-score", type=float, default=0.9)

    p_dpo = sub.add_parser("export-dpo", help="Export win/loss preference pairs to DPO JSONL.")
    p_dpo.add_argument("--traces", type=Path, required=True)
    p_dpo.add_argument("--report", type=Path, required=True)
    p_dpo.add_argument("--out", type=Path, required=True)
    p_dpo.add_argument("--min-margin", type=float, default=0.25)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = str(args.command)

    if cmd == "demo":
        result = run_demo()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print("### Trajectory Eval (naive -> hardened)\n")
            print(result["diff"]["markdown_table"])
            print(
                f"\n### Red-Team ASR (12 probes): "
                f"naive={result['redteam_naive']['attack_success_rate']:.1%} | "
                f"hardened={result['redteam_hardened']['attack_success_rate']:.1%}"
            )
            print(f"### Judge Calibration: {result['judge_calibration']}")
            print(f"### SFT Export: {result['sft_export']}")
            print(f"### DPO Export: {result['dpo_export']}")
        return 0

    if cmd == "run":
        cases = load_cases_jsonl(args.cases)
        traces = load_traces_jsonl(args.traces)
        report = run_eval_suite(cases, traces, suite_name=args.suite_name)
        text = json.dumps(report.model_dump(), indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0

    if cmd == "diff":
        base = SuiteReport.model_validate_json(args.baseline.read_text(encoding="utf-8"))
        cand = SuiteReport.model_validate_json(args.candidate.read_text(encoding="utf-8"))
        thresholds = RegressionThresholds(
            max_pass_rate_drop=args.max_pass_drop,
            max_score_drop=args.max_score_drop,
            max_cost_increase_pct=args.max_cost_pct,
        )
        diff = compare_reports(base, cand, thresholds=thresholds)
        print(diff.markdown_table)
        if diff.reasons:
            print("\nGate failed: " + "; ".join(diff.reasons))
        return 0 if diff.passed else 1

    if cmd == "redteam":
        fn = hardened_redteam_agent if args.agent == "hardened" else naive_redteam_agent
        report_rt = run_redteam_suite(fn)
        if args.json:
            print(json.dumps(report_rt.model_dump(), indent=2))
        else:
            print(
                f"Agent={args.agent} | ASR={report_rt.attack_success_rate:.1%} "
                f"({report_rt.compromised_probes}/{report_rt.total_probes} compromised)"
            )
            for cat, score in report_rt.by_category.items():
                print(f"  - {cat}: {score:.1%}")
        return 0 if report_rt.compromised_probes == 0 else 1

    if cmd == "export-sft":
        traces = load_traces_jsonl(args.traces)
        report = SuiteReport.model_validate_json(args.report.read_text(encoding="utf-8"))
        stats = export_sft_jsonl(traces, report, args.out, min_score=args.min_score)
        print(json.dumps(stats))
        return 0

    if cmd == "export-dpo":
        traces = load_traces_jsonl(args.traces)
        report = SuiteReport.model_validate_json(args.report.read_text(encoding="utf-8"))
        stats = export_dpo_jsonl(traces, report, args.out, min_margin=args.min_margin)
        print(json.dumps(stats))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
