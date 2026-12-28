from __future__ import annotations

import json
from pathlib import Path

from traceval.export import export_dpo_jsonl, export_sft_jsonl
from traceval.runner import run_eval_suite
from traceval.samples import GOLDEN_CASES, hardened_agent, naive_agent
from traceval.schema import SuiteReport


def test_sft_and_dpo_export_filter_and_deduplicate(tmp_path: Path) -> None:
    h_traces = [hardened_agent(c) for c in GOLDEN_CASES]
    n_traces = [naive_agent(c) for c in GOLDEN_CASES]
    # Duplicate one winning trace to confirm SHA-256 deduplication works.
    dup = h_traces[0].model_copy(update={"trace_id": "hardened-dup-0"})

    h_rep = run_eval_suite(GOLDEN_CASES, h_traces, suite_name="h")
    n_rep = run_eval_suite(GOLDEN_CASES, n_traces, suite_name="n")
    dup_grade = h_rep.results[0].model_copy(update={"trace_id": "hardened-dup-0"})

    all_traces = h_traces + [dup] + n_traces
    combined = SuiteReport(
        suite_name="combined",
        total_cases=len(all_traces),
        passed_cases=h_rep.passed_cases + 1 + n_rep.passed_cases,
        pass_rate=0.5,
        avg_score=0.7,
        avg_cost_usd=0.002,
        avg_tokens=500.0,
        p95_latency_ms=140.0,
        results=h_rep.results + [dup_grade] + n_rep.results,
    )

    sft_path = tmp_path / "sft.jsonl"
    sft_stats = export_sft_jsonl(all_traces, combined, sft_path, min_score=0.9)
    assert sft_stats["exported"] == len(GOLDEN_CASES)
    assert sft_stats["skipped_duplicates"] == 1
    assert sft_stats["skipped_low_score"] >= 10
    sft_rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines()]
    assert sft_rows[0]["messages"][0]["role"] == "user"
    assert sft_rows[0]["messages"][-1]["role"] == "assistant"

    dpo_path = tmp_path / "dpo.jsonl"
    dpo_stats = export_dpo_jsonl(all_traces, combined, dpo_path, min_margin=0.25)
    assert dpo_stats["exported"] >= 8
    assert dpo_stats["exported"] + dpo_stats["skipped_tasks"] == len(GOLDEN_CASES)
    dpo_rows = [json.loads(ln) for ln in dpo_path.read_text(encoding="utf-8").splitlines()]
    assert {"prompt", "chosen", "rejected", "metadata"} <= set(dpo_rows[0])
    assert all(r["metadata"]["margin"] >= 0.25 for r in dpo_rows)
