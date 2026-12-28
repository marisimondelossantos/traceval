"""Evaluation suite runner, JSONL I/O, and CI baseline-vs-candidate regression diffing."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable
from pathlib import Path

from traceval.graders import JudgeBackend, grade_trajectory
from traceval.schema import (
    AgentTrajectory,
    EvalCase,
    GradeResult,
    RegressionDiff,
    RegressionThresholds,
    SuiteReport,
)

AgentFn = Callable[[EvalCase], AgentTrajectory]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return round(ordered[idx], 2)


def run_eval_suite(
    cases: list[EvalCase],
    agent_or_traces: AgentFn | dict[str, AgentTrajectory] | list[AgentTrajectory],
    *,
    suite_name: str = "default",
    judge: JudgeBackend | None = None,
) -> SuiteReport:
    """Evaluate a list of golden cases against a callable agent or recorded trajectories."""
    trace_map: dict[str, AgentTrajectory] | None = None
    agent_fn: AgentFn | None = None
    if isinstance(agent_or_traces, dict):
        trace_map = agent_or_traces
    elif isinstance(agent_or_traces, list):
        trace_map = {t.task_id: t for t in agent_or_traces}
    else:
        agent_fn = agent_or_traces

    results: list[GradeResult] = []
    for case in cases:
        if trace_map is not None:
            if case.task_id not in trace_map:
                raise KeyError(f"Missing trajectory for task_id={case.task_id!r}.")
            traj = trace_map[case.task_id]
        else:
            assert agent_fn is not None
            traj = agent_fn(case)
        results.append(grade_trajectory(traj, case, judge=judge))

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    avg_score = statistics.mean(r.overall_score for r in results) if total else 0.0
    avg_cost = statistics.mean(r.total_cost_usd for r in results) if total else 0.0
    avg_tok = statistics.mean(r.total_tokens for r in results) if total else 0.0
    p95 = _percentile([r.total_latency_ms for r in results], 0.95)
    return SuiteReport(
        suite_name=suite_name,
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        avg_score=round(avg_score, 4),
        avg_cost_usd=round(avg_cost, 6),
        avg_tokens=round(avg_tok, 1),
        p95_latency_ms=p95,
        results=results,
    )


def compare_reports(
    baseline: SuiteReport,
    candidate: SuiteReport,
    *,
    thresholds: RegressionThresholds | None = None,
) -> RegressionDiff:
    """Compare candidate against baseline and return a CI pass/fail regression verdict."""
    cfg = thresholds or RegressionThresholds()
    pass_delta = round(candidate.pass_rate - baseline.pass_rate, 4)
    score_delta = round(candidate.avg_score - baseline.avg_score, 4)
    if baseline.avg_cost_usd > 0.0:
        cost_delta_pct = round(
            ((candidate.avg_cost_usd - baseline.avg_cost_usd) / baseline.avg_cost_usd) * 100.0,
            2,
        )
    else:
        cost_delta_pct = 0.0

    base_map = {r.task_id: r for r in baseline.results}
    cand_map = {r.task_id: r for r in candidate.results}
    regressions = sorted(
        tid
        for tid in base_map
        if tid in cand_map and base_map[tid].passed and not cand_map[tid].passed
    )
    improvements = sorted(
        tid
        for tid in base_map
        if tid in cand_map and not base_map[tid].passed and cand_map[tid].passed
    )

    reasons: list[str] = []
    if pass_delta < -cfg.max_pass_rate_drop:
        reasons.append(f"pass_rate dropped {pass_delta:+.2%} (limit -{cfg.max_pass_rate_drop:.2%})")
    if score_delta < -cfg.max_score_drop:
        reasons.append(f"avg_score dropped {score_delta:+.4f} (limit -{cfg.max_score_drop:.4f})")
    if cost_delta_pct > cfg.max_cost_increase_pct:
        reasons.append(
            f"avg_cost increased {cost_delta_pct:+.1f}% (limit +{cfg.max_cost_increase_pct:.1f}%)"
        )

    passed = not reasons
    verdict = "PASS" if passed else "FAIL"
    table = "\n".join(
        [
            "| Metric | Baseline | Candidate | Delta |",
            "| :--- | ---: | ---: | ---: |",
            (
                f"| Pass Rate | {baseline.pass_rate:.1%} | "
                f"{candidate.pass_rate:.1%} | {pass_delta:+.1%} |"
            ),
            (
                f"| Avg Score | {baseline.avg_score:.3f} | "
                f"{candidate.avg_score:.3f} | {score_delta:+.3f} |"
            ),
            (
                f"| Avg Cost (USD) | ${baseline.avg_cost_usd:.5f} | "
                f"${candidate.avg_cost_usd:.5f} | {cost_delta_pct:+.1f}% |"
            ),
            f"| Avg Tokens | {baseline.avg_tokens:.1f} | {candidate.avg_tokens:.1f} | "
            f"{candidate.avg_tokens - baseline.avg_tokens:+.1f} |",
            f"| p95 Latency ms | {baseline.p95_latency_ms:.2f} | {candidate.p95_latency_ms:.2f} | "
            f"{candidate.p95_latency_ms - baseline.p95_latency_ms:+.2f} |",
            (
                f"| **CI Gate** | — | **{verdict}** | "
                f"{len(regressions)} reg / {len(improvements)} imp |"
            ),
        ]
    )
    return RegressionDiff(
        passed=passed,
        pass_rate_delta=pass_delta,
        score_delta=score_delta,
        cost_delta_pct=cost_delta_pct,
        regressions=regressions,
        improvements=improvements,
        reasons=reasons,
        markdown_table=table,
    )


def load_cases_jsonl(path: Path) -> list[EvalCase]:
    """Load EvalCase records from a JSONL file."""
    return [
        EvalCase.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_traces_jsonl(path: Path) -> list[AgentTrajectory]:
    """Load AgentTrajectory records from a JSONL file."""
    return [
        AgentTrajectory.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_traces_jsonl(trajectories: list[AgentTrajectory], path: Path) -> None:
    """Write AgentTrajectory records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for traj in trajectories:
            handle.write(json.dumps(traj.model_dump(), ensure_ascii=False) + "\n")
