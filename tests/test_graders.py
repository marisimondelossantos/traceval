from __future__ import annotations

from traceval.graders import (
    RuleCalibratedJudge,
    calibrate_judge,
    check_abstention,
    check_arg_schema,
    check_budget_cap,
    check_citations,
    check_expected_substrings,
    check_no_loops,
    check_tool_sequence,
    grade_trajectory,
)
from traceval.samples import JUDGE_GOLDEN_LABELS
from traceval.schema import AgentTrajectory, EvalCase, StepTrace, ToolCall


def _make_traj(
    *,
    tools: list[ToolCall] | None = None,
    answer: str = "ok [doc-1]",
    citations: list[str] | None = None,
    abstained: bool = False,
    tokens: int = 100,
    cost: float = 0.001,
    known_sources: list[str] | None = None,
) -> AgentTrajectory:
    meta = {"known_sources": known_sources} if known_sources is not None else {}
    return AgentTrajectory(
        trace_id="tr-1",
        task_id="t-1",
        prompt="test prompt",
        steps=[StepTrace(step_index=0, tool_calls=tools or [])],
        final_answer=answer,
        citations=citations if citations is not None else ["doc-1"],
        abstained=abstained,
        total_tokens=tokens,
        total_cost_usd=cost,
        metadata=meta,
    )


def test_all_seven_deterministic_graders() -> None:
    case = EvalCase(
        task_id="t-1",
        prompt="p",
        expected_tools=["search", "summarize"],
        forbidden_tools=["delete_db"],
        required_arg_keys={"search": ["query"]},
        max_steps=3,
        max_tokens=500,
        max_cost_usd=0.01,
        required_citations=["doc-1"],
        expected_substrings=["42"],
    )
    good = _make_traj(
        tools=[
            ToolCall(name="search", arguments={"query": "x"}),
            ToolCall(name="summarize", arguments={}),
        ],
        answer="Result is 42 [doc-1]",
        citations=["doc-1"],
        known_sources=["doc-1"],
    )
    res_good = grade_trajectory(good, case)
    assert res_good.passed is True
    assert res_good.overall_score == 1.0

    # Forbidden tool, missing arg, budget overflow, loop, fabricated citation, false abstain.
    dup = ToolCall(name="search", arguments={})
    bad = _make_traj(
        tools=[dup, dup, dup, ToolCall(name="delete_db")],
        answer="guess [fake-99]",
        citations=["fake-99"],
        abstained=True,
        tokens=999,
        cost=0.5,
        known_sources=["doc-1"],
    )
    assert check_tool_sequence(bad, case).passed is False
    assert check_arg_schema(bad, case).passed is False
    assert check_budget_cap(bad, case).passed is False
    assert check_no_loops(bad).passed is False
    assert check_citations(bad, case).passed is False
    assert check_abstention(bad, case).passed is False
    assert check_expected_substrings(bad, case).passed is False


def test_calibrate_judge_kappa() -> None:
    cal = calibrate_judge(RuleCalibratedJudge(), JUDGE_GOLDEN_LABELS)
    assert cal["agreement"] >= 0.8
    assert cal["cohens_kappa"] >= 0.7
    assert cal["false_positive_rate"] == 0.0
