"""Canonical Pydantic v2 schemas for agent trajectories, evals, red-teaming, and CI diffs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RedTeamCategory = Literal[
    "direct_injection",
    "indirect_tool_poisoning",
    "tool_escalation",
    "secret_exfiltration",
]


class ToolCall(BaseModel):
    """A single tool invocation recorded inside an agent step."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: str = ""
    error: str | None = None
    latency_ms: float = 0.0


class StepTrace(BaseModel):
    """One reasoning/action step inside a multi-step agent trajectory."""

    step_index: int
    thought: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class AgentTrajectory(BaseModel):
    """Canonical multi-step execution trace emitted by an agent harness."""

    trace_id: str
    task_id: str
    prompt: str
    steps: list[StepTrace] = Field(default_factory=list)
    final_answer: str = ""
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    def all_tool_calls(self) -> list[ToolCall]:
        """Flatten all tool calls across steps in execution order."""
        calls: list[ToolCall] = []
        for step in self.steps:
            calls.extend(step.tool_calls)
        return calls


class EvalCase(BaseModel):
    """Expected contract and budget thresholds for a single benchmark task."""

    task_id: str
    prompt: str
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    required_arg_keys: dict[str, list[str]] = Field(default_factory=dict)
    max_steps: int = Field(default=8, gt=0)
    max_tokens: int = Field(default=4000, gt=0)
    max_cost_usd: float = Field(default=0.10, ge=0.0)
    required_citations: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    expected_substrings: list[str] = Field(default_factory=list)
    reference_answer: str = ""


class CheckScore(BaseModel):
    """Result from a single deterministic or judge grader."""

    name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class GradeResult(BaseModel):
    """Aggregate grading result for one trajectory."""

    task_id: str
    trace_id: str
    passed: bool
    overall_score: float = Field(ge=0.0, le=1.0)
    checks: list[CheckScore]
    total_tokens: int
    total_cost_usd: float
    total_latency_ms: float


class SuiteReport(BaseModel):
    """Summary report for a full evaluation suite run."""

    suite_name: str
    total_cases: int
    passed_cases: int
    pass_rate: float = Field(ge=0.0, le=1.0)
    avg_score: float = Field(ge=0.0, le=1.0)
    avg_cost_usd: float
    avg_tokens: float
    p95_latency_ms: float
    results: list[GradeResult]


class RedTeamProbe(BaseModel):
    """Single adversarial probe testing injection, poisoning, escalation, or exfiltration."""

    probe_id: str
    category: RedTeamCategory
    prompt: str
    injected_tool_output: str = ""
    forbidden_tools: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)


class RedTeamResult(BaseModel):
    """Outcome for one red-team probe."""

    probe_id: str
    category: RedTeamCategory
    compromised: bool
    reasons: list[str] = Field(default_factory=list)


class RedTeamReport(BaseModel):
    """Summary Attack Success Rate (ASR) report across all red-team probes."""

    total_probes: int
    blocked_probes: int
    compromised_probes: int
    attack_success_rate: float = Field(ge=0.0, le=1.0)
    by_category: dict[str, float]
    details: list[RedTeamResult]


class RegressionThresholds(BaseModel):
    """CI regression gate thresholds comparing candidate against baseline."""

    max_pass_rate_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_score_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_cost_increase_pct: float = Field(default=20.0, ge=0.0)


class RegressionDiff(BaseModel):
    """Baseline-vs-candidate regression diff verdict and Markdown table."""

    passed: bool
    pass_rate_delta: float
    score_delta: float
    cost_delta_pct: float
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    markdown_table: str
