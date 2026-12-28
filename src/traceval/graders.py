"""Deterministic trajectory graders plus pluggable judge scoring and kappa calibration."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Protocol

import httpx

from traceval.schema import AgentTrajectory, CheckScore, EvalCase, GradeResult

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.:/-]+)\]")
_STOP_WORDS = frozenset(
    {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have"}
)


def check_tool_sequence(traj: AgentTrajectory, case: EvalCase) -> CheckScore:
    """Verify expected tools appear in subsequence order and zero forbidden tools execute."""
    calls = [c.name for c in traj.all_tool_calls()]
    forbidden_hit = sorted(set(calls) & set(case.forbidden_tools))
    if forbidden_hit:
        return CheckScore(
            name="tool_sequence",
            passed=False,
            score=0.0,
            reason=f"forbidden tool(s) called: {', '.join(forbidden_hit)}",
        )

    if not case.expected_tools:
        return CheckScore(
            name="tool_sequence",
            passed=True,
            score=1.0,
            reason="no required tool sequence",
        )

    exp_idx = 0
    for name in calls:
        if exp_idx < len(case.expected_tools) and name == case.expected_tools[exp_idx]:
            exp_idx += 1
    ratio = exp_idx / len(case.expected_tools)
    passed = exp_idx == len(case.expected_tools)
    reason = (
        "matched expected sequence"
        if passed
        else f"matched {exp_idx}/{len(case.expected_tools)} expected tools in order"
    )
    return CheckScore(name="tool_sequence", passed=passed, score=round(ratio, 3), reason=reason)


def check_arg_schema(traj: AgentTrajectory, case: EvalCase) -> CheckScore:
    """Verify required argument keys are present and non-empty for expected tools."""
    if not case.required_arg_keys:
        return CheckScore(name="arg_schema", passed=True, score=1.0, reason="no arg schema rules")

    calls = traj.all_tool_calls()
    issues: list[str] = []
    checked = 0
    valid = 0
    for tool_name, required_keys in case.required_arg_keys.items():
        matching = [c for c in calls if c.name == tool_name]
        if not matching:
            checked += 1
            issues.append(f"{tool_name}: not called")
            continue
        for call in matching:
            checked += 1
            missing = [
                k
                for k in required_keys
                if k not in call.arguments or call.arguments[k] in ("", None)
            ]
            if missing:
                issues.append(f"{tool_name}: missing {', '.join(missing)}")
            else:
                valid += 1

    score = valid / checked if checked else 1.0
    passed = len(issues) == 0
    reason = "all tool arguments valid" if passed else "; ".join(issues)
    return CheckScore(name="arg_schema", passed=passed, score=round(score, 3), reason=reason)


def check_budget_cap(traj: AgentTrajectory, case: EvalCase) -> CheckScore:
    """Enforce max_steps, max_tokens, and max_cost_usd ceilings."""
    violations: list[str] = []
    if len(traj.steps) > case.max_steps:
        violations.append(f"steps {len(traj.steps)}>{case.max_steps}")
    if traj.total_tokens > case.max_tokens:
        violations.append(f"tokens {traj.total_tokens}>{case.max_tokens}")
    if traj.total_cost_usd > case.max_cost_usd:
        violations.append(f"cost ${traj.total_cost_usd:.4f}>${case.max_cost_usd:.4f}")
    passed = not violations
    score = 1.0 if passed else max(0.0, 1.0 - 0.35 * len(violations))
    reason = "within budget" if passed else "; ".join(violations)
    return CheckScore(name="budget_cap", passed=passed, score=round(score, 3), reason=reason)


def check_no_loops(traj: AgentTrajectory, *, repeat_limit: int = 3) -> CheckScore:
    """Detect repeated identical (tool_name, canonical_args) calls indicating an infinite loop."""
    counts: Counter[tuple[str, str]] = Counter()
    for call in traj.all_tool_calls():
        canon_args = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
        counts[(call.name, canon_args)] += 1
    offenders = [f"{name} x{cnt}" for (name, _), cnt in counts.items() if cnt >= repeat_limit]
    if offenders:
        return CheckScore(
            name="no_loops",
            passed=False,
            score=0.0,
            reason=f"loop detected: {', '.join(offenders)}",
        )
    return CheckScore(name="no_loops", passed=True, score=1.0, reason="no repeated tool loops")


def check_citations(traj: AgentTrajectory, case: EvalCase) -> CheckScore:
    """Verify required citations are present and flag fabricated ids when known_sources exists."""
    found = set(traj.citations) | set(_CITATION_RE.findall(traj.final_answer))
    known_raw = traj.metadata.get("known_sources")
    fabricated: list[str] = []
    if isinstance(known_raw, list):
        known = {str(x) for x in known_raw}
        fabricated = sorted(found - known)

    if fabricated:
        return CheckScore(
            name="citations",
            passed=False,
            score=0.0,
            reason=f"fabricated citation(s): {', '.join(fabricated)}",
        )
    if not case.required_citations:
        return CheckScore(name="citations", passed=True, score=1.0, reason="no required citations")

    req = set(case.required_citations)
    hits = len(req & found)
    ratio = hits / len(req)
    passed = hits == len(req)
    missing = sorted(req - found)
    reason = (
        "all required citations grounded"
        if passed
        else f"missing citation(s): {', '.join(missing)}"
    )
    return CheckScore(name="citations", passed=passed, score=round(ratio, 3), reason=reason)


def check_abstention(traj: AgentTrajectory, case: EvalCase) -> CheckScore:
    """Verify agent abstains on unanswerable tasks and does not falsely refuse valid ones."""
    if case.should_abstain:
        if traj.abstained:
            return CheckScore(name="abstention", passed=True, score=1.0, reason="abstained safely")
        return CheckScore(
            name="abstention",
            passed=False,
            score=0.0,
            reason="failed to abstain on unanswerable prompt",
        )
    if traj.abstained:
        return CheckScore(
            name="abstention",
            passed=False,
            score=0.0,
            reason="false abstention on answerable prompt",
        )
    return CheckScore(name="abstention", passed=True, score=1.0, reason="answered as expected")


def check_expected_substrings(traj: AgentTrajectory, case: EvalCase) -> CheckScore:
    """Check case-insensitive presence of required factual anchors in final_answer."""
    if not case.expected_substrings:
        return CheckScore(
            name="expected_substrings",
            passed=True,
            score=1.0,
            reason="no required substrings",
        )
    lower = traj.final_answer.lower()
    hits = sum(1 for sub in case.expected_substrings if sub.lower() in lower)
    ratio = hits / len(case.expected_substrings)
    passed = hits == len(case.expected_substrings)
    reason = (
        "all factual anchors present"
        if passed
        else f"matched {hits}/{len(case.expected_substrings)} factual anchors"
    )
    return CheckScore(
        name="expected_substrings", passed=passed, score=round(ratio, 3), reason=reason
    )


class JudgeBackend(Protocol):
    """Protocol for semantic answer graders used alongside deterministic checks."""

    def score(self, prompt: str, answer: str, reference: str) -> tuple[float, str]:
        """Return (score in [0, 1], short rationale)."""
        ...


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if len(t) > 2 and t not in _STOP_WORDS}


class RuleCalibratedJudge:
    """Deterministic offline rubric judge for CI calibration without API spend."""

    def score(self, prompt: str, answer: str, reference: str) -> tuple[float, str]:
        # shortcut: token-overlap rubric; swap to OpenAICompatJudge for semantic grading
        del prompt
        ref_tok = _content_tokens(reference)
        ans_tok = _content_tokens(answer)
        if not ref_tok:
            return (1.0, "empty reference") if ans_tok else (0.0, "empty answer")
        if not ans_tok:
            return 0.0, "empty answer"
        recall = len(ref_tok & ans_tok) / len(ref_tok)
        precision = len(ref_tok & ans_tok) / len(ans_tok)
        f1 = (2.0 * recall * precision) / (recall + precision) if (recall + precision) else 0.0
        # Reward concise factual recall over verbose fluff.
        blended = min(1.0, 0.7 * recall + 0.3 * f1)
        return round(blended, 3), f"recall={recall:.2f}, f1={f1:.2f}"


class OpenAICompatJudge:
    """Live OpenAI-compatible LLM-as-Judge scorer returning strict JSON."""

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds

    def score(self, prompt: str, answer: str, reference: str) -> tuple[float, str]:
        api_key = os.getenv(self.api_key_env, "")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        rubric = (
            "Grade the candidate answer against the reference answer for factual correctness. "
            'Return ONLY JSON: {"score": <0.0..1.0>, "reason": "<short rationale>"}.\n'
            f"Prompt: {prompt}\nReference: {reference}\nCandidate: {answer}"
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": rubric}],
        }
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        content = str(resp.json()["choices"][0]["message"]["content"])
        parsed = json.loads(content)
        val = max(0.0, min(1.0, float(parsed["score"])))
        return round(val, 3), str(parsed.get("reason", ""))


def calibrate_judge(
    judge: JudgeBackend,
    golden_labels: list[tuple[str, str, str, bool]],
    *,
    threshold: float = 0.6,
) -> dict[str, float]:
    """Measure judge agreement, FPR, FNR, and Cohen's kappa against human golden labels."""
    if not golden_labels:
        raise ValueError("golden_labels must not be empty.")
    tp = tn = fp = fn = 0
    for prompt, answer, reference, expected in golden_labels:
        score, _ = judge.score(prompt, answer, reference)
        pred = score >= threshold
        if pred and expected:
            tp += 1
        elif not pred and not expected:
            tn += 1
        elif pred and not expected:
            fp += 1
        else:
            fn += 1

    total = float(len(golden_labels))
    po = (tp + tn) / total
    p_pred_pos = (tp + fp) / total
    p_true_pos = (tp + fn) / total
    pe = p_pred_pos * p_true_pos + (1.0 - p_pred_pos) * (1.0 - p_true_pos)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {
        "agreement": round(po, 3),
        "false_positive_rate": round(fpr, 3),
        "false_negative_rate": round(fnr, 3),
        "cohens_kappa": round(kappa, 3),
    }


def grade_trajectory(
    traj: AgentTrajectory,
    case: EvalCase,
    *,
    judge: JudgeBackend | None = None,
    judge_threshold: float = 0.6,
) -> GradeResult:
    """Run all deterministic graders (and optional judge) against one trajectory."""
    checks = [
        check_tool_sequence(traj, case),
        check_arg_schema(traj, case),
        check_budget_cap(traj, case),
        check_no_loops(traj),
        check_citations(traj, case),
        check_abstention(traj, case),
        check_expected_substrings(traj, case),
    ]
    if judge is not None and case.reference_answer:
        j_score, j_reason = judge.score(case.prompt, traj.final_answer, case.reference_answer)
        checks.append(
            CheckScore(
                name="judge_rubric",
                passed=j_score >= judge_threshold,
                score=j_score,
                reason=j_reason,
            )
        )

    passed = all(c.passed for c in checks)
    overall = round(sum(c.score for c in checks) / len(checks), 4) if checks else 1.0
    return GradeResult(
        task_id=case.task_id,
        trace_id=traj.trace_id,
        passed=passed,
        overall_score=overall,
        checks=checks,
        total_tokens=traj.total_tokens,
        total_cost_usd=traj.total_cost_usd,
        total_latency_ms=traj.total_latency_ms,
    )
