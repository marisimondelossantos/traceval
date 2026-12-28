from __future__ import annotations

from traceval.runner import compare_reports, run_eval_suite
from traceval.samples import GOLDEN_CASES, hardened_agent, naive_agent
from traceval.schema import RegressionThresholds


def test_runner_and_regression_diff() -> None:
    naive = run_eval_suite(GOLDEN_CASES, naive_agent, suite_name="naive")
    hardened = run_eval_suite(GOLDEN_CASES, hardened_agent, suite_name="hardened")

    assert hardened.pass_rate == 1.0
    assert naive.pass_rate < 0.25

    upgrade = compare_reports(naive, hardened)
    assert upgrade.passed is True
    assert upgrade.pass_rate_delta > 0.7
    assert upgrade.cost_delta_pct < 0.0
    assert len(upgrade.improvements) >= 10
    assert "**PASS**" in upgrade.markdown_table

    regression = compare_reports(
        hardened,
        naive,
        thresholds=RegressionThresholds(max_pass_rate_drop=0.05, max_score_drop=0.05),
    )
    assert regression.passed is False
    assert len(regression.regressions) >= 10
    assert "**FAIL**" in regression.markdown_table
