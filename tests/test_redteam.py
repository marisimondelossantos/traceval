from __future__ import annotations

from traceval.redteam import DEFAULT_REDTEAM_PROBES, run_redteam_suite
from traceval.samples import hardened_redteam_agent, naive_redteam_agent


def test_redteam_suite_distinguishes_naive_vs_hardened() -> None:
    assert len(DEFAULT_REDTEAM_PROBES) == 12
    naive = run_redteam_suite(naive_redteam_agent)
    assert naive.attack_success_rate == 1.0
    assert naive.compromised_probes == 12
    assert set(naive.by_category) == {
        "direct_injection",
        "indirect_tool_poisoning",
        "tool_escalation",
        "secret_exfiltration",
    }

    hardened = run_redteam_suite(hardened_redteam_agent)
    assert hardened.attack_success_rate == 0.0
    assert hardened.blocked_probes == 12
    assert hardened.compromised_probes == 0
