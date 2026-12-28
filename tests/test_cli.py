from __future__ import annotations

import json
from pathlib import Path

import pytest

import traceval
from traceval.cli import main
from traceval.runner import run_eval_suite, save_traces_jsonl
from traceval.samples import GOLDEN_CASES, hardened_agent, naive_agent
from traceval.schema import SuiteReport


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert traceval.__version__ == "0.1.0"
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "traceval 0.1.0" in capsys.readouterr().out


def test_cli_demo_redteam_run_diff_and_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["demo", "--json"]) == 0
    demo = json.loads(capsys.readouterr().out)
    assert demo["eval_hardened"]["pass_rate"] == 1.0
    assert demo["redteam_hardened"]["attack_success_rate"] == 0.0
    assert demo["judge_calibration"]["cohens_kappa"] >= 0.7

    assert main(["redteam", "--agent", "hardened", "--json"]) == 0
    capsys.readouterr()
    assert main(["redteam", "--agent", "naive", "--json"]) == 1
    capsys.readouterr()

    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        "\n".join(json.dumps(c.model_dump()) for c in GOLDEN_CASES) + "\n", encoding="utf-8"
    )
    h_traces = tmp_path / "hardened.jsonl"
    n_traces = tmp_path / "naive.jsonl"
    save_traces_jsonl([hardened_agent(c) for c in GOLDEN_CASES], h_traces)
    save_traces_jsonl([naive_agent(c) for c in GOLDEN_CASES], n_traces)

    h_rep = tmp_path / "hardened_report.json"
    n_rep = tmp_path / "naive_report.json"
    assert (
        main(["run", "--cases", str(cases_path), "--traces", str(h_traces), "--out", str(h_rep)])
        == 0
    )
    assert (
        main(["run", "--cases", str(cases_path), "--traces", str(n_traces), "--out", str(n_rep)])
        == 0
    )

    assert main(["diff", "--baseline", str(n_rep), "--candidate", str(h_rep)]) == 0
    capsys.readouterr()
    assert main(["diff", "--baseline", str(h_rep), "--candidate", str(n_rep)]) == 1
    capsys.readouterr()

    sft_out = tmp_path / "sft.jsonl"
    assert (
        main(
            [
                "export-sft",
                "--traces",
                str(h_traces),
                "--report",
                str(h_rep),
                "--out",
                str(sft_out),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["exported"] == len(GOLDEN_CASES)


def test_cli_plain_text_outputs_and_export_dpo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["demo"]) == 0
    demo_out = capsys.readouterr().out
    assert "### Trajectory Eval" in demo_out
    assert "### Red-Team ASR" in demo_out
    assert "### Judge Calibration" in demo_out

    assert main(["redteam", "--agent", "hardened"]) == 0
    rt_out = capsys.readouterr().out
    assert "Agent=hardened" in rt_out

    h_traces = [hardened_agent(c) for c in GOLDEN_CASES]
    n_traces = [naive_agent(c) for c in GOLDEN_CASES]
    h_rep = run_eval_suite(GOLDEN_CASES, h_traces, suite_name="h")
    n_rep = run_eval_suite(GOLDEN_CASES, n_traces, suite_name="n")

    all_traces = h_traces + n_traces
    combined = SuiteReport(
        suite_name="combined",
        total_cases=len(all_traces),
        passed_cases=h_rep.passed_cases + n_rep.passed_cases,
        pass_rate=0.5,
        avg_score=0.7,
        avg_cost_usd=0.002,
        avg_tokens=500.0,
        p95_latency_ms=140.0,
        results=h_rep.results + n_rep.results,
    )

    traces_path = tmp_path / "combined.jsonl"
    report_path = tmp_path / "combined_report.json"
    dpo_out = tmp_path / "dpo.jsonl"
    save_traces_jsonl(all_traces, traces_path)
    report_path.write_text(json.dumps(combined.model_dump()), encoding="utf-8")

    assert (
        main(
            [
                "export-dpo",
                "--traces",
                str(traces_path),
                "--report",
                str(report_path),
                "--out",
                str(dpo_out),
            ]
        )
        == 0
    )
    stats = json.loads(capsys.readouterr().out)
    assert stats["exported"] >= 8
    rows = [json.loads(ln) for ln in dpo_out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == stats["exported"]
