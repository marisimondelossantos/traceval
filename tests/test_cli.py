from __future__ import annotations

import json
from pathlib import Path

import pytest

import traceval
from traceval.cli import main
from traceval.runner import save_traces_jsonl
from traceval.samples import GOLDEN_CASES, hardened_agent, naive_agent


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
