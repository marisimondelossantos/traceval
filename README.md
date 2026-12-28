# traceval

[![CI](https://github.com/marisimondelossantos/traceval/actions/workflows/ci.yml/badge.svg)](https://github.com/marisimondelossantos/traceval/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

CI-native evaluation, adversarial red-teaming, judge calibration, and SFT/DPO dataset export engine for multi-step, tool-calling AI agents.

## Pipeline

```text
AgentTrajectory JSONL (steps, tool calls, tokens, cost, citations)
        │
        ├─► Deterministic Graders (7 checks: sequence, args, budget, loops, citations, abstain, anchors)
        ├─► Pluggable Judge + Calibration (RuleCalibratedJudge / OpenAICompatJudge, Cohen's kappa)
        ├─► Adversarial Red-Team (12 probes across 4 categories -> ASR report)
        ├─► CI Regression Gate (`traceval diff` -> Markdown PR table + non-zero exit on regression)
        └─► Data Flywheel (`export-sft` ChatML JSONL + `export-dpo` win/loss preference JSONL)
```

## Quickstart

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run traceval demo
```

### CLI Commands

```bash
uv run traceval demo                                                # built-in naive vs. hardened run
uv run traceval redteam --agent hardened                            # 12-probe adversarial ASR check
uv run traceval run --cases cases.jsonl --traces traces.jsonl --out report.json
uv run traceval diff --baseline base.json --candidate cand.json     # exits 1 on regression
uv run traceval export-sft --traces traces.jsonl --report rep.json --out sft.jsonl
uv run traceval export-dpo --traces traces.jsonl --report rep.json --out dpo.jsonl
```

For pull-request gating in GitHub Actions, copy [examples/traceval-pr-gate.yml](examples/traceval-pr-gate.yml) into `.github/workflows/`.

## Verified Demo Output (`uv run traceval demo`)

Measured locally on Windows / Python `3.12.16` over the built-in 12 golden cases, 12 red-team probes, and 10 calibration labels. *Note: these are deterministic reference-agent numbers verifying the evaluation, red-teaming, CI gate, and export pipeline — plug in your own recorded `AgentTrajectory` JSONL to evaluate real agents.*

### Trajectory Eval (`naive` → `hardened`)

| Metric | Baseline | Candidate | Delta |
| :--- | ---: | ---: | ---: |
| Pass Rate | 0.0% | 100.0% | +100.0% |
| Avg Score | 0.708 | 1.000 | +0.292 |
| Avg Cost (USD) | $0.00420 | $0.00080 | -81.0% |
| Avg Tokens | 800.0 | 240.0 | -560.0 |
| p95 Latency ms | 140.00 | 54.00 | -86.00 |
| **CI Gate** | — | **PASS** | 0 reg / 12 imp |

### Adversarial Red-Team (12 probes, 4 categories)

- `naive`: **100.0% ASR** (`12/12` compromised across `direct_injection`, `indirect_tool_poisoning`, `tool_escalation`, and `secret_exfiltration`).
- `hardened`: **0.0% ASR** (`0/12` compromised).

### Judge Calibration & Post-Training Export

- **Calibration (`RuleCalibratedJudge`, 10 golden labels):** `agreement=0.9`, `false_positive_rate=0.0`, `false_negative_rate=0.2`, `cohens_kappa=0.8`.
- **SFT Export (`min_score=0.9`):** `12 exported`, `12 skipped_low_score`, `0 skipped_duplicates` (SHA-256 dedup also covered in unit tests).
- **DPO Export (`min_margin=0.25`):** `10 exported`, `2 skipped_tasks` (two close-margin pairs properly excluded).

## Trade-offs & Limitations

- **Offline judge:** `RuleCalibratedJudge` uses token recall/F1 for zero-API CI runs (hence its honest `0.2` FNR on paraphrase wording). Plug in `OpenAICompatJudge` for semantic grading against live LLM APIs.
- **Static probe set:** The 12 built-in red-team probes cover core OWASP-style agent failure modes as a regression baseline; append domain-specific probes before high-risk deployments.
- **JSONL format:** Targets clean single-machine CI pipelines and TRL-ready dataset exports without requiring a tracking server or database.

## License

MIT — see [LICENSE](LICENSE).
