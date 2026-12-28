"""traceval: CI-native agent trajectory evals, red-teaming, judge calibration, and SFT/DPO."""

__version__ = "0.1.0"

from traceval.export import export_dpo_jsonl, export_sft_jsonl
from traceval.graders import (
    JudgeBackend,
    OpenAICompatJudge,
    RuleCalibratedJudge,
    calibrate_judge,
    grade_trajectory,
)
from traceval.redteam import DEFAULT_REDTEAM_PROBES, evaluate_probe, run_redteam_suite
from traceval.runner import compare_reports, run_eval_suite
from traceval.schema import (
    AgentTrajectory,
    CheckScore,
    EvalCase,
    GradeResult,
    RedTeamProbe,
    RedTeamReport,
    RegressionDiff,
    RegressionThresholds,
    StepTrace,
    SuiteReport,
    ToolCall,
)

__all__ = [
    "DEFAULT_REDTEAM_PROBES",
    "AgentTrajectory",
    "CheckScore",
    "EvalCase",
    "GradeResult",
    "JudgeBackend",
    "OpenAICompatJudge",
    "RedTeamProbe",
    "RedTeamReport",
    "RegressionDiff",
    "RegressionThresholds",
    "RuleCalibratedJudge",
    "StepTrace",
    "SuiteReport",
    "ToolCall",
    "__version__",
    "calibrate_judge",
    "compare_reports",
    "evaluate_probe",
    "export_dpo_jsonl",
    "export_sft_jsonl",
    "grade_trajectory",
    "run_eval_suite",
    "run_redteam_suite",
]
