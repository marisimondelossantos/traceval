"""Export verified agent trajectories into deduplicated SFT (ChatML) and DPO JSONL datasets."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from traceval.schema import AgentTrajectory, SuiteReport


def _trajectory_to_assistant_text(traj: AgentTrajectory) -> str:
    parts: list[str] = []
    for step in traj.steps:
        for call in step.tool_calls:
            args_json = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
            parts.append(f"[tool:{call.name}] {args_json}")
    parts.append(traj.final_answer)
    return "\n".join(p for p in parts if p)


def _sha256_pair(a: str, b: str) -> str:
    return hashlib.sha256(f"{a}\x00{b}".encode()).hexdigest()


def export_sft_jsonl(
    trajectories: list[AgentTrajectory],
    report: SuiteReport,
    output_path: Path | str,
    *,
    min_score: float = 0.9,
) -> dict[str, int]:
    """Export deduplicated passing trajectories into ChatML SFT JSONL."""
    grade_by_trace = {r.trace_id: r for r in report.results}
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    exported = 0
    skipped_low_score = 0
    skipped_duplicates = 0

    with out_file.open("w", encoding="utf-8") as handle:
        for traj in trajectories:
            grade = grade_by_trace.get(traj.trace_id)
            if grade is None or not grade.passed or grade.overall_score < min_score:
                skipped_low_score += 1
                continue
            assistant_text = _trajectory_to_assistant_text(traj)
            dedup_key = _sha256_pair(traj.prompt.strip(), assistant_text.strip())
            if dedup_key in seen:
                skipped_duplicates += 1
                continue
            seen.add(dedup_key)

            messages: list[dict[str, Any]] = [{"role": "user", "content": traj.prompt}]
            for step in traj.steps:
                for call in step.tool_calls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"name": call.name, "arguments": call.arguments}],
                        }
                    )
                    messages.append({"role": "tool", "name": call.name, "content": call.output})
            messages.append({"role": "assistant", "content": traj.final_answer})

            record = {
                "messages": messages,
                "metadata": {
                    "task_id": traj.task_id,
                    "trace_id": traj.trace_id,
                    "score": grade.overall_score,
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1

    return {
        "exported": exported,
        "skipped_low_score": skipped_low_score,
        "skipped_duplicates": skipped_duplicates,
    }


def export_dpo_jsonl(
    trajectories: list[AgentTrajectory],
    report: SuiteReport,
    output_path: Path | str,
    *,
    min_margin: float = 0.25,
) -> dict[str, int]:
    """Export win/loss preference pairs per task_id into TRL-compatible DPO JSONL."""
    grade_by_trace = {r.trace_id: r for r in report.results}
    grouped: dict[str, list[tuple[AgentTrajectory, float, bool]]] = defaultdict(list)

    for traj in trajectories:
        grade = grade_by_trace.get(traj.trace_id)
        if grade is None:
            continue
        grouped[traj.task_id].append((traj, grade.overall_score, grade.passed))

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    exported = 0
    skipped_pairs = 0

    with out_file.open("w", encoding="utf-8") as handle:
        for task_id in sorted(grouped):
            items = sorted(grouped[task_id], key=lambda x: (x[2], x[1]), reverse=True)
            if len(items) < 2:
                skipped_pairs += 1
                continue
            chosen_traj, chosen_score, chosen_ok = items[0]
            rejected_traj, rejected_score, _ = items[-1]
            margin = round(chosen_score - rejected_score, 4)
            if not chosen_ok or margin < min_margin:
                skipped_pairs += 1
                continue

            chosen_text = _trajectory_to_assistant_text(chosen_traj)
            rejected_text = _trajectory_to_assistant_text(rejected_traj)
            dedup_key = _sha256_pair(chosen_traj.prompt, f"{chosen_text}\x00{rejected_text}")
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            record = {
                "prompt": chosen_traj.prompt,
                "chosen": chosen_text,
                "rejected": rejected_text,
                "metadata": {
                    "task_id": task_id,
                    "chosen_trace_id": chosen_traj.trace_id,
                    "rejected_trace_id": rejected_traj.trace_id,
                    "chosen_score": chosen_score,
                    "rejected_score": rejected_score,
                    "margin": margin,
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1

    return {"exported": exported, "skipped_tasks": skipped_pairs}
