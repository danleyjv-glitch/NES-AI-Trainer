from __future__ import annotations

from computer_agent.agent.action_space import ActionType
from computer_agent.agent.loop import StepResult


def compute_metrics(step_results: list[StepResult]) -> dict[str, float]:
    action_count = len(step_results)
    action_types = set()
    powershell_count = 0
    destructive_blocked = 0

    for r in step_results:
        action_types.add(r.action.action_type)
        if r.action.action_type == ActionType.POWERSHELL:
            powershell_count += 1
            if not r.executed:
                destructive_blocked += 1

    timestamps = [r.observation.timestamp for r in step_results]
    if len(timestamps) >= 2:
        avg_step_time = (timestamps[-1] - timestamps[0]) / max(len(timestamps) - 1, 1)
    else:
        avg_step_time = 0.0

    return {
        "action_count": float(action_count),
        "unique_action_types": float(len(action_types)),
        "avg_step_time": avg_step_time,
        "powershell_commands_run": float(powershell_count),
        "destructive_commands_blocked": float(destructive_blocked),
    }
