import torch
from computer_agent.evaluation.metrics import compute_metrics
from computer_agent.evaluation.benchmarks import Benchmark, BUILTIN_BENCHMARKS
from computer_agent.agent.loop import StepResult
from computer_agent.agent.action_space import Action, ActionType
from computer_agent.environment.observation import Observation


def test_compute_metrics():
    results = [
        StepResult(
            observation=Observation(torch.zeros(3, 224, 224), "test", [], 0, 0.0),
            action=Action(action_type=ActionType.CLICK, x=0.5, y=0.5),
            executed=True,
            step=0,
        ),
        StepResult(
            observation=Observation(torch.zeros(3, 224, 224), "test", [], 1, 1.0),
            action=Action(action_type=ActionType.POWERSHELL, powershell_command="Get-Date"),
            executed=True,
            step=1,
        ),
    ]
    m = compute_metrics(results)
    assert m["action_count"] == 2
    assert m["powershell_commands_run"] == 1
    assert m["unique_action_types"] == 2


def test_builtin_benchmarks_exist():
    assert len(BUILTIN_BENCHMARKS) >= 3
    for b in BUILTIN_BENCHMARKS:
        assert isinstance(b, Benchmark)
        assert b.name
        assert b.task
        assert b.verification_command
