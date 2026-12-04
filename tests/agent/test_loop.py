from unittest.mock import MagicMock, patch
import torch
from computer_agent.agent.loop import AgentLoop, StepResult
from computer_agent.agent.action_space import Action, ActionType
from computer_agent.environment.observation import Observation
from computer_agent.config import AgentConfig


def _mock_obs() -> Observation:
    return Observation(
        screenshot=torch.zeros(3, 224, 224),
        task_description="test",
        action_history=[],
        step_number=0,
        timestamp=0.0,
    )


@patch("computer_agent.agent.loop.build_observation", return_value=_mock_obs())
def test_loop_stops_at_max_steps(mock_build):
    cfg = AgentConfig(max_steps_per_task=5)
    loop = AgentLoop(cfg)
    loop.model = MagicMock()
    loop.model.predict.return_value = Action(action_type=ActionType.WAIT)
    results = loop.run("test task")
    assert len(results) <= 5


@patch("computer_agent.agent.loop.build_observation", return_value=_mock_obs())
def test_loop_returns_step_results(mock_build):
    cfg = AgentConfig(max_steps_per_task=1)
    loop = AgentLoop(cfg)
    loop.model = MagicMock()
    loop.model.predict.return_value = Action(action_type=ActionType.WAIT)
    results = loop.run("test task")
    assert len(results) == 1
    assert isinstance(results[0], StepResult)


@patch("computer_agent.agent.loop.build_observation", return_value=_mock_obs())
def test_kill_switch_flag(mock_build):
    cfg = AgentConfig(max_steps_per_task=100)
    loop = AgentLoop(cfg)
    loop._killed = True
    loop.model = MagicMock()
    loop.model.predict.return_value = Action(action_type=ActionType.CLICK, x=0.5, y=0.5)
    results = loop.run("test task")
    assert len(results) == 0
