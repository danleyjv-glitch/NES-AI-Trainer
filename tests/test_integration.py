import torch
from unittest.mock import MagicMock, patch
from PIL import Image
from computer_agent.config import AgentConfig
from computer_agent.agent.loop import AgentLoop
from computer_agent.agent.action_space import Action, ActionType
from computer_agent.agent.model import VisionActionTransformer
from computer_agent.evaluation.metrics import compute_metrics
from computer_agent.environment.observation import Observation


@patch("computer_agent.agent.loop.build_observation")
def test_full_loop_with_mocked_desktop(mock_build):
    mock_build.return_value = Observation(
        screenshot=torch.zeros(3, 224, 224),
        task_description="test task",
        action_history=[],
        step_number=0,
        timestamp=0.0,
    )
    cfg = AgentConfig(max_steps_per_task=3)
    loop = AgentLoop(cfg)

    results = loop.run("test task")
    assert len(results) <= 3
    assert all(isinstance(r.action, Action) for r in results)

    metrics = compute_metrics(results)
    assert metrics["action_count"] == len(results)


def test_model_save_and_load(tmp_path):
    model = VisionActionTransformer()
    model.eval()
    path = tmp_path / "model.pth"
    torch.save(model.state_dict(), path)
    model2 = VisionActionTransformer()
    model2.load_state_dict(torch.load(path, weights_only=True))
    model2.eval()
    x = torch.randn(1, 3, 224, 224)
    t = torch.randint(0, 128, (1, 128))
    h = torch.randint(0, 128, (1, 64))
    with torch.no_grad():
        out1 = model(x, t, h)
        out2 = model2(x, t, h)
    assert torch.allclose(out1["action_type_logits"], out2["action_type_logits"], atol=1e-5)
