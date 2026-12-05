import torch
import pytest

from computer_agent.agent.nes_model import NESVisionModel
from computer_agent.environment.nes_env import NESButton, NUM_NES_ACTIONS, SIMPLE_ACTION_COUNT


def test_nes_model_forward_shape():
    model = NESVisionModel()
    model.eval()
    frames = torch.randn(2, 4, 3, 224, 224)
    with torch.no_grad():
        out = model(frames)
    assert out["action_logits"].shape == (2, SIMPLE_ACTION_COUNT)
    assert out["value"].shape == (2,)
    assert out["hidden"].shape[0] == 1
    assert out["hidden"].shape[1] == 2


def test_nes_model_predict():
    model = NESVisionModel()
    model.eval()
    frames = torch.randn(4, 3, 224, 224)
    action, hidden = model.predict(frames)
    assert isinstance(action, NESButton)
    assert hidden is not None


def test_nes_model_predict_greedy():
    model = NESVisionModel()
    model.eval()
    frames = torch.randn(4, 3, 224, 224)
    action, hidden = model.predict_greedy(frames)
    assert isinstance(action, NESButton)


def test_nes_model_param_count():
    model = NESVisionModel()
    total = sum(p.numel() for p in model.parameters())
    assert total > 4_000_000, f"Model too small: {total:,} params"
    assert total < 10_000_000, f"Model too large for CPU: {total:,} params"


def test_nes_model_save_load(tmp_path):
    model = NESVisionModel()
    model.eval()
    path = tmp_path / "nes.pth"
    torch.save(model.state_dict(), path)
    model2 = NESVisionModel()
    model2.load_state_dict(torch.load(path, weights_only=True))
    model2.eval()

    frames = torch.randn(1, 4, 3, 224, 224)
    with torch.no_grad():
        out1 = model(frames)
        out2 = model2(frames)
    assert torch.allclose(out1["action_logits"], out2["action_logits"], atol=1e-5)
