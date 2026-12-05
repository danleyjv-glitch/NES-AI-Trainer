import torch
import pytest

from computer_agent.agent.nes_model import NESVisionModel, preprocess_for_model
from computer_agent.environment.nes_env import SIMPLE_ACTION_COUNT


def test_nes_model_forward_shape():
    model = NESVisionModel(use_curiosity=False)
    model.eval()
    # (B, frame_stack, 84, 84) grayscale
    frames = torch.randn(2, 4, 84, 84)
    with torch.no_grad():
        out = model(frames)
    assert out["action_logits"].shape == (2, SIMPLE_ACTION_COUNT)
    assert out["value"].shape == (2,)
    assert "features" in out


def test_nes_model_predict():
    model = NESVisionModel(use_curiosity=False)
    model.eval()
    frames = torch.randn(4, 84, 84)
    action, hidden = model.predict(frames)
    assert isinstance(action, int)
    assert 0 <= action < SIMPLE_ACTION_COUNT


def test_nes_model_predict_greedy():
    model = NESVisionModel(use_curiosity=False)
    model.eval()
    frames = torch.randn(4, 84, 84)
    action, hidden = model.predict_greedy(frames)
    assert isinstance(action, int)
    assert 0 <= action < SIMPLE_ACTION_COUNT


def test_nes_model_param_count():
    model = NESVisionModel(use_curiosity=False)
    total = sum(p.numel() for p in model.parameters())
    assert total > 500_000, f"Model too small: {total:,} params"
    assert total < 2_000_000, f"Model too large for CPU: {total:,} params"


def test_nes_model_with_curiosity_param_count():
    model = NESVisionModel(use_curiosity=True)
    total = sum(p.numel() for p in model.parameters())
    assert total > 1_000_000, f"Model too small: {total:,} params"
    assert total < 5_000_000, f"Model too large for CPU: {total:,} params"


def test_nes_model_save_load(tmp_path):
    model = NESVisionModel(use_curiosity=False)
    model.eval()
    path = tmp_path / "nes.pth"
    torch.save(model.state_dict(), path)
    model2 = NESVisionModel(use_curiosity=False)
    model2.load_state_dict(torch.load(path, weights_only=True))
    model2.eval()

    frames = torch.randn(1, 4, 84, 84)
    with torch.no_grad():
        out1 = model(frames)
        out2 = model2(frames)
    assert torch.allclose(out1["action_logits"], out2["action_logits"], atol=1e-5)


def test_preprocess_for_model():
    frame = torch.randn(3, 224, 224)
    result = preprocess_for_model(frame)
    assert result.shape == (1, 84, 84)


def test_curiosity_forward():
    model = NESVisionModel(use_curiosity=True)
    model.eval()
    current = torch.randn(2, 1, 84, 84)
    nxt = torch.randn(2, 1, 84, 84)
    actions = torch.tensor([0, 3])
    with torch.no_grad():
        result = model.compute_curiosity(current, nxt, actions)
    assert result["intrinsic_reward"].shape == (2,)


def test_curiosity_disabled():
    model = NESVisionModel(use_curiosity=False)
    actions = torch.tensor([0, 1])
    result = model.compute_curiosity(
        torch.randn(2, 1, 84, 84),
        torch.randn(2, 1, 84, 84),
        actions,
    )
    assert (result["intrinsic_reward"] == 0).all()
