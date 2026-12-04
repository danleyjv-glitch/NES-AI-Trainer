import torch
from computer_agent.agent.model import VisionActionTransformer, Tokenizer


def test_model_forward_shape():
    model = VisionActionTransformer()
    batch = 2
    screenshot = torch.randn(batch, 3, 224, 224)
    task_tokens = torch.randint(0, 128, (batch, 32))
    history_tokens = torch.randint(0, 128, (batch, 64))
    out = model(screenshot, task_tokens, history_tokens)
    assert out["action_type_logits"].shape == (batch, 7)
    assert out["click_coords"].shape == (batch, 2)
    assert out["click_coords"].min() >= 0.0
    assert out["click_coords"].max() <= 1.0


def test_model_param_count():
    model = VisionActionTransformer()
    total = sum(p.numel() for p in model.parameters())
    assert 50_000_000 < total < 300_000_000


def test_model_predict():
    from computer_agent.environment.observation import Observation
    from computer_agent.agent.action_space import Action

    model = VisionActionTransformer()
    obs = Observation(
        screenshot=torch.randn(3, 224, 224),
        task_description="open notepad",
        action_history=[],
        step_number=0,
        timestamp=0.0,
    )
    action = model.predict(obs)
    assert isinstance(action, Action)


def test_tokenizer_roundtrip():
    tok = Tokenizer()
    text = "Get-Process | Select-Object Name"
    tokens = tok.encode(text)
    decoded = tok.decode(tokens)
    assert decoded == text


def test_tokenizer_handles_unknown():
    tok = Tokenizer()
    tokens = tok.encode("\U0001f389")
    decoded = tok.decode(tokens)
    assert isinstance(decoded, str)
