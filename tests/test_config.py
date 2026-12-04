from computer_agent.config import AgentConfig, seed_everything, detect_hardware


def test_default_config():
    cfg = AgentConfig()
    assert cfg.seed == 42
    assert cfg.device == "cpu"
    assert cfg.safety_confirm_destructive is True
    assert cfg.max_steps_per_task == 500


def test_config_with_api_key():
    cfg = AgentConfig(gemini_api_key="test-key")
    assert cfg.gemini_api_key == "test-key"


def test_seed_everything():
    import torch
    import numpy as np
    import random

    seed_everything(123)
    a = torch.rand(3)
    r1 = random.random()
    n1 = np.random.rand()

    seed_everything(123)
    b = torch.rand(3)
    r2 = random.random()
    n2 = np.random.rand()

    assert torch.equal(a, b)
    assert r1 == r2
    assert n1 == n2


def test_detect_hardware():
    hw = detect_hardware()
    assert "cpu_count" in hw
    assert "ram_gb" in hw
    assert "gpu_available" in hw
    assert isinstance(hw["screen_resolution"], tuple)
    assert len(hw["screen_resolution"]) == 2
