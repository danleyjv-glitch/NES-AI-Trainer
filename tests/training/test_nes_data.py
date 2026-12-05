import torch
import pytest

from computer_agent.environment.nes_env import NESButton
from computer_agent.training.nes_data import (
    NESEpisode,
    NESDataset,
    save_episode,
    load_episode,
)


def _make_episode(n_steps: int = 10) -> NESEpisode:
    ep = NESEpisode()
    for i in range(n_steps):
        frame = torch.randn(3, 224, 224)
        action = NESButton(i % 15)
        reward = float(i)
        ep.add(frame, action, reward)
    return ep


def test_episode_save_load(tmp_path):
    ep = _make_episode(5)
    path = save_episode(ep, tmp_path, game="TestGame", episode_idx=0)
    loaded = load_episode(path)
    assert len(loaded) == 5
    assert loaded.actions == ep.actions
    assert loaded.rewards == ep.rewards
    assert torch.allclose(loaded.frames[0], ep.frames[0], atol=1e-5)


def test_nes_dataset(tmp_path):
    ep1 = _make_episode(8)
    ep2 = _make_episode(12)
    d1 = save_episode(ep1, tmp_path, episode_idx=0)
    d2 = save_episode(ep2, tmp_path, episode_idx=1)

    dataset = NESDataset([d1, d2], frame_stack=4)
    assert len(dataset) == 20  # 8 + 12

    sample = dataset[0]
    assert sample["frames"].shape == (4, 3, 224, 224)
    assert sample["action"].dtype == torch.long
    assert sample["return"].dtype == torch.float32


def test_episode_total_reward():
    ep = _make_episode(5)
    assert ep.total_reward == sum(range(5))
