from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from computer_agent.environment.nes_env import (
    NESButton,
    NESEnv,
    NESObservation,
    NUM_NES_ACTIONS,
    SIMPLE_ACTION_COUNT,
    preprocess_nes_frame,
)


class NESEpisode:
    """One episode of NES gameplay: a sequence of (frame, action, reward)."""

    def __init__(self) -> None:
        self.frames: list[torch.Tensor] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []

    def add(self, frame: torch.Tensor, action: NESButton, reward: float) -> None:
        self.frames.append(frame)
        self.actions.append(int(action))
        self.rewards.append(reward)

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def total_reward(self) -> float:
        return sum(self.rewards)


def record_random_episodes(
    game: str,
    num_episodes: int = 10,
    max_steps: int = 2000,
) -> list[NESEpisode]:
    """Play random actions and record episodes for baseline data."""
    episodes: list[NESEpisode] = []

    for ep in range(num_episodes):
        env = NESEnv(game)
        obs = env.start()
        n_actions = env.action_space_size or SIMPLE_ACTION_COUNT
        episode = NESEpisode()
        for _ in range(max_steps):
            action_idx = torch.randint(0, n_actions, (1,)).item()
            episode.add(obs.frame, NESButton(min(action_idx, NUM_NES_ACTIONS - 1)), obs.reward)
            obs = env.step(action_idx)
            if obs.done:
                break
        episodes.append(episode)
        env.close()

    return episodes


def save_episode(episode: NESEpisode, save_dir: Path, game: str = "", episode_idx: int = 0) -> Path:
    """Save an episode to disk in a format compatible with the training pipeline."""
    ep_dir = Path(save_dir) / f"ep_{episode_idx:04d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    for i, (frame, action, reward) in enumerate(
        zip(episode.frames, episode.actions, episode.rewards)
    ):
        torch.save(frame, ep_dir / f"frame_{i:05d}.pt")
        with open(ep_dir / f"step_{i:05d}.json", "w") as f:
            json.dump({"action": action, "reward": reward}, f)

    metadata = {
        "game": game,
        "num_steps": len(episode),
        "total_reward": episode.total_reward,
        "timestamp": time.time(),
    }
    with open(ep_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return ep_dir


def load_episode(ep_dir: Path) -> NESEpisode:
    """Load an episode from disk."""
    ep_dir = Path(ep_dir)
    with open(ep_dir / "metadata.json") as f:
        metadata = json.load(f)

    episode = NESEpisode()
    for i in range(metadata["num_steps"]):
        frame = torch.load(ep_dir / f"frame_{i:05d}.pt", weights_only=True)
        with open(ep_dir / f"step_{i:05d}.json") as f:
            step = json.load(f)
        episode.frames.append(frame)
        episode.actions.append(step["action"])
        episode.rewards.append(step["reward"])

    return episode


class NESDataset(Dataset):
    """PyTorch dataset over saved NES episodes with frame stacking."""

    def __init__(
        self,
        episode_dirs: list[Path],
        frame_stack: int = 4,
        discount: float = 0.99,
    ) -> None:
        self.frame_stack = frame_stack
        self.discount = discount

        self._episodes: list[NESEpisode] = []
        self._index: list[tuple[int, int]] = []  # (episode_idx, step_idx)

        for ep_dir in episode_dirs:
            ep = load_episode(ep_dir)
            ep_idx = len(self._episodes)
            self._episodes.append(ep)
            for step in range(len(ep)):
                self._index.append((ep_idx, step))

        self._returns: list[list[float]] = []
        for ep in self._episodes:
            returns = self._compute_returns(ep.rewards)
            self._returns.append(returns)

    def _compute_returns(self, rewards: list[float]) -> list[float]:
        returns: list[float] = [0.0] * len(rewards)
        g = 0.0
        for t in reversed(range(len(rewards))):
            g = rewards[t] + self.discount * g
            returns[t] = g
        return returns

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, step = self._index[idx]
        ep = self._episodes[ep_idx]

        frames: list[torch.Tensor] = []
        for t in range(step - self.frame_stack + 1, step + 1):
            if t < 0:
                frames.append(torch.zeros(3, 224, 224))
            else:
                frames.append(ep.frames[t])
        stacked = torch.stack(frames)  # (T, 3, 224, 224)

        action = torch.tensor(ep.actions[step], dtype=torch.long)
        ret = torch.tensor(self._returns[ep_idx][step], dtype=torch.float32)

        return {
            "frames": stacked,
            "action": action,
            "return": ret,
        }
