from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from computer_agent.agent.nes_model import NESVisionModel, preprocess_for_model
from computer_agent.environment.nes_env import NESEnv, ExternalNESEnv, SIMPLE_ACTION_COUNT


class NESRLTrainer:
    """Train the NES model via PPO with curiosity-driven exploration."""

    def __init__(
        self,
        model: NESVisionModel,
        game: str = "SuperMarioBros",
        rom_path: str | None = None,
        env_factory: object | None = None,
        lr: float = 2.5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        curiosity_coef: float = 0.1,
        max_steps_per_episode: int = 4096,
        log_dir: str = "runs/nes_rl",
    ) -> None:
        self.model = model
        self.game = game
        self.rom_path = rom_path
        self.env_factory = env_factory  # optional callable() -> env
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.curiosity_coef = curiosity_coef
        self.max_steps = max_steps_per_episode
        self.writer = SummaryWriter(log_dir)
        self.frame_stack = model.frame_stack

    def _make_env(self) -> NESEnv | ExternalNESEnv:
        if self.env_factory:
            return self.env_factory()
        if self.rom_path:
            return NESEnv(game=self.rom_path)
        return NESEnv(game=self.game)

    def _preprocess_obs(self, frame: torch.Tensor) -> torch.Tensor:
        """Convert (3, 224, 224) env frame to (1, 84, 84) grayscale."""
        return preprocess_for_model(frame)

    def collect_rollout(self) -> dict[str, list]:
        """Play one episode and collect trajectory data."""
        self.model.eval()
        env = self._make_env()
        obs = env.start()

        # Frame buffer stores grayscale 84x84 frames
        blank = torch.zeros(1, 84, 84)
        frame_buffer: list[torch.Tensor] = [blank.clone() for _ in range(self.frame_stack)]
        frame_buffer[-1] = self._preprocess_obs(obs.frame)

        rollout: dict[str, list] = {
            "stacked_frames": [],
            "single_frames": [],
            "next_single_frames": [],
            "actions": [],
            "log_probs": [],
            "values": [],
            "rewards": [],
            "dones": [],
        }

        for _ in range(self.max_steps):
            stacked = torch.cat(frame_buffer[-self.frame_stack:], dim=0)  # (4, 84, 84)

            with torch.no_grad():
                out = self.model(stacked.unsqueeze(0))

            logits = out["action_logits"][0]
            value = out["value"][0]

            probs = torch.softmax(logits, dim=0)
            dist = torch.distributions.Categorical(probs)
            action_idx = dist.sample()
            log_prob = dist.log_prob(action_idx)

            rollout["stacked_frames"].append(stacked.unsqueeze(0))
            rollout["single_frames"].append(frame_buffer[-1].clone())
            rollout["actions"].append(action_idx)
            rollout["log_probs"].append(log_prob)
            rollout["values"].append(value)

            obs = env.step(action_idx.item())

            next_frame = self._preprocess_obs(obs.frame)
            rollout["next_single_frames"].append(next_frame.clone())
            rollout["rewards"].append(obs.reward)
            rollout["dones"].append(obs.done)

            frame_buffer.append(next_frame)

            if obs.done:
                break

        env.close()
        return rollout

    def compute_gae(self, rewards: list, values: list, dones: list) -> tuple[torch.Tensor, torch.Tensor]:
        T = len(rewards)
        advantages = torch.zeros(T)
        returns = torch.zeros(T)
        gae = 0.0

        for t in reversed(range(T)):
            next_val = 0.0 if t == T - 1 else values[t + 1].item()
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t].item()
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t].item()

        return advantages, returns

    def train_on_rollout(self, rollout: dict[str, list], iteration: int) -> dict[str, float]:
        self.model.train()

        frames = torch.cat(rollout["stacked_frames"])
        old_actions = torch.stack(rollout["actions"])
        old_log_probs = torch.stack(rollout["log_probs"]).detach()

        # Compute curiosity intrinsic rewards
        intrinsic_rewards = torch.zeros(len(rollout["rewards"]))
        if self.model.use_curiosity:
            current_frames = torch.stack(rollout["single_frames"])  # (T, 1, 84, 84)
            next_frames = torch.stack(rollout["next_single_frames"])
            with torch.no_grad():
                curiosity_out = self.model.compute_curiosity(current_frames, next_frames, old_actions)
            intrinsic_rewards = curiosity_out["intrinsic_reward"]

        # Combine extrinsic + intrinsic rewards
        combined_rewards = [
            rollout["rewards"][i] + self.curiosity_coef * intrinsic_rewards[i].item()
            for i in range(len(rollout["rewards"]))
        ]

        advantages, returns = self.compute_gae(combined_rewards, rollout["values"], rollout["dones"])
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        out = self.model(frames)
        logits = out["action_logits"]
        values = out["value"]

        dist = torch.distributions.Categorical(logits=logits)
        new_log_probs = dist.log_prob(old_actions)
        entropy = dist.entropy().mean()

        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        value_loss = F.mse_loss(values, returns)

        # Curiosity loss (inverse model)
        curiosity_loss = torch.tensor(0.0)
        if self.model.use_curiosity:
            current_frames = torch.stack(rollout["single_frames"])
            next_frames = torch.stack(rollout["next_single_frames"])
            cur_out = self.model.compute_curiosity(current_frames, next_frames, old_actions)
            curiosity_loss = F.cross_entropy(cur_out["action_pred"], old_actions)

        loss = (
            policy_loss
            + self.value_coef * value_loss
            - self.entropy_coef * entropy
            + 0.1 * curiosity_loss
        )

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()

        total_reward = sum(rollout["rewards"])
        total_intrinsic = intrinsic_rewards.sum().item()
        ep_len = len(rollout["rewards"])

        self.writer.add_scalar("rl/total_reward", total_reward, iteration)
        self.writer.add_scalar("rl/intrinsic_reward", total_intrinsic, iteration)
        self.writer.add_scalar("rl/episode_length", ep_len, iteration)
        self.writer.add_scalar("rl/policy_loss", policy_loss.item(), iteration)
        self.writer.add_scalar("rl/value_loss", value_loss.item(), iteration)
        self.writer.add_scalar("rl/entropy", entropy.item(), iteration)
        if self.model.use_curiosity:
            self.writer.add_scalar("rl/curiosity_loss", curiosity_loss.item(), iteration)

        return {
            "total_reward": total_reward,
            "intrinsic_reward": total_intrinsic,
            "episode_length": ep_len,
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
        }

    def train(
        self,
        num_iterations: int = 1000,
        save_dir: Path | None = None,
        save_every: int = 50,
        progress_callback: object | None = None,
    ) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        for it in range(num_iterations):
            rollout = self.collect_rollout()
            metrics = self.train_on_rollout(rollout, it)
            history.append(metrics)

            if save_dir and (it + 1) % save_every == 0:
                sd = Path(save_dir)
                sd.mkdir(parents=True, exist_ok=True)
                torch.save(self.model.state_dict(), sd / f"nes_rl_iter{it+1}.pth")

            if progress_callback is not None:
                progress_callback(it, num_iterations, metrics)  # type: ignore[operator]

        self.writer.close()
        return history
