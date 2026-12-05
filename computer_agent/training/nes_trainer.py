from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from computer_agent.agent.nes_model import NESVisionModel
from computer_agent.environment.nes_env import NESButton, NESEnv, NUM_NES_ACTIONS, SIMPLE_ACTION_COUNT
from computer_agent.training.nes_data import NESDataset, NESEpisode, save_episode


class NESSupervisedTrainer:
    """Train the NES model from recorded gameplay episodes."""

    def __init__(
        self,
        model: NESVisionModel,
        dataset: NESDataset,
        lr: float = 3e-4,
        batch_size: int = 32,
        log_dir: str = "runs/nes_supervised",
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.writer = SummaryWriter(log_dir)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in self.loader:
            frames = batch["frames"]
            actions = batch["action"]

            out = self.model(frames)
            loss = F.cross_entropy(out["action_logits"], actions)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        self.writer.add_scalar("supervised/loss", avg_loss, epoch)
        return avg_loss

    def train(
        self,
        epochs: int = 50,
        save_dir: Path | None = None,
        progress_callback: object | None = None,
    ) -> list[float]:
        losses: list[float] = []
        for epoch in range(epochs):
            loss = self.train_epoch(epoch)
            losses.append(loss)
            if save_dir and (epoch + 1) % 10 == 0:
                sd = Path(save_dir)
                sd.mkdir(parents=True, exist_ok=True)
                torch.save(self.model.state_dict(), sd / f"nes_model_ep{epoch+1}.pth")
            if progress_callback is not None:
                progress_callback(epoch, epochs, loss)  # type: ignore[operator]
        self.writer.close()
        return losses


class NESRLTrainer:
    """Train the NES model via PPO on live gameplay."""

    def __init__(
        self,
        model: NESVisionModel,
        game: str,
        state: str | None = None,
        lr: float = 2.5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_steps_per_episode: int = 4096,
        log_dir: str = "runs/nes_rl",
    ) -> None:
        self.model = model
        self.game = game
        self.state = state
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_steps = max_steps_per_episode
        self.writer = SummaryWriter(log_dir)
        self.frame_stack = model.frame_stack

    def collect_rollout(self) -> dict[str, list]:
        """Play one episode and collect trajectory data."""
        self.model.eval()
        env = NESEnv(self.game)
        obs = env.start()

        frame_buffer: list[torch.Tensor] = [torch.zeros(3, 224, 224)] * self.frame_stack
        frame_buffer[-1] = obs.frame

        rollout: dict[str, list] = {
            "frames": [],
            "actions": [],
            "log_probs": [],
            "values": [],
            "rewards": [],
            "dones": [],
        }

        hidden: torch.Tensor | None = None

        for _ in range(self.max_steps):
            stacked = torch.stack(frame_buffer[-self.frame_stack:])
            with torch.no_grad():
                out = self.model(stacked.unsqueeze(0), hidden)

            logits = out["action_logits"][0]
            value = out["value"][0]
            hidden = out["hidden"]

            probs = torch.softmax(logits, dim=0)
            dist = torch.distributions.Categorical(probs)
            action_idx = dist.sample()
            log_prob = dist.log_prob(action_idx)

            action_int = action_idx.item()
            rollout["frames"].append(stacked.unsqueeze(0))
            rollout["actions"].append(action_idx)
            rollout["log_probs"].append(log_prob)
            rollout["values"].append(value)

            obs = env.step(action_int)
            rollout["rewards"].append(obs.reward)
            rollout["dones"].append(obs.done)

            frame_buffer.append(obs.frame)

            if obs.done:
                break

        env.close()
        return rollout

    def compute_gae(self, rewards: list, values: list, dones: list) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation."""
        T = len(rewards)
        advantages = torch.zeros(T)
        returns = torch.zeros(T)
        gae = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                next_val = 0.0
            else:
                next_val = values[t + 1].item()

            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t].item()
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t].item()

        return advantages, returns

    def train_on_rollout(self, rollout: dict[str, list], iteration: int) -> dict[str, float]:
        """PPO update on collected rollout."""
        self.model.train()

        frames = torch.cat(rollout["frames"])
        old_actions = torch.stack(rollout["actions"])
        old_log_probs = torch.stack(rollout["log_probs"]).detach()
        old_values = torch.stack(rollout["values"]).detach()

        advantages, returns = self.compute_gae(
            rollout["rewards"], rollout["values"], rollout["dones"]
        )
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

        loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()

        total_reward = sum(rollout["rewards"])
        ep_len = len(rollout["rewards"])

        self.writer.add_scalar("rl/total_reward", total_reward, iteration)
        self.writer.add_scalar("rl/episode_length", ep_len, iteration)
        self.writer.add_scalar("rl/policy_loss", policy_loss.item(), iteration)
        self.writer.add_scalar("rl/value_loss", value_loss.item(), iteration)
        self.writer.add_scalar("rl/entropy", entropy.item(), iteration)

        return {
            "total_reward": total_reward,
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
