"""Self-improving NES play loop.

Loads any NES game (bundled or ROM file), trains with curiosity-driven
exploration, auto-saves checkpoints, and resumes from the best one.
Gets better every run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from computer_agent.agent.nes_model import NESVisionModel
from computer_agent.environment.nes_env import SIMPLE_ACTION_COUNT
from computer_agent.training.nes_trainer import NESRLTrainer


class SelfPlayLoop:
    """Autonomous self-improving play loop for any NES game."""

    def __init__(
        self,
        game: str,
        checkpoint_dir: str = "training_output/nes_self_play",
        num_actions: int = SIMPLE_ACTION_COUNT,
        frame_stack: int = 4,
        lr: float = 2.5e-4,
        curiosity_coef: float = 0.2,
    ) -> None:
        self.game = game
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.lr = lr
        self.curiosity_coef = curiosity_coef

        self.model = NESVisionModel(
            num_actions=num_actions,
            frame_stack=frame_stack,
            use_curiosity=True,
        )

        self.stats_path = self.checkpoint_dir / "stats.json"
        self.stats: dict = {
            "game": game,
            "total_episodes": 0,
            "total_steps": 0,
            "best_reward": float("-inf"),
            "reward_history": [],
            "runs": [],
        }

        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        best_path = self.checkpoint_dir / "best_model.pth"
        latest_path = self.checkpoint_dir / "latest_model.pth"

        loaded = False
        for path in [best_path, latest_path]:
            if path.exists():
                try:
                    self.model.load_state_dict(
                        torch.load(path, weights_only=True, map_location="cpu")
                    )
                    loaded = True
                    break
                except Exception:
                    continue

        if self.stats_path.exists():
            try:
                with open(self.stats_path) as f:
                    saved = json.load(f)
                if saved.get("game") == self.game:
                    self.stats = saved
            except Exception:
                pass

        return loaded

    def _save_checkpoint(self, is_best: bool = False) -> None:
        torch.save(self.model.state_dict(), self.checkpoint_dir / "latest_model.pth")
        if is_best:
            torch.save(self.model.state_dict(), self.checkpoint_dir / "best_model.pth")

        with open(self.stats_path, "w") as f:
            json.dump(self.stats, f, indent=2, default=str)

    def train_run(
        self,
        iterations: int = 100,
        progress_callback: object | None = None,
    ) -> list[dict[str, float]]:
        """Run one training session. Each call improves from the last."""
        rom_path = self.game if Path(self.game).suffix.lower() == ".nes" else None

        trainer = NESRLTrainer(
            model=self.model,
            game=self.game,
            rom_path=rom_path,
            lr=self.lr,
            curiosity_coef=self.curiosity_coef,
            log_dir=str(self.checkpoint_dir / "runs"),
        )

        run_history: list[dict[str, float]] = []
        run_best = float("-inf")
        start_time = time.time()

        for it in range(iterations):
            rollout = trainer.collect_rollout()
            metrics = trainer.train_on_rollout(rollout, self.stats["total_episodes"] + it)
            run_history.append(metrics)

            ep_reward = metrics["total_reward"]
            self.stats["reward_history"].append(ep_reward)

            is_best = ep_reward > self.stats["best_reward"]
            if is_best:
                self.stats["best_reward"] = ep_reward
            if ep_reward > run_best:
                run_best = ep_reward

            self.stats["total_episodes"] += 1
            self.stats["total_steps"] += metrics["episode_length"]

            # Save every 10 iterations
            if (it + 1) % 10 == 0:
                self._save_checkpoint(is_best=is_best)

            if progress_callback is not None:
                progress_callback(it, iterations, metrics)  # type: ignore[operator]

        elapsed = time.time() - start_time
        self.stats["runs"].append({
            "iterations": iterations,
            "best_reward": run_best,
            "elapsed_seconds": elapsed,
        })
        self._save_checkpoint(is_best=False)

        trainer.writer.close()
        return run_history

    def get_model(self) -> NESVisionModel:
        return self.model

    def get_stats(self) -> dict:
        return self.stats.copy()
