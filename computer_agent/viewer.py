"""Live NES game viewer — watch the AI play in real-time via pygame."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import torch

try:
    import pygame

    _HAS_PYGAME = True
except ImportError:
    _HAS_PYGAME = False

from computer_agent.agent.nes_model import NESVisionModel, preprocess_for_model
from computer_agent.environment.nes_env import NESEnv, SIMPLE_ACTION_COUNT


class NESViewer:
    """Pygame window that shows the AI playing an NES game live."""

    WINDOW_WIDTH = 512
    WINDOW_HEIGHT = 480
    FPS = 30

    def __init__(
        self,
        model: NESVisionModel,
        game: str = "SuperMarioBros",
        scale: int = 2,
        greedy: bool = False,
        env_factory: object | None = None,
    ) -> None:
        if not _HAS_PYGAME:
            raise ImportError("pygame required: pip install pygame")
        self.model = model
        self.game = game
        self.scale = scale
        self.greedy = greedy
        self._env_factory = env_factory  # callable() -> env, or None to use NESEnv
        self._running = False
        self._thread: threading.Thread | None = None

        # Stats
        self.episode_count = 0
        self.total_reward = 0.0
        self.step_count = 0
        self.best_reward = float("-inf")

    def run(self) -> None:
        """Run the viewer in the current thread (blocking)."""
        self._running = True
        pygame.init()
        screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        pygame.display.set_caption(f"NES AI Viewer — {self.game}")
        clock = pygame.time.Clock()
        font = pygame.font.Font(None, 24)

        if self._env_factory:
            env = self._env_factory()
        else:
            env = NESEnv(self.game)
        obs = env.start()

        blank = torch.zeros(1, 84, 84)
        frame_buffer = [blank.clone() for _ in range(self.model.frame_stack)]
        frame_buffer[-1] = preprocess_for_model(obs.frame)

        self.model.eval()
        self.episode_count = 1
        self.total_reward = 0.0
        self.step_count = 0

        while self._running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._running = False
                    break
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self._running = False
                    break

            if not self._running:
                break

            # Get model action
            stacked = torch.cat(frame_buffer[-self.model.frame_stack:], dim=0)
            if self.greedy:
                action, _ = self.model.predict_greedy(stacked)
            else:
                action, _ = self.model.predict(stacked, temperature=0.5)

            obs = env.step(action)
            self.total_reward += obs.reward
            self.step_count += 1

            frame_buffer.append(preprocess_for_model(obs.frame))

            # Display raw frame
            raw = env.get_raw_frame()
            if raw is not None:
                # raw is (H, W, 3) uint8 — pygame wants (W, H) surface
                surface = pygame.surfarray.make_surface(np.transpose(raw, (1, 0, 2)))
                surface = pygame.transform.scale(surface, (self.WINDOW_WIDTH, self.WINDOW_HEIGHT - 40))
                screen.fill((0, 0, 0))
                screen.blit(surface, (0, 0))
            else:
                screen.fill((30, 30, 30))

            # HUD
            hud_y = self.WINDOW_HEIGHT - 36
            ep_text = font.render(f"Episode: {self.episode_count}", True, (255, 255, 255))
            rw_text = font.render(f"Reward: {self.total_reward:.0f}", True, (255, 255, 0))
            best_text = font.render(f"Best: {self.best_reward:.0f}", True, (0, 255, 0))
            step_text = font.render(f"Steps: {self.step_count}", True, (200, 200, 200))
            screen.blit(ep_text, (10, hud_y))
            screen.blit(rw_text, (160, hud_y))
            screen.blit(best_text, (320, hud_y))
            screen.blit(step_text, (430, hud_y))

            pygame.display.flip()
            clock.tick(self.FPS)

            if obs.done:
                if self.total_reward > self.best_reward:
                    self.best_reward = self.total_reward
                self.episode_count += 1
                self.total_reward = 0.0
                self.step_count = 0
                obs = env.start()
                frame_buffer = [blank.clone() for _ in range(self.model.frame_stack)]
                frame_buffer[-1] = preprocess_for_model(obs.frame)

        env.close()
        pygame.quit()

    def start_async(self) -> None:
        """Run the viewer in a background thread."""
        self._running = True
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class NESTrainAndWatch:
    """Train the model while watching it play — combines RL training with live display."""

    def __init__(
        self,
        model: NESVisionModel,
        game: str = "SuperMarioBros",
        lr: float = 2.5e-4,
        curiosity_coef: float = 0.1,
    ) -> None:
        self.model = model
        self.game = game
        self.lr = lr
        self.curiosity_coef = curiosity_coef
        self._running = False

    def run(self, num_iterations: int = 1000, save_dir: str | None = None) -> None:
        """Train and display simultaneously."""
        from computer_agent.training.nes_trainer import NESRLTrainer

        if not _HAS_PYGAME:
            raise ImportError("pygame required: pip install pygame")

        pygame.init()
        screen = pygame.display.set_mode((NESViewer.WINDOW_WIDTH, NESViewer.WINDOW_HEIGHT))
        pygame.display.set_caption(f"NES AI Training — {self.game}")
        clock = pygame.time.Clock()
        font = pygame.font.Font(None, 24)

        trainer = NESRLTrainer(
            model=self.model,
            game=self.game,
            lr=self.lr,
            curiosity_coef=self.curiosity_coef,
        )

        self._running = True
        best_reward = float("-inf")

        for iteration in range(num_iterations):
            if not self._running:
                break

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._running = False
                    break
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self._running = False
                    break

            if not self._running:
                break

            # Collect rollout (plays one episode)
            rollout = trainer.collect_rollout()

            # Display the last frame from the rollout
            screen.fill((20, 20, 40))
            info_lines = [
                f"Iteration: {iteration + 1}/{num_iterations}",
                f"Episode reward: {sum(rollout['rewards']):.0f}",
                f"Episode length: {len(rollout['rewards'])}",
                f"Best reward: {best_reward:.0f}",
            ]
            for i, line in enumerate(info_lines):
                text = font.render(line, True, (255, 255, 255))
                screen.blit(text, (20, 20 + i * 30))

            pygame.display.flip()
            clock.tick(10)

            # Train on rollout
            metrics = trainer.train_on_rollout(rollout, iteration)
            if metrics["total_reward"] > best_reward:
                best_reward = metrics["total_reward"]

            if save_dir and (iteration + 1) % 50 == 0:
                sd = Path(save_dir)
                sd.mkdir(parents=True, exist_ok=True)
                torch.save(self.model.state_dict(), sd / f"nes_rl_iter{iteration+1}.pth")

        trainer.writer.close()
        pygame.quit()

    def stop(self) -> None:
        self._running = False
