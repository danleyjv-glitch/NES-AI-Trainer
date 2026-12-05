from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0

from computer_agent.environment.nes_env import NESButton, NUM_NES_ACTIONS, SIMPLE_ACTION_COUNT


class NESVisionModel(nn.Module):
    """Vision model for NES game play.

    Uses EfficientNet-B0 vision encoder with a 4-frame stack for temporal
    context and a simple discrete action head over NES button combos.
    ~5.4M params — fast enough for CPU inference during gameplay.
    """

    def __init__(
        self,
        num_actions: int = SIMPLE_ACTION_COUNT,
        frame_stack: int = 4,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.frame_stack = frame_stack

        backbone = efficientnet_b0(weights=None)
        self.vision = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.frame_proj = nn.Linear(1280, hidden_dim)

        self.temporal = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        frames: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            frames: (B, T, 3, 224, 224) stacked frames
            hidden: (1, B, hidden_dim) GRU hidden state, or None
        """
        B, T = frames.shape[:2]
        x = frames.view(B * T, 3, 224, 224)
        x = self.vision(x)
        x = self.pool(x).flatten(1)
        x = self.frame_proj(x)
        x = x.view(B, T, -1)

        if hidden is not None:
            out, h = self.temporal(x, hidden)
        else:
            out, h = self.temporal(x)

        last = out[:, -1, :]
        action_logits = self.action_head(last)
        value = self.value_head(last).squeeze(-1)

        return {
            "action_logits": action_logits,
            "value": value,
            "hidden": h,
        }

    @torch.no_grad()
    def predict(
        self,
        frames: torch.Tensor,
        hidden: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> tuple[NESButton, torch.Tensor]:
        out = self.forward(frames.unsqueeze(0), hidden)
        logits = out["action_logits"][0] / max(temperature, 1e-8)
        probs = torch.softmax(logits, dim=0)
        action_idx = torch.multinomial(probs, 1).item()
        return NESButton(action_idx), out["hidden"]

    @torch.no_grad()
    def predict_greedy(
        self,
        frames: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[NESButton, torch.Tensor]:
        out = self.forward(frames.unsqueeze(0), hidden)
        action_idx = out["action_logits"][0].argmax().item()
        return NESButton(action_idx), out["hidden"]
