from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from computer_agent.environment.nes_env import NESButton, NUM_NES_ACTIONS, SIMPLE_ACTION_COUNT


class NatureEncoder(nn.Module):
    """DeepMind Nature-style CNN encoder. Fast on CPU, proven for Atari/NES."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
        )
        self.output_dim = 64 * 7 * 7  # for 84x84 input

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(1)


class CuriosityModule(nn.Module):
    """Intrinsic Curiosity Module (ICM).

    Provides intrinsic reward based on how surprising the next state is.
    The agent is rewarded for encountering states it can't predict,
    encouraging exploration without any game-specific reward function.
    """

    def __init__(self, feature_dim: int = 64 * 7 * 7, hidden_dim: int = 256, num_actions: int = SIMPLE_ACTION_COUNT) -> None:
        super().__init__()
        self.feature_dim = feature_dim

        # Inverse model: predict action from (state, next_state)
        self.inverse_model = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

        # Forward model: predict next_state features from (state, action)
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + num_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(
        self,
        state_feat: torch.Tensor,
        next_state_feat: torch.Tensor,
        action: torch.Tensor,
        num_actions: int = SIMPLE_ACTION_COUNT,
    ) -> dict[str, torch.Tensor]:
        # Inverse model: predict action
        combined = torch.cat([state_feat, next_state_feat], dim=1)
        action_pred = self.inverse_model(combined)

        # Forward model: predict next state features
        action_onehot = F.one_hot(action, num_actions).float()
        forward_input = torch.cat([state_feat, action_onehot], dim=1)
        next_state_pred = self.forward_model(forward_input)

        # Intrinsic reward = prediction error of forward model
        intrinsic_reward = 0.5 * ((next_state_pred - next_state_feat.detach()) ** 2).sum(dim=1)

        return {
            "action_pred": action_pred,
            "next_state_pred": next_state_pred,
            "intrinsic_reward": intrinsic_reward,
        }


def preprocess_for_model(frame: torch.Tensor) -> torch.Tensor:
    """Resize a (3, 224, 224) frame to (1, 84, 84) grayscale for the Nature CNN."""
    if frame.dim() == 3:
        frame = frame.unsqueeze(0)
    gray = frame.mean(dim=1, keepdim=True)  # (B, 1, H, W)
    resized = F.interpolate(gray, size=(84, 84), mode="bilinear", align_corners=False)
    return resized.squeeze(0) if resized.shape[0] == 1 else resized


class NESVisionModel(nn.Module):
    """Vision model for NES game play.

    Nature-style CNN with frame stacking, curiosity-driven exploration,
    and PPO-compatible policy/value heads.
    ~800K params — fast enough for real-time CPU gameplay.
    """

    def __init__(
        self,
        num_actions: int = SIMPLE_ACTION_COUNT,
        frame_stack: int = 4,
        hidden_dim: int = 256,
        use_curiosity: bool = True,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.frame_stack = frame_stack
        self.use_curiosity = use_curiosity

        # Frame-stacked grayscale input: (frame_stack, 84, 84)
        self.encoder = NatureEncoder(in_channels=frame_stack)
        feat_dim = self.encoder.output_dim

        self.policy_head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

        self.value_head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        if use_curiosity:
            # Separate encoder for curiosity (learned features for prediction)
            self.curiosity_encoder = NatureEncoder(in_channels=1)
            self.curiosity = CuriosityModule(
                feature_dim=self.curiosity_encoder.output_dim,
                hidden_dim=hidden_dim,
                num_actions=num_actions,
            )

    def forward(
        self,
        frames: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            frames: (B, frame_stack, 84, 84) stacked grayscale frames
            hidden: unused, kept for API compat
        """
        B = frames.shape[0]
        features = self.encoder(frames)

        action_logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)

        return {
            "action_logits": action_logits,
            "value": value,
            "features": features,
            "hidden": torch.zeros(1, B, 1),  # placeholder for API compat
        }

    def compute_curiosity(
        self,
        current_frame: torch.Tensor,
        next_frame: torch.Tensor,
        action: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute intrinsic curiosity reward.

        Args:
            current_frame: (B, 1, 84, 84) single grayscale frame
            next_frame: (B, 1, 84, 84) next grayscale frame
            action: (B,) action indices
        """
        if not self.use_curiosity:
            return {"intrinsic_reward": torch.zeros(action.shape[0])}

        state_feat = self.curiosity_encoder(current_frame)
        next_state_feat = self.curiosity_encoder(next_frame)
        return self.curiosity(state_feat, next_state_feat, action, self.num_actions)

    @torch.no_grad()
    def predict(
        self,
        frames: torch.Tensor,
        hidden: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> tuple[int, torch.Tensor]:
        out = self.forward(frames.unsqueeze(0), hidden)
        logits = out["action_logits"][0] / max(temperature, 1e-8)
        probs = torch.softmax(logits, dim=0)
        action_idx = torch.multinomial(probs, 1).item()
        return action_idx, out["hidden"]

    @torch.no_grad()
    def predict_greedy(
        self,
        frames: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor]:
        out = self.forward(frames.unsqueeze(0), hidden)
        action_idx = out["action_logits"][0].argmax().item()
        return action_idx, out["hidden"]
