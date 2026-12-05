"""Actor-critic over NES RAM (optionally plus pixels) and RND curiosity.

RAM is a far more compact view of the game than pixels: 2,048 bytes hold the
player position, enemies, timers and score directly, so a small MLP learns
from it much faster on CPU than a CNN learns from frames. Pixels can be added
for games where on-screen layout matters that RAM encodes awkwardly.

Two value heads (game reward / curiosity) follow Burda et al. 2018 (RND):
curiosity is non-episodic and uses a different discount.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from computer_agent.agent.nes_model import NatureEncoder
from computer_agent.environment.ram_env import RAM_SIZE


def _ortho(layer: nn.Module, gain: float = math.sqrt(2)) -> nn.Module:
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return layer


def ram_features(ram: torch.Tensor, prev_ram: torch.Tensor) -> torch.Tensor:
    """(B, 2048) uint8 x2 -> (B, 4096) float: value in [0,1] and signed change in [-1,1]."""
    cur = ram.float()
    delta = torch.remainder(cur - prev_ram.float() + 128.0, 256.0) - 128.0
    return torch.cat([cur / 255.0, delta / 128.0], dim=1)


@dataclass
class PolicyConfig:
    num_actions: int
    use_pixels: bool = False
    frame_stack: int = 4
    hidden: int = 512


class ActorCritic(nn.Module):
    def __init__(self, config: PolicyConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden
        self.ram_net = nn.Sequential(
            _ortho(nn.Linear(2 * RAM_SIZE, h)), nn.ReLU(),
            _ortho(nn.Linear(h, 256)), nn.ReLU(),
        )
        feat = 256
        self.pixel_net: nn.Module | None = None
        if config.use_pixels:
            enc = NatureEncoder(in_channels=config.frame_stack)
            for m in enc.modules():
                _ortho(m)
            self.pixel_net = nn.Sequential(enc, _ortho(nn.Linear(enc.output_dim, 256)), nn.ReLU())
            feat += 256
        self.trunk = nn.Sequential(_ortho(nn.Linear(feat, 256)), nn.ReLU())
        self.policy = _ortho(nn.Linear(256, config.num_actions), 0.01)
        self.value_ext = _ortho(nn.Linear(256, 1), 1.0)
        self.value_int = _ortho(nn.Linear(256, 1), 1.0)

    def forward(
        self, ram: torch.Tensor, prev_ram: torch.Tensor, frames: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.ram_net(ram_features(ram, prev_ram))
        if self.pixel_net is not None:
            if frames is None:
                raise ValueError("This policy was built with pixels; pass frames")
            z = torch.cat([z, self.pixel_net(frames.float() / 255.0)], dim=1)
        z = self.trunk(z)
        return self.policy(z), self.value_ext(z).squeeze(-1), self.value_int(z).squeeze(-1)

    @torch.no_grad()
    def act(
        self, ram: torch.Tensor, prev_ram: torch.Tensor, frames: torch.Tensor | None = None, greedy: bool = False
    ) -> torch.Tensor:
        logits, _, _ = self(ram, prev_ram, frames)
        if greedy:
            return logits.argmax(-1)
        return torch.distributions.Categorical(logits=logits).sample()

    def save(self, path: str, extra: dict | None = None) -> None:
        torch.save({"config": asdict(self.config), "state_dict": self.state_dict(), **(extra or {})}, path)

    @classmethod
    def load(cls, path: str) -> tuple[ActorCritic, dict]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(PolicyConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model, ckpt


class RunningMeanStd(nn.Module):
    """Streaming mean/variance (Chan et al. parallel update), stored as buffers."""

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float64))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    def update(self, x: torch.Tensor) -> None:
        x = x.double()
        batch_mean = x.mean(0)
        batch_var = x.var(0, unbiased=False)
        n = x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        m2 = self.var * self.count + batch_var * n + delta**2 * self.count * n / total
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + 1e-8)


class RND(nn.Module):
    """Random Network Distillation over the meaningful RAM bytes.

    Curiosity = how badly a trained predictor matches a fixed random network
    on this RAM state. Familiar states become predictable, new ones stay
    surprising. Clocks and churning bytes are masked out so they can't act as
    a "noisy TV".
    """

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.target = nn.Sequential(
            _ortho(nn.Linear(RAM_SIZE, 512)), nn.LeakyReLU(),
            _ortho(nn.Linear(512, out_dim)),
        )
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = nn.Sequential(
            _ortho(nn.Linear(RAM_SIZE, 512)), nn.ReLU(),
            _ortho(nn.Linear(512, 512)), nn.ReLU(),
            _ortho(nn.Linear(512, out_dim)),
        )
        self.obs_rms = RunningMeanStd((RAM_SIZE,))
        self.register_buffer("mask", torch.ones(RAM_SIZE))

    def set_mask(self, mask: torch.Tensor) -> None:
        self.mask.copy_(mask.float())

    def _normalize(self, ram: torch.Tensor) -> torch.Tensor:
        x = (ram.double() - self.obs_rms.mean) / self.obs_rms.std
        return (x.clamp(-5, 5) * self.mask).float()

    def update_obs_stats(self, ram: torch.Tensor) -> None:
        self.obs_rms.update(ram)

    def prediction_error(self, ram: torch.Tensor) -> torch.Tensor:
        x = self._normalize(ram)
        return (self.predictor(x) - self.target(x)).pow(2).mean(-1)

    @torch.no_grad()
    def intrinsic_reward(self, ram: torch.Tensor) -> torch.Tensor:
        return self.prediction_error(ram)

    def loss(self, ram: torch.Tensor) -> torch.Tensor:
        return self.prediction_error(ram).mean()


def entropy_and_logprob(logits: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(-1), log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
