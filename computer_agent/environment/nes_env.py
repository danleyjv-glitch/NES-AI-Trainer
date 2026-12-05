from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import retro
except ImportError:
    retro = None  # type: ignore[assignment]


class NESButton(IntEnum):
    NOOP = 0
    A = 1
    B = 2
    START = 3
    SELECT = 4
    UP = 5
    DOWN = 6
    LEFT = 7
    RIGHT = 8
    RIGHT_A = 9
    RIGHT_B = 10
    LEFT_A = 11
    LEFT_B = 12
    DOWN_B = 13
    UP_A = 14


NUM_NES_ACTIONS = len(NESButton)

BUTTON_INDEX = {"B": 0, "SELECT": 2, "START": 3, "UP": 4, "DOWN": 5, "LEFT": 6, "RIGHT": 7, "A": 8}

_NES_BUTTON_TO_MULTI: dict[NESButton, list[str]] = {
    NESButton.NOOP: [],
    NESButton.A: ["A"],
    NESButton.B: ["B"],
    NESButton.START: ["START"],
    NESButton.SELECT: ["SELECT"],
    NESButton.UP: ["UP"],
    NESButton.DOWN: ["DOWN"],
    NESButton.LEFT: ["LEFT"],
    NESButton.RIGHT: ["RIGHT"],
    NESButton.RIGHT_A: ["RIGHT", "A"],
    NESButton.RIGHT_B: ["RIGHT", "B"],
    NESButton.LEFT_A: ["LEFT", "A"],
    NESButton.LEFT_B: ["LEFT", "B"],
    NESButton.DOWN_B: ["DOWN", "B"],
    NESButton.UP_A: ["UP", "A"],
}


def nes_action_to_array(action: NESButton) -> np.ndarray:
    arr = np.zeros(9, dtype=np.int8)
    for btn_name in _NES_BUTTON_TO_MULTI[action]:
        arr[BUTTON_INDEX[btn_name]] = 1
    return arr


@dataclass
class NESObservation:
    frame: torch.Tensor  # (3, 224, 224) float32 [0,1]
    reward: float
    done: bool
    info: dict


def preprocess_nes_frame(frame: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0)
    tensor = F.interpolate(tensor, size=(224, 224), mode="bilinear", align_corners=False)
    return tensor.squeeze(0)


class NESEnv:
    def __init__(self, game: str, state: str | None = None, render: bool = False) -> None:
        if retro is None:
            raise ImportError(
                "stable-retro is required: pip install stable-retro"
            )
        self.game = game
        self.state = state or retro.State.DEFAULT
        self.render_mode = render
        self._env: retro.RetroEnv | None = None

    def start(self) -> NESObservation:
        self._env = retro.make(
            game=self.game,
            state=self.state,
            use_restricted_actions=retro.Actions.ALL,
        )
        obs, info = self._env.reset()
        frame = preprocess_nes_frame(obs)
        return NESObservation(frame=frame, reward=0.0, done=False, info=info)

    def step(self, action: NESButton) -> NESObservation:
        assert self._env is not None, "Call start() first"
        arr = nes_action_to_array(action)
        obs, reward, terminated, truncated, info = self._env.step(arr)
        frame = preprocess_nes_frame(obs)
        done = terminated or truncated
        return NESObservation(
            frame=frame, reward=float(reward), done=done, info=info
        )

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def __enter__(self) -> NESEnv:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @staticmethod
    def list_games() -> list[str]:
        if retro is None:
            return []
        return sorted(retro.data.list_games())

    @staticmethod
    def list_states(game: str) -> list[str]:
        if retro is None:
            return []
        return sorted(retro.data.list_states(game))
