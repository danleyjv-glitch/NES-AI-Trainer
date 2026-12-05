from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Fix numpy 2.0 compat for old gym/nes-py
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_  # type: ignore[attr-defined]

try:
    from nes_py.wrappers import JoypadSpace
    import gym_super_mario_bros
    from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, RIGHT_ONLY, COMPLEX_MOVEMENT
    _HAS_NES = True
except ImportError:
    _HAS_NES = False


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

# Map our NESButton enum to gym-super-mario-bros SIMPLE_MOVEMENT indices
# SIMPLE_MOVEMENT = [NOOP, right, right+A, right+B, right+A+B, A, left]
_BUTTON_TO_SIMPLE: dict[NESButton, int] = {
    NESButton.NOOP: 0,
    NESButton.RIGHT: 1,
    NESButton.RIGHT_A: 2,
    NESButton.RIGHT_B: 3,
    NESButton.A: 5,
    NESButton.LEFT: 6,
}

SIMPLE_ACTION_COUNT = 7  # matches SIMPLE_MOVEMENT length


def nes_action_to_array(action: NESButton) -> np.ndarray:
    arr = np.zeros(9, dtype=np.int8)
    for btn_name in _NES_BUTTON_TO_MULTI[action]:
        arr[BUTTON_INDEX[btn_name]] = 1
    return arr


def nes_button_to_simple_idx(action: NESButton) -> int:
    return _BUTTON_TO_SIMPLE.get(action, 0)


@dataclass
class NESObservation:
    frame: torch.Tensor  # (3, 224, 224) float32 [0,1]
    reward: float
    done: bool
    info: dict


def preprocess_nes_frame(frame: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(frame.copy()).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0)
    tensor = F.interpolate(tensor, size=(224, 224), mode="bilinear", align_corners=False)
    return tensor.squeeze(0)


# Available game environments
AVAILABLE_GAMES: dict[str, str] = {
    "SuperMarioBros-1-1": "SuperMarioBros-1-1-v0",
    "SuperMarioBros-1-2": "SuperMarioBros-1-2-v0",
    "SuperMarioBros-1-3": "SuperMarioBros-1-3-v0",
    "SuperMarioBros-1-4": "SuperMarioBros-1-4-v0",
    "SuperMarioBros-2-1": "SuperMarioBros-2-1-v0",
    "SuperMarioBros": "SuperMarioBros-v0",
    "SuperMarioBros2": "SuperMarioBros2-v0",
    "SuperMarioBrosRandomLevels": "SuperMarioBrosRandomLevels-v0",
}


class NESEnv:
    """NES environment supporting both bundled Mario games and arbitrary ROM files."""

    def __init__(self, game: str = "SuperMarioBros", movement: str = "simple") -> None:
        if not _HAS_NES:
            raise ImportError(
                "nes-py and gym-super-mario-bros required: "
                "pip install nes-py gym-super-mario-bros"
            )
        self.game = game
        self.movement = movement
        self._env = None
        self._action_space_n: int = 0
        self._is_custom_rom = False

    # nes-py supports these mappers (NROM and a few others)
    SUPPORTED_MAPPERS = {0, 1, 2, 3, 4, 7, 9, 10, 11}

    @staticmethod
    def is_rom_file(path: str) -> bool:
        return Path(path).suffix.lower() == ".nes" and Path(path).exists()

    @staticmethod
    def get_rom_mapper(path: str) -> int | None:
        """Read the mapper number from an iNES ROM header."""
        try:
            with open(path, "rb") as f:
                header = f.read(16)
            if header[:4] != b"NES\x1a":
                return None
            mapper = (header[6] >> 4) | (header[7] & 0xF0)
            return mapper
        except Exception:
            return None

    @staticmethod
    def check_rom_compatibility(path: str) -> tuple[bool, str]:
        """Check if a ROM is valid and report mapper support.

        Returns (is_valid, message). A ROM with an unsupported mapper is
        still valid — it will use the external emulator bridge instead.
        """
        p = Path(path)
        if not p.exists():
            return False, f"ROM file not found: {path}"
        if p.suffix.lower() != ".nes":
            return False, "File must be a .nes ROM"

        mapper = NESEnv.get_rom_mapper(path)
        if mapper is None:
            return False, "Could not read ROM header (invalid iNES format)"
        if mapper not in NESEnv.SUPPORTED_MAPPERS:
            return True, (
                f"ROM uses mapper {mapper} (not natively supported by nes-py). "
                f"Will use external emulator bridge. "
                f"Set your emulator path in the NES Games tab."
            )
        return True, f"ROM OK (mapper {mapper}, native nes-py support)"

    def start(self) -> NESObservation:
        if self.is_rom_file(self.game):
            self._start_custom_rom()
        else:
            self._start_bundled_game()

        result = self._env.reset()
        obs = result[0] if isinstance(result, tuple) else result
        frame = preprocess_nes_frame(obs)
        return NESObservation(frame=frame, reward=0.0, done=False, info={})

    def _start_bundled_game(self) -> None:
        env_id = AVAILABLE_GAMES.get(self.game, self.game)
        env = gym_super_mario_bros.make(env_id, render_mode=None, apply_api_compatibility=True)

        if self.movement == "right_only":
            movements = RIGHT_ONLY
        elif self.movement == "complex":
            movements = COMPLEX_MOVEMENT
        else:
            movements = SIMPLE_MOVEMENT

        self._env = JoypadSpace(env, movements)
        self._action_space_n = self._env.action_space.n
        self._is_custom_rom = False

    def _start_custom_rom(self) -> None:
        from nes_py import NESEnv as NESPyEnv

        class _CustomROMEnv(NESPyEnv):
            def __init__(self, rom_path: str) -> None:
                super().__init__(rom_path)

            def _did_reset(self) -> None:
                pass

            def _did_step(self, done: bool) -> None:
                pass

            def _get_reward(self) -> float:
                return 0.0

            def _get_done(self) -> bool:
                return False

            def _get_info(self) -> dict:
                return {}

        raw_env = _CustomROMEnv(self.game)
        if self.movement == "right_only":
            movements = RIGHT_ONLY
        elif self.movement == "complex":
            movements = COMPLEX_MOVEMENT
        else:
            movements = SIMPLE_MOVEMENT

        self._env = JoypadSpace(raw_env, movements)
        self._action_space_n = self._env.action_space.n
        self._is_custom_rom = True

    def step(self, action: int | NESButton) -> NESObservation:
        assert self._env is not None, "Call start() first"
        if isinstance(action, NESButton):
            action_idx = nes_button_to_simple_idx(action)
        else:
            action_idx = int(action)
        action_idx = min(action_idx, self._action_space_n - 1)

        result = self._env.step(action_idx)
        obs, reward, done = result[0], float(result[1]), bool(result[2])
        info = result[3] if len(result) > 3 else {}
        if isinstance(info, tuple) and len(result) > 4:
            info = result[4] if isinstance(result[4], dict) else {}
            done = done or bool(result[3])

        frame = preprocess_nes_frame(obs)
        return NESObservation(
            frame=frame, reward=reward, done=done, info=info if isinstance(info, dict) else {}
        )

    def get_raw_frame(self) -> np.ndarray | None:
        """Return the current raw RGB frame (H, W, 3) uint8 for display."""
        if self._env is None:
            return None
        try:
            # Walk the full wrapper chain to find the actual nes-py env with .screen
            e = self._env
            while e is not None:
                if hasattr(e, "screen"):
                    return e.screen
                if hasattr(e, "env"):
                    e = e.env
                else:
                    break
        except Exception:
            pass
        return None

    @property
    def action_space_size(self) -> int:
        return self._action_space_n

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
        return list(AVAILABLE_GAMES.keys())


class ExternalNESEnv:
    """NES environment that uses an external emulator via screen capture.

    Supports ALL mappers because the real emulator handles hardware emulation.
    Same interface as NESEnv so the model/trainer can use either.
    """

    def __init__(
        self,
        rom_path: str,
        emulator_path: str,
        key_map: dict[str, str] | None = None,
        startup_delay: float = 3.0,
    ) -> None:
        from computer_agent.environment.emulator_bridge import EmulatorBridge, EmulatorConfig

        config = EmulatorConfig(
            emulator_path=emulator_path,
            rom_path=rom_path,
            startup_delay=startup_delay,
        )
        if key_map:
            config.key_map = key_map
        self._bridge = EmulatorBridge(config)
        self._last_frame: np.ndarray | None = None
        self._action_space_n = SIMPLE_ACTION_COUNT

    def start(self) -> NESObservation:
        raw = self._bridge.start()
        self._last_frame = raw
        frame = preprocess_nes_frame(raw)
        return NESObservation(frame=frame, reward=0.0, done=False, info={})

    def step(self, action: int | NESButton) -> NESObservation:
        if isinstance(action, NESButton):
            action_idx = nes_button_to_simple_idx(action)
        else:
            action_idx = int(action)

        raw = self._bridge.step(action_idx)
        self._last_frame = raw
        frame = preprocess_nes_frame(raw)

        # No extrinsic reward for external ROMs — curiosity drives exploration
        done = not self._bridge.is_running
        return NESObservation(frame=frame, reward=0.0, done=done, info={})

    def get_raw_frame(self) -> np.ndarray | None:
        return self._last_frame

    @property
    def action_space_size(self) -> int:
        return self._action_space_n

    def close(self) -> None:
        self._bridge.close()

    def __enter__(self) -> ExternalNESEnv:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
