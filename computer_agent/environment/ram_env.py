"""RAM-exposing NES environment built directly on the nes-py emulator core.

Works with any ROM whose mapper nes-py emulates (0-3). Exposes the full 2KB of
work RAM every step, uses DeepMind-style preprocessing (frame-skip with
max-pooling over the last two frames, 84x84 grayscale, sticky actions), and
supports a power-on boot sequence + save state so every episode starts from
the same point in the game.

This module deliberately avoids importing torch so subprocess workers start
quickly.
"""

from __future__ import annotations

import random
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if not hasattr(np, "bool8"):
    np.bool8 = np.bool_  # type: ignore[attr-defined]

RAM_SIZE = 0x800
NATIVE_MAPPERS = frozenset({0, 1, 2, 3})

BUTTON_BITS: dict[str, int] = {
    "A": 0x01,
    "B": 0x02,
    "SELECT": 0x04,
    "START": 0x08,
    "UP": 0x10,
    "DOWN": 0x20,
    "LEFT": 0x40,
    "RIGHT": 0x80,
}
MENU_BUTTONS = BUTTON_BITS["START"] | BUTTON_BITS["SELECT"]


def buttons_to_byte(names: Iterable[str]) -> int:
    value = 0
    for name in names:
        value |= BUTTON_BITS[name.upper()]
    return value


def byte_to_buttons(value: int) -> list[str]:
    return [name for name, bit in BUTTON_BITS.items() if value & bit]


def _candidate_actions() -> list[int]:
    combos: list[list[str]] = [[]]
    combos += [[d] for d in ("UP", "DOWN", "LEFT", "RIGHT")]
    combos += [["A"], ["B"], ["A", "B"]]
    for d in ("UP", "DOWN", "LEFT", "RIGHT"):
        combos += [[d, "A"], [d, "B"], [d, "A", "B"]]
    combos += [["START"], ["SELECT"]]
    return [buttons_to_byte(c) for c in combos]


# Every controller combination worth trying; the analyzer prunes the ones a
# particular game treats identically.
CANDIDATE_ACTIONS: list[int] = _candidate_actions()


# ── ROM discovery ───────────────────────────────────────────────────────────

_BUNDLED_ROMS: dict[str, str] = {
    "SuperMarioBros": "super-mario-bros.nes",
    "SuperMarioBros2": "super-mario-bros-2.nes",
}


def bundled_rom_path(name: str) -> Path | None:
    """Path of a ROM shipped with gym-super-mario-bros, or None."""
    key = "SuperMarioBros2" if name.startswith("SuperMarioBros2") else (
        "SuperMarioBros" if name.startswith("SuperMarioBros") else None
    )
    if key is None:
        return None
    try:
        import gym_super_mario_bros
    except ImportError:
        return None
    path = Path(gym_super_mario_bros.__file__).parent / "_roms" / _BUNDLED_ROMS[key]
    return path if path.exists() else None


def read_mapper(path: str | Path) -> int | None:
    """Mapper number from an iNES header, or None if the file isn't iNES."""
    try:
        with open(path, "rb") as f:
            header = f.read(16)
    except OSError:
        return None
    if len(header) < 16 or header[:4] != b"NES\x1a":
        return None
    return (header[6] >> 4) | (header[7] & 0xF0)


def resolve_rom(game: str | Path, cache_dir: str | Path = "training_output/roms") -> Path:
    """Turn a bundled game name, .nes path or .zip path into a .nes file path."""
    game_str = str(game)
    bundled = bundled_rom_path(game_str)
    if bundled is not None and not Path(game_str).exists():
        return bundled

    path = Path(game_str)
    if not path.exists():
        raise FileNotFoundError(f"ROM not found: {game_str}")
    if path.suffix.lower() == ".nes":
        return path
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".nes")]
            if not names:
                raise FileNotFoundError(f"No .nes file inside {path}")
            out_dir = Path(cache_dir) / path.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / Path(names[0]).name
            if not out_path.exists():
                out_path.write_bytes(zf.read(names[0]))
            return out_path
    raise ValueError(f"Unsupported ROM file type: {path.suffix}")


def find_roms(folder: str | Path) -> list[Path]:
    """All .nes and .zip files under a folder (non-recursive into zips)."""
    root = Path(folder)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in (".nes", ".zip"))


def is_native(game: str | Path) -> bool:
    """True if the built-in emulator can run this game (and expose its RAM)."""
    try:
        rom = resolve_rom(game)
    except (FileNotFoundError, ValueError):
        return False
    return read_mapper(rom) in NATIVE_MAPPERS


# ── Environment ─────────────────────────────────────────────────────────────


@dataclass
class RamEnvConfig:
    frame_skip: int = 4
    sticky_prob: float = 0.25
    obs_size: int = 84
    pixels: bool = False
    max_episode_steps: int = 4500


@dataclass
class EnvStep:
    ram: np.ndarray  # (2048,) uint8 copy
    frame: np.ndarray | None  # (obs_size, obs_size) uint8 if pixels enabled
    button: int  # controller byte actually executed (after sticky actions)
    truncated: bool


_GRAY = np.array([0.299, 0.587, 0.114], dtype=np.float32)


class RamNESEnv:
    """Single NES emulator with RAM access, frame-skip and save state."""

    def __init__(
        self,
        rom: str | Path,
        config: RamEnvConfig | None = None,
        actions: Sequence[int] | None = None,
        seed: int | None = None,
    ) -> None:
        from nes_py import NESEnv as _NESPy
        from nes_py import nes_env as _nes_mod

        self.rom_path = resolve_rom(rom)
        mapper = read_mapper(self.rom_path)
        if mapper not in NATIVE_MAPPERS:
            raise ValueError(
                f"{self.rom_path.name} uses mapper {mapper}; the built-in emulator "
                f"supports mappers {sorted(NATIVE_MAPPERS)} only"
            )
        self.config = config or RamEnvConfig()
        self.actions: list[int] = list(actions) if actions is not None else list(CANDIDATE_ACTIONS)
        self._lib = _nes_mod._LIB
        self.nes = _NESPy(str(self.rom_path))
        self._rng = random.Random(seed)
        self._prev_button = 0
        self._steps = 0
        self._has_state = False
        self.boot_sequence: list[int] = []
        self.power_on()

    # Low-level emulator control ------------------------------------------------

    @property
    def ram(self) -> np.ndarray:
        return self.nes.ram.copy()

    @property
    def screen(self) -> np.ndarray:
        """Live (240, 256, 3) RGB screen buffer; copy it if you keep it."""
        return self.nes.screen

    def power_on(self) -> None:
        self._lib.Reset(self.nes._env)
        self.nes.done = False

    def frame_advance(self, button: int) -> None:
        self.nes._frame_advance(int(button) & 0xFF)

    def run_buttons(self, per_frame_buttons: Iterable[int]) -> None:
        for b in per_frame_buttons:
            self.frame_advance(b)

    def hold(self, button: int, frames: int) -> None:
        for _ in range(frames):
            self.frame_advance(button)

    def save_state(self) -> None:
        self.nes._backup()
        self._has_state = True

    def load_state(self) -> None:
        if not self._has_state:
            raise RuntimeError("No saved state")
        self.nes._restore()

    def boot(self, sequence: Sequence[int]) -> None:
        """Power on, replay a per-frame button sequence, and save it as the start state."""
        self.power_on()
        self.run_buttons(sequence)
        self.save_state()
        self.boot_sequence = list(sequence)

    # Agent-level API ------------------------------------------------------------

    def _execute(self, button: int) -> np.ndarray | None:
        """Hold a button byte for frame_skip frames; return max-pooled RGB if pixels."""
        skip = self.config.frame_skip
        if not self.config.pixels:
            self.hold(button, skip)
            return None
        self.hold(button, skip - 1)
        prev = self.nes.screen.copy()
        self.frame_advance(button)
        return np.maximum(prev, self.nes.screen)

    def _downsample(self, rgb: np.ndarray) -> np.ndarray:
        from PIL import Image

        gray = (rgb.astype(np.float32) @ _GRAY).astype(np.uint8)
        size = self.config.obs_size
        return np.asarray(Image.fromarray(gray).resize((size, size), Image.BILINEAR))

    def _current_frame(self) -> np.ndarray | None:
        return self._downsample(self.nes.screen) if self.config.pixels else None

    def replay(self, buttons: Iterable[int]) -> None:
        """Re-execute agent-step buttons exactly (no sticky actions)."""
        skip = self.config.frame_skip
        for b in buttons:
            self.hold(b, skip)

    def reset(self, replay: Sequence[int] | None = None) -> EnvStep:
        """Go to the start state, optionally replay an archived trajectory."""
        if self._has_state:
            self.load_state()
        else:
            self.power_on()
        if replay:
            self.replay(replay)
        self._prev_button = 0
        self._steps = 0
        return EnvStep(ram=self.ram, frame=self._current_frame(), button=0, truncated=False)

    def step(self, action: int) -> EnvStep:
        button = self.actions[action]
        if self._steps > 0 and self._rng.random() < self.config.sticky_prob:
            button = self._prev_button
        pooled = self._execute(button)
        self._prev_button = button
        self._steps += 1
        frame = self._downsample(pooled) if pooled is not None else None
        truncated = self._steps >= self.config.max_episode_steps
        return EnvStep(ram=self.ram, frame=frame, button=button, truncated=truncated)

    def close(self) -> None:
        if self.nes._env is not None:
            self.nes.close()

    def __enter__(self) -> RamNESEnv:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
