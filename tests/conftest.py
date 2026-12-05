from __future__ import annotations

from pathlib import Path

import pytest

from computer_agent.environment.ram_env import bundled_rom_path, buttons_to_byte

MARIO_ACTIONS = [
    0,
    buttons_to_byte(["RIGHT"]),
    buttons_to_byte(["RIGHT", "A"]),
    buttons_to_byte(["RIGHT", "B"]),
    buttons_to_byte(["LEFT"]),
    buttons_to_byte(["A"]),
]
MARIO_X = 0x86


@pytest.fixture(scope="session")
def mario_rom() -> Path:
    rom = bundled_rom_path("SuperMarioBros")
    if rom is None:
        pytest.skip("gym-super-mario-bros ROM not installed")
    return rom


@pytest.fixture(scope="session")
def mario_boot(mario_rom: Path) -> list[int]:
    from computer_agent.agent.ram_probe import discover_boot
    from computer_agent.environment.ram_env import RamEnvConfig, RamNESEnv

    with RamNESEnv(mario_rom, RamEnvConfig(sticky_prob=0.0)) as env:
        return discover_boot(env)


@pytest.fixture
def mario_game_dir(tmp_path: Path, mario_rom: Path, mario_boot: list[int]) -> Path:
    """An out_dir with a pre-written Mario profile, so trainers skip the slow probing."""
    from computer_agent.agent.ram_probe import GameProfile, rom_sha1
    from computer_agent.training.ppo import game_slug

    profile = GameProfile(
        rom_name=mario_rom.name,
        rom_sha1=rom_sha1(mario_rom),
        boot_sequence=mario_boot,
        actions=MARIO_ACTIONS,
        position_bytes=[MARIO_X],
        position_distinct=[256],
    )
    profile.save(tmp_path / game_slug("SuperMarioBros") / "profile.json")
    return tmp_path
