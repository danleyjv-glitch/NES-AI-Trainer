import zipfile

import numpy as np
import pytest

from computer_agent.environment.ram_env import (
    BUTTON_BITS,
    CANDIDATE_ACTIONS,
    RamEnvConfig,
    RamNESEnv,
    buttons_to_byte,
    byte_to_buttons,
    is_native,
    read_mapper,
    resolve_rom,
)
from tests.conftest import MARIO_ACTIONS, MARIO_X


def test_buttons_roundtrip():
    b = buttons_to_byte(["right", "A"])
    assert b == BUTTON_BITS["RIGHT"] | BUTTON_BITS["A"]
    assert sorted(byte_to_buttons(b)) == ["A", "RIGHT"]


def test_candidate_actions_are_unique_and_include_noop():
    assert CANDIDATE_ACTIONS[0] == 0
    assert len(set(CANDIDATE_ACTIONS)) == len(CANDIDATE_ACTIONS)


def test_resolve_bundled_name(mario_rom):
    assert resolve_rom("SuperMarioBros") == mario_rom
    assert read_mapper(mario_rom) == 0
    assert is_native("SuperMarioBros")


def test_resolve_zip_extracts_nes(tmp_path, mario_rom):
    z = tmp_path / "Mario.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(mario_rom, "Mario (USA).nes")
    out = resolve_rom(z, cache_dir=tmp_path / "cache")
    assert out.suffix == ".nes"
    assert out.read_bytes() == mario_rom.read_bytes()


def test_unsupported_mapper_rejected(tmp_path, mario_rom):
    data = bytearray(mario_rom.read_bytes())
    data[6] = (data[6] & 0x0F) | 0x40  # mapper 4 (MMC3)
    rom = tmp_path / "mmc3.nes"
    rom.write_bytes(bytes(data))
    assert read_mapper(rom) == 4
    assert not is_native(rom)
    with pytest.raises(ValueError, match="mapper 4"):
        RamNESEnv(rom)


def test_replay_reproduces_ram_exactly(mario_rom, mario_boot):
    cfg = RamEnvConfig(sticky_prob=0.25)
    a = RamNESEnv(mario_rom, cfg, actions=MARIO_ACTIONS, seed=1)
    b = RamNESEnv(mario_rom, cfg, actions=MARIO_ACTIONS, seed=2)
    try:
        a.boot(mario_boot)
        b.boot(mario_boot)
        a.reset()
        rng = np.random.default_rng(0)
        executed = [a.step(int(rng.integers(len(MARIO_ACTIONS)))).button for _ in range(200)]
        b.reset(replay=executed)
        assert np.array_equal(a.ram, b.ram)
    finally:
        a.close()
        b.close()


def test_holding_right_moves_mario(mario_rom, mario_boot):
    with RamNESEnv(mario_rom, RamEnvConfig(sticky_prob=0.0), actions=MARIO_ACTIONS) as env:
        env.boot(mario_boot)
        x0 = int(env.reset().ram[MARIO_X])
        for _ in range(15):
            s = env.step(1)
        assert int(s.ram[MARIO_X]) > x0


def test_pixels_and_truncation(mario_rom, mario_boot):
    cfg = RamEnvConfig(pixels=True, max_episode_steps=3)
    with RamNESEnv(mario_rom, cfg, actions=MARIO_ACTIONS) as env:
        env.boot(mario_boot)
        first = env.reset()
        assert first.frame.shape == (84, 84) and first.frame.dtype == np.uint8
        steps = [env.step(0) for _ in range(3)]
        assert [s.truncated for s in steps] == [False, False, True]
        assert steps[0].ram.shape == (2048,)
