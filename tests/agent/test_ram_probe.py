import numpy as np

from computer_agent.agent.ram_probe import (
    GameProfile,
    control_strength,
    hold_release,
    load_or_build_profile,
    probe_positions,
    rom_sha1,
)
from computer_agent.environment.ram_env import BUTTON_BITS, RamEnvConfig, RamNESEnv
from tests.conftest import MARIO_ACTIONS, MARIO_X


def test_boot_reaches_gameplay(mario_rom, mario_boot):
    with RamNESEnv(mario_rom, RamEnvConfig(sticky_prob=0.0)) as env:
        env.power_on()
        title_strength, _ = control_strength(env)
        env.boot(mario_boot)
        strength, _ = control_strength(env)
    assert title_strength < 8 <= strength


def test_hold_release_marks_x_as_persistent_and_opposite(mario_rom, mario_boot):
    with RamNESEnv(mario_rom, RamEnvConfig(sticky_prob=0.0)) as env:
        env.boot(mario_boot)
        dm, autonomous, _ = hold_release(env, [BUTTON_BITS["RIGHT"], BUTTON_BITS["LEFT"]])
    assert dm[0, MARIO_X] > 0 > dm[1, MARIO_X]
    assert not autonomous[MARIO_X]
    assert autonomous.any()  # timers / frame counters tick regardless of input


def test_probe_positions_finds_mario_x(mario_rom, mario_boot):
    with RamNESEnv(mario_rom, RamEnvConfig(sticky_prob=0.0)) as env:
        positions, distinct, autonomous = probe_positions(env, mario_boot, MARIO_ACTIONS, num_states=3)
    assert positions[0] == MARIO_X
    assert distinct[0] > 1
    assert MARIO_X not in autonomous


def test_profile_cache_is_reused(tmp_path, mario_rom, mario_boot):
    path = tmp_path / "profile.json"
    GameProfile(mario_rom.name, rom_sha1(mario_rom), mario_boot, MARIO_ACTIONS, position_bytes=[MARIO_X]).save(path)
    loaded = load_or_build_profile(mario_rom, path)
    assert loaded.actions == MARIO_ACTIONS and loaded.boot_sequence == mario_boot
    assert np.array_equal(loaded.position_bytes, [MARIO_X])
