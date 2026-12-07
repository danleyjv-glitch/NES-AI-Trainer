"""Analyzer tests on synthetic RAM streams with known ground truth."""

import numpy as np

from computer_agent.agent.ram_analyzer import EpisodeTracker, RamAnalyzer, RewardWeights

SCORE = [0x10, 0x11, 0x12]  # BCD digits, most significant first
CLOCK = 0x20
LIVES = 0x30
ENEMIES = 0x31
JUMPY = 0x42  # scratch byte that tracks the player but often jumps, like SMB's 0x005
DEMO = 0x43  # counts up only in attract mode, reached before lives were known
FLAG = 0x2F  # a status flag that flips 1 -> 0 at every death, like SMB's 0x3EE
X, PAGE = 0x40, 0x41


def _stream(steps: int = 3000, seed: int = 0, blip: bool = False, spike_deaths: bool = True,
            decoy_flag: bool = False, jumpy: bool = False, demo: bool = False):
    """Yield (prev, cur) RAM pairs for a fake game with score, clock, lives, enemies and a 16-bit x."""
    rng = np.random.default_rng(seed)
    ram = np.zeros(2048, np.uint8)
    ram[LIVES] = 3
    ram[ENEMIES] = 9
    ram[0x32] = 255
    score = 95
    ram[SCORE] = [0, 9, 5]
    x = 0
    for t in range(1, steps + 1):
        prev = ram.copy()
        ram[0x500:0x520] = rng.integers(0, 256, 32)  # churning noise
        if t % 4 == 0:
            ram[CLOCK] = (int(ram[CLOCK]) + 1) % 256
        x += 3
        ram[X], ram[PAGE] = x % 256, (x // 256) % 256
        if jumpy:
            ram[JUMPY] = (int(ram[JUMPY]) + (int(rng.integers(40, 120)) if rng.random() < 0.25 else 2)) % 256
        if t % 120 == 0:
            score += 1
            ram[SCORE] = [score // 100 % 10, score // 10 % 10, score % 10]
        if t % 170 == 0 and ram[ENEMIES] > 0:
            ram[ENEMIES] -= 1  # killing an enemy: no reload, no respawn
            if ram[ENEMIES] == 0:
                ram[ENEMIES] = 9
        if demo and t < 800 and t % 50 == 0:
            ram[DEMO] = (int(ram[DEMO]) + 1) % 256
        if decoy_flag:
            phase = t % 400
            if phase == 350:
                ram[FLAG] = 1
            elif phase == 0:
                ram[FLAG] = 0
            elif phase == 100:
                ram[FLAG] = 29
        if t % 400 == 0:
            if blip:
                ram[0x32] = 0  # one-step blip, flips back next step
            else:
                ram[LIVES] = (int(ram[LIVES]) - 1) % 256 if ram[LIVES] > 0 else 3
            if spike_deaths:
                ram[0x600:0x700] = rng.integers(0, 256, 256)  # level reload
            else:
                x = (x + 100) % 65536  # respawn somewhere else
        if blip and t % 400 == 1:
            ram[0x32] = 255
        yield prev, ram.copy()


def _feed(an: RamAnalyzer, **kw) -> None:  # noqa: ANN003
    for prev, cur in _stream(**kw):
        an.observe(prev[None], cur[None])
    an.refresh()


def test_finds_bcd_score_and_ignores_clock_and_noise():
    an = RamAnalyzer(max_envs=1)
    an.set_positions([X])
    _feed(an, steps=4000)
    assert SCORE in an.objective_groups
    assert an.clock[CLOCK]
    flat = [a for g in an.objective_groups for a in g]
    assert CLOCK not in flat
    assert not any(0x500 <= a < 0x520 for a in flat)


def test_objective_delta_and_value_follow_lexicographic_score():
    an = RamAnalyzer(max_envs=1)
    an.objective_groups = [SCORE]
    prev = np.zeros((1, 2048), np.uint8)
    cur = prev.copy()
    prev[0, SCORE] = [0, 1, 9]
    cur[0, SCORE] = [0, 2, 0]  # 19 -> 20: last digit rolls over
    assert an.objective_delta(prev, cur)[0] == 1.0
    assert an.objective_value(cur)[0] > an.objective_value(prev)[0]


def test_lives_confirmed_by_reload_not_enemy_counter():
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X])
    _feed(an, steps=4000)
    assert an.lives_byte == LIVES


def test_lives_confirmed_by_respawn_teleport():
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X])
    _feed(an, steps=4000, spike_deaths=False)
    assert an.lives_byte == LIVES


def test_one_step_blip_is_not_lives():
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X])
    _feed(an, steps=4000, blip=True)
    assert an.lives_byte != 0x32


def test_context_byte_found_from_position_carries():
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X], [256])
    _feed(an, steps=2000)
    assert an.context_bytes == [PAGE]
    a, b = np.zeros((2, 2048), np.uint8)
    a[PAGE], b[PAGE] = 1, 2
    assert an.cells(a)[0] != an.cells(b)[0]


def test_autonomous_bytes_never_objectives():
    an = RamAnalyzer(max_envs=1)
    an.set_autonomous(SCORE)
    _feed(an)
    assert all(a not in SCORE for g in an.objective_groups for a in g)
    assert not an.rnd_mask()[SCORE].any()
    assert not an.rnd_mask()[0x100:0x200].any()


def test_episode_tracker_rewards_new_places_then_stalls():
    an = RamAnalyzer(max_envs=2)
    an.set_positions([X], [256])
    tracker = EpisodeTracker(an, 2, RewardWeights(new_cell=0.5), stall_steps=3)
    ram = np.zeros((2, 2048), np.uint8)
    tracker.start(0, ram[0])
    tracker.start(1, ram[1])
    moved = ram.copy()
    moved[0, X] = 64  # env 0 reaches a new cell, env 1 stays put
    fb = tracker.step(ram, moved)
    assert fb["new_cell"].tolist() == [True, False]
    assert np.isclose(fb["reward"][0], 0.5)
    for _ in range(3):
        fb = tracker.step(moved, moved)
    assert fb["stalled"].all()


def test_position_cell_size_follows_observed_range():
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X], [4])  # probe saw few values
    assert an.position_quant == [1]
    _feed(an, steps=1500)  # x sweeps all 256 values in play
    assert an.position_quant == [16]


def test_save_load_roundtrip(tmp_path):
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X], [256])
    _feed(an, steps=2500)
    an.save(tmp_path)
    loaded = RamAnalyzer(max_envs=1)
    assert loaded.load(tmp_path)
    assert loaded.describe() == an.describe()
    assert np.array_equal(loaded.seen, an.seen)


def test_save_from_older_version_is_ignored_not_crashing(tmp_path):
    import numpy as np
    from computer_agent.agent.ram_analyzer import RamAnalyzer
    an = RamAnalyzer(max_envs=1)
    an.save(tmp_path)
    with np.load(tmp_path / "analyzer.npz") as z:
        old = {k: z[k] for k in z.files if k != "inc_calm"}
    np.savez_compressed(tmp_path / "analyzer.npz", **old)
    assert RamAnalyzer(max_envs=1).load(tmp_path) is False


def test_flag_that_only_drops_from_one_is_not_lives():
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X])
    _feed(an, steps=4000, decoy_flag=True)
    assert an.lives_byte == LIVES


def test_jumpy_position_byte_is_dropped_and_smooth_one_kept():
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X, JUMPY])
    version = an.cell_version
    _feed(an, steps=3000, jumpy=True)
    assert an.position_bytes == [X]
    assert len(an.position_quant) == 1
    assert an.cell_version > version


def test_counts_from_before_lives_were_known_are_discarded():
    an = RamAnalyzer(max_envs=1, refresh_every=500)
    an.set_positions([X])
    _feed(an, steps=4000, demo=True)
    assert an.lives_byte == LIVES
    flat = [a for g in an.objective_groups for a in g]
    assert DEMO not in flat
    assert SCORE in an.objective_groups


def test_episodes_started_before_lives_was_known_restart_once_it_is():
    an = RamAnalyzer(max_envs=2)
    an.set_positions([X])
    tr = EpisodeTracker(an, num_envs=2)
    ram = np.zeros((2, 2048), np.uint8)
    for i in range(2):
        tr.start(i, ram[i])
    assert not tr.step(ram, ram)["stalled"].any()
    an.lives_byte = LIVES  # found mid-episode: env states may be past game over
    assert tr.step(ram, ram)["stalled"].all()
    tr.start(0, ram[0])
    assert list(tr.step(ram, ram)["stalled"]) == [False, True]
