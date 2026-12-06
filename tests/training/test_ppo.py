import json

import numpy as np
import pytest

from computer_agent.environment.ram_env import RamEnvConfig
from computer_agent.environment.vec_env import SyncVecRamEnv, VecRamEnv
from computer_agent.training.demos import Demo
from computer_agent.training.ppo import NESTrainer, TrainConfig, game_slug
from tests.conftest import MARIO_ACTIONS


def _cfg(out_dir, **kw) -> TrainConfig:
    base = dict(game="SuperMarioBros", out_dir=str(out_dir), num_envs=2, rollout_len=16, epochs=2,
                minibatches=2, total_steps=64, parallel=False, save_every=1, max_return_steps=500)
    base.update(kw)
    return TrainConfig(**base)


def test_gae_matches_hand_computation(mario_game_dir):
    tr = NESTrainer(_cfg(mario_game_dir), log=lambda _: None)
    tr.cfg.gae_lambda = 1.0
    rewards = np.array([[1.0], [0.0], [2.0]], np.float32)
    values = np.zeros((3, 1), np.float32)
    dones = np.array([[0.0], [1.0], [0.0]], np.float32)
    adv, ret = tr._gae(rewards, values, np.array([10.0], np.float32), dones, gamma=0.5)
    # Episode ends after t=1, so t=0 sees only r0 + 0.5*r1; t=2 bootstraps from last value.
    assert np.allclose(adv[:, 0], [1.0, 0.0, 2.0 + 0.5 * 10.0])
    assert np.allclose(ret, adv)


def test_training_writes_artifacts_and_resumes(mario_game_dir):
    logs: list[str] = []
    tr = NESTrainer(_cfg(mario_game_dir), log=logs.append)
    hist = tr.train()
    assert len(hist) == 2
    for key in ("policy_loss", "entropy", "approx_kl", "reward_int_mean", "archive_cells", "steps_per_sec"):
        assert np.isfinite(hist[-1][key])
    gdir = mario_game_dir / game_slug("SuperMarioBros")
    for name in ("latest.pt", "metrics.csv", "archive.pkl", "stats.json", "analyzer/analyzer.json"):
        assert (gdir / name).exists(), name
    assert len(tr.archive) > 0
    assert json.loads((gdir / "stats.json").read_text())["global_step"] == 64

    again = NESTrainer(_cfg(mario_game_dir), log=logs.append)
    assert again.stats["global_step"] == 64
    again.train()
    assert again.stats["global_step"] == 128
    assert any("Resumed" in m for m in logs)


def test_demo_ingestion_seeds_archive_once(mario_game_dir, mario_boot):
    tr = NESTrainer(_cfg(mario_game_dir, bc_epochs=2), log=lambda _: None)
    right = MARIO_ACTIONS[1]
    Demo(tr.profile.rom_sha1, mario_boot, [right] * 80).save(tr.demo_dir / "demo_a.json")
    Demo("other-rom", mario_boot, [right] * 80).save(tr.demo_dir / "demo_b.json")
    assert tr.ingest_demos() == 1
    assert len(tr.archive) > 0
    assert tr.ingest_demos() == 0


def test_go_explore_episode_starts_from_archived_route(mario_game_dir):
    tr = NESTrainer(_cfg(mario_game_dir, go_explore_prob=1.0), log=lambda _: None)
    tr.archive.update(b"cell", bytes([MARIO_ACTIONS[1]] * 30), 0.0)
    assert tr._choose_start() == bytes([MARIO_ACTIONS[1]] * 30)


@pytest.mark.parametrize("cls", [SyncVecRamEnv, VecRamEnv])
def test_vec_envs_agree(cls, mario_rom, mario_boot):
    env = cls(mario_rom, 2, RamEnvConfig(sticky_prob=0.0), MARIO_ACTIONS, mario_boot)
    try:
        first = env.reset()
        assert first.ram.shape == (2, 2048) and first.screen.shape == (240, 256, 3)
        s = env.step(np.array([1, 1]))
        assert np.array_equal(s.ram[0], s.ram[1])
        replay = bytes([MARIO_ACTIONS[1]] * 5)
        out = env.reset_some({1: replay})
        assert set(out) == {1}
    finally:
        env.close()


def test_mismatched_saved_model_is_backed_up_not_overwritten(mario_game_dir):
    logs: list[str] = []
    NESTrainer(_cfg(mario_game_dir), log=logs.append).train()
    gdir = mario_game_dir / game_slug("SuperMarioBros")
    original = (gdir / "latest.pt").read_bytes()

    pixel = NESTrainer(_cfg(mario_game_dir, use_pixels=True), log=logs.append)
    assert pixel.stats["global_step"] == 0
    backups = list(gdir.glob("backup_*/latest.pt"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    assert (backups[0].parent / "stats.json").exists()
    assert any("backup_" in m for m in logs)
