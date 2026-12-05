import numpy as np

from computer_agent.agent.ram_analyzer import RamAnalyzer
from computer_agent.agent.ram_policy import ActorCritic, PolicyConfig
from computer_agent.agent.ram_probe import rom_sha1
from computer_agent.environment.ram_env import RamEnvConfig, RamNESEnv, buttons_to_byte
from computer_agent.training.demos import Demo, bc_pretrain, nearest_action, replay_demo, seed_archive
from computer_agent.training.go_explore import CellArchive
from tests.conftest import MARIO_ACTIONS, MARIO_X

RIGHT = buttons_to_byte(["RIGHT"])
RIGHT_A = buttons_to_byte(["RIGHT", "A"])


def test_nearest_action_exact_then_closest():
    assert nearest_action(RIGHT, MARIO_ACTIONS) == MARIO_ACTIONS.index(RIGHT)
    right_a_b = buttons_to_byte(["RIGHT", "A", "B"])
    assert MARIO_ACTIONS[nearest_action(right_a_b, MARIO_ACTIONS)] in (RIGHT_A, buttons_to_byte(["RIGHT", "B"]))


def _demo(mario_rom, mario_boot, steps=120) -> Demo:
    buttons = [RIGHT if t % 10 else RIGHT_A for t in range(steps)]
    return Demo(rom_sha1(mario_rom), mario_boot, buttons)


def test_demo_save_load_and_replay_matches_live_play(tmp_path, mario_rom, mario_boot):
    demo = _demo(mario_rom, mario_boot)
    demo.save(tmp_path / "d.json")
    loaded = Demo.load(tmp_path / "d.json")
    rollout = replay_demo(mario_rom, loaded)
    assert rollout.rams.shape == (len(demo.buttons) + 1, 2048)
    with RamNESEnv(mario_rom, RamEnvConfig(sticky_prob=0.0)) as env:
        env.boot(mario_boot)
        env.reset(replay=demo.buttons)
        assert np.array_equal(env.ram, rollout.rams[-1])
    assert rollout.rams[-1, MARIO_X] != rollout.rams[0, MARIO_X]


def test_seed_archive_adds_route_to_each_cell(mario_rom, mario_boot):
    rollout = replay_demo(mario_rom, _demo(mario_rom, mario_boot))
    an = RamAnalyzer(max_envs=1)
    an.set_positions([MARIO_X], [256])
    arc = CellArchive()
    stored = seed_archive(arc, an, rollout)
    assert stored == len(arc) > 3
    rec = max(arc.cells.values(), key=lambda r: r.length)
    assert rec.trajectory == bytes(rollout.buttons[: rec.length])


def test_behaviour_cloning_learns_demo_buttons(mario_rom, mario_boot):
    rollout = replay_demo(mario_rom, _demo(mario_rom, mario_boot, steps=200))
    model = ActorCritic(PolicyConfig(num_actions=len(MARIO_ACTIONS)))
    acc = bc_pretrain(model, [rollout], MARIO_ACTIONS, epochs=15, lr=1e-3)
    assert acc[-1] > 0.85
