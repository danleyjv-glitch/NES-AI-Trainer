from computer_agent.evaluation.nes_benchmark import evaluate
from computer_agent.training.ppo import NESTrainer, TrainConfig


def test_random_baseline_scores(mario_game_dir):
    scores = evaluate("SuperMarioBros", out_dir=str(mario_game_dir), episodes=2, max_steps=60, warmup_steps=200)
    assert [s.agent for s in scores] == ["random"]
    s = scores[0]
    assert s.episodes == 2 and 0 < s.steps <= 60 and s.new_places >= 1


def test_trained_policy_is_benchmarked_when_present(mario_game_dir):
    NESTrainer(TrainConfig(game="SuperMarioBros", out_dir=str(mario_game_dir), num_envs=1, rollout_len=16,
                           total_steps=16, parallel=False), log=lambda _: None).train()
    scores = evaluate("SuperMarioBros", out_dir=str(mario_game_dir), episodes=1, max_steps=30)
    assert {s.agent for s in scores} == {"random", "trained"}
