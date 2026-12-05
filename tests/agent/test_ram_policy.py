import numpy as np
import torch

from computer_agent.agent.ram_policy import RND, ActorCritic, PolicyConfig, RunningMeanStd, ram_features


def _ram(b: int, seed: int = 0) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(seed).integers(0, 256, (b, 2048), dtype=np.uint8))


def test_ram_features_wraparound_delta():
    prev = torch.zeros(1, 2048, dtype=torch.uint8)
    cur = prev.clone()
    prev[0, 0], cur[0, 0] = 255, 1  # +2 across the wrap
    f = ram_features(cur, prev)
    assert f.shape == (1, 4096)
    assert torch.isclose(f[0, 2048], torch.tensor(2 / 128))


def test_actor_critic_shapes_ram_only():
    model = ActorCritic(PolicyConfig(num_actions=7))
    logits, v_ext, v_int = model(_ram(5), _ram(5, 1))
    assert logits.shape == (5, 7) and v_ext.shape == (5,) and v_int.shape == (5,)
    assert model.act(_ram(5), _ram(5, 1)).shape == (5,)


def test_actor_critic_with_pixels():
    model = ActorCritic(PolicyConfig(num_actions=4, use_pixels=True))
    frames = torch.randint(0, 256, (3, 4, 84, 84), dtype=torch.uint8)
    logits, _, _ = model(_ram(3), _ram(3, 1), frames)
    assert logits.shape == (3, 4)


def test_initial_policy_is_near_uniform():
    logits, _, _ = ActorCritic(PolicyConfig(num_actions=10))(_ram(8), _ram(8, 1))
    probs = torch.softmax(logits, -1)
    assert (probs - 0.1).abs().max() < 0.05


def test_save_load_roundtrip(tmp_path):
    model = ActorCritic(PolicyConfig(num_actions=6))
    model.save(str(tmp_path / "m.pt"), {"note": 1})
    loaded, ckpt = ActorCritic.load(str(tmp_path / "m.pt"))
    assert ckpt["note"] == 1
    x, p = _ram(2), _ram(2, 1)
    assert torch.allclose(model(x, p)[0], loaded(x, p)[0])


def test_running_mean_std_matches_numpy():
    data = np.random.default_rng(0).normal(3, 2, (1000, 4))
    rms = RunningMeanStd((4,))
    for chunk in np.split(data, 10):
        rms.update(torch.from_numpy(chunk))
    assert np.allclose(rms.mean.numpy(), data.mean(0), atol=1e-6)
    assert np.allclose(rms.var.numpy(), data.var(0), atol=1e-3)


def test_rnd_novelty_drops_for_familiar_state():
    torch.manual_seed(0)
    rnd = RND()
    seen, novel = _ram(64, 1), _ram(64, 2)
    rnd.update_obs_stats(torch.cat([seen, novel]))
    opt = torch.optim.Adam(rnd.predictor.parameters(), lr=1e-3)
    before = rnd.intrinsic_reward(seen).mean()
    for _ in range(200):
        opt.zero_grad()
        rnd.loss(seen).backward()
        opt.step()
    assert rnd.intrinsic_reward(seen).mean() < 0.2 * before
    assert rnd.intrinsic_reward(novel).mean() > 2 * rnd.intrinsic_reward(seen).mean()


def test_rnd_mask_hides_bytes():
    rnd = RND()
    mask = torch.zeros(2048)
    rnd.set_mask(mask)
    a, b = _ram(4, 1), _ram(4, 2)
    assert torch.allclose(rnd.intrinsic_reward(a), rnd.intrinsic_reward(b))
