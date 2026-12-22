import numpy as np
import pytest
import torch

from src.model import ActorCritic
from src.ppo import PPOConfig, RolloutBuffer, compute_gae, ppo_loss, ppo_update


def test_gae_matches_python_reference():
    rng = np.random.default_rng(0)
    T, N = 50, 3
    r, v, nv = rng.normal(size=(3, T, N))
    term = rng.random((T, N)) < 0.05
    done = term | (rng.random((T, N)) < 0.05)
    adv, ret = compute_gae(r, v, nv, term, done, 0.99, 0.95)
    ref = np.zeros((T, N))
    for n in range(N):
        g = 0.0
        for t in reversed(range(T)):
            d = r[t, n] + 0.99 * nv[t, n] * (not term[t, n]) - v[t, n]
            g = d + 0.99 * 0.95 * (not done[t, n]) * g
            ref[t, n] = g
    np.testing.assert_allclose(adv, ref, rtol=1e-5)
    np.testing.assert_allclose(ret, ref + v, rtol=1e-5)


def test_truncation_bootstraps_and_cuts_chain():
    r = np.array([[1.0], [1.0], [5.0]])
    v = np.zeros((3, 1))
    nv = np.array([[0.0], [10.0], [0.0]])
    adv, _ = compute_gae(r, v, nv, np.zeros((3, 1), bool), np.array([[0], [1], [0]], bool), 0.9, 1.0)
    assert adv[1, 0] == pytest.approx(1 + 0.9 * 10)  # bootstrapped, no leak from t=2
    assert adv[0, 0] == pytest.approx(1 + 0.9 * adv[1, 0])


def test_terminal_does_not_bootstrap():
    adv, _ = compute_gae(
        np.array([[1.0]]), np.zeros((1, 1)), np.array([[100.0]]),
        np.array([[True]]), np.array([[True]]), 0.99, 0.95,
    )
    assert adv[0, 0] == pytest.approx(1.0)


def test_ppo_clip_bounds():  # bug 1
    torch.manual_seed(0)
    model = ActorCritic(8)
    obs = torch.randn(32, 8)
    state = model.initial_state(32)
    a, logp, v, _ = model.act(obs, state)
    batch = dict(obs=obs[None], actions=a[None], log_probs=logp[None] - 1.0,  # ratio = e > 1.2
                 advantages=torch.ones(1, 32), returns=v[None], states=state, starts=torch.zeros(1, 32, dtype=torch.bool))
    _, stats = ppo_loss(model, batch, PPOConfig(norm_adv=False))
    assert stats["clipfrac"] == pytest.approx(1.0)
    assert stats["policy_loss"] == pytest.approx(-1.2, abs=1e-5)


def test_minibatches_cover_every_sample_once():
    buf = RolloutBuffer(8, 4, 3)
    buf.obs[:] = np.arange(32).reshape(8, 4, 1)
    batches = buf.minibatches(np.zeros((8, 4)), np.zeros((8, 4)), 5, np.random.default_rng(0))
    seen = np.concatenate([b["obs"][0, :, 0] for b in batches])
    assert sorted(seen.tolist()) == list(range(32))


def test_update_raises_logprob_of_good_actions():
    torch.manual_seed(0)
    model = ActorCritic(8)
    cfg = PPOConfig(minibatch_size=64, epochs=4, norm_adv=False, chunk=1)
    buf = RolloutBuffer(16, 4, 8, state_size=model.state_size)
    obs = torch.randn(16, 4, 8)
    a, lp, v, _ = model.act(obs.reshape(-1, 8), model.initial_state(64))
    buf.obs[:] = obs.numpy()
    buf.actions[:] = a.reshape(16, 4, -1).numpy()
    buf.log_probs[:] = lp.reshape(16, 4).numpy()
    buf.values[:] = v.reshape(16, 4).numpy()
    buf.rewards[:] = 1.0
    buf.next_values[:] = buf.values
    opt = torch.optim.Adam(model.parameters(), 3e-4)
    stats = ppo_update(model, opt, buf, cfg, torch.device("cpu"), np.random.default_rng(0))
    with torch.no_grad():
        new_lp = model(obs.reshape(-1, 8), model.initial_state(64))[0].log_prob(a)
    assert (new_lp - lp).mean() > 0
    assert set(stats) >= {"policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac"}


def test_chunks_keep_time_order_and_cover_everything_once():
    buf = RolloutBuffer(8, 3, 1, state_size=2)
    buf.obs[..., 0] = np.arange(8)[:, None] + 100 * np.arange(3)
    buf.states[..., 0] = buf.obs[..., 0]
    seen = []
    for b in buf.minibatches(np.zeros((8, 3)), np.zeros((8, 3)), 8, np.random.default_rng(0), chunk=4):
        assert b["obs"].shape[0] == 4 and b["obs"].shape[1] in (1, 2)  # 6 sequences, 2 at a time
        assert (np.diff(b["obs"][..., 0], axis=0) == 1).all()  # consecutive steps of one env
        np.testing.assert_array_equal(b["states"][:, 0], b["obs"][0, :, 0])  # memory at the chunk's start
        seen += b["obs"].ravel().tolist()
    assert sorted(seen) == sorted(buf.obs.ravel().tolist())


def test_memory_policy_learns_a_task_that_needs_memory():
    """The cue is shown only at the first of 4 steps; the last action must repeat it."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = ActorCritic(2, (2,), hidden=32)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    cfg = PPOConfig(minibatch_size=128, gamma=0.9, chunk=4)
    for _ in range(60):
        buf = RolloutBuffer(16, 32, 2, action_dims=1, state_size=model.state_size)
        state, right = model.initial_state(32), []
        for t in range(16):
            if t % 4 == 0:
                cue, state = rng.integers(0, 2, 32), model.initial_state(32)
            obs = np.zeros((32, 2), np.float32)
            obs[:, 0], obs[:, 1] = (cue * 2 - 1) * (t % 4 == 0), t % 4 == 3
            before = state
            a, lp, v, state = model.act(torch.from_numpy(obs), state)
            reward = ((a[:, 0].numpy() == cue) & (t % 4 == 3)).astype(np.float32)
            if t % 4 == 3:
                right.append(reward.mean())
            buf.add(t, obs=obs, actions=a.numpy(), log_probs=lp.numpy(), values=v.numpy(), rewards=reward,
                    dones=np.full(32, t % 4 == 3), terminals=np.full(32, t % 4 == 3), states=before.numpy(),
                    starts=np.full(32, t % 4 == 0))
        buf.next_values[:-1] = buf.values[1:]
        ppo_update(model, opt, buf, cfg, "cpu", rng)
    assert np.mean(right) > 0.95
