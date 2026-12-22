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
    a, logp, v = model.act(obs)
    batch = dict(obs=obs, actions=a, log_probs=logp - 1.0,  # ratio = e > 1.2
                 advantages=torch.ones(32), returns=v)
    _, stats = ppo_loss(model, batch, PPOConfig(norm_adv=False))
    assert stats["clipfrac"] == pytest.approx(1.0)
    assert stats["policy_loss"] == pytest.approx(-1.2, abs=1e-5)


def test_minibatches_cover_every_sample_once():
    buf = RolloutBuffer(8, 4, 3)
    buf.obs[:] = np.arange(32).reshape(8, 4, 1)
    batches = buf.minibatches(np.zeros((8, 4)), np.zeros((8, 4)), 5, np.random.default_rng(0))
    seen = np.concatenate([b["obs"][:, 0] for b in batches])
    assert sorted(seen.tolist()) == list(range(32))


def test_update_raises_logprob_of_good_actions():
    torch.manual_seed(0)
    model = ActorCritic(8)
    cfg = PPOConfig(minibatch_size=64, epochs=4, norm_adv=False)
    buf = RolloutBuffer(16, 4, 8)
    obs = torch.randn(16, 4, 8)
    a, lp, v = model.act(obs.reshape(-1, 8))
    buf.obs[:] = obs.numpy()
    buf.actions[:] = a.reshape(16, 4, 5).numpy()
    buf.log_probs[:] = lp.reshape(16, 4).numpy()
    buf.values[:] = v.reshape(16, 4).numpy()
    buf.rewards[:] = 1.0
    buf.next_values[:] = buf.values
    opt = torch.optim.Adam(model.parameters(), 3e-4)
    stats = ppo_update(model, opt, buf, cfg, torch.device("cpu"), np.random.default_rng(0))
    with torch.no_grad():
        new_lp = model(obs.reshape(-1, 8))[0].log_prob(a)
    assert (new_lp - lp).mean() > 0
    assert set(stats) >= {"policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac"}
