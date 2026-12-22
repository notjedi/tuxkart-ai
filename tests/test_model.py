import numpy as np
import torch

from src.features import STATE_DIM
from src.frame_stack import FrameStack
from src.model import ActorCritic

OBS_DIM = 5 * 64 + STATE_DIM


def test_all_frames_reach_the_policy():  # bug 2
    torch.manual_seed(0)
    model = ActorCritic(OBS_DIM)
    obs = torch.randn(1, OBS_DIM)
    changed = obs.clone()
    changed[0, :64] += 1.0  # oldest frame only
    (dist, value, _), (other_dist, other_value, _) = (model(x, model.initial_state(1)) for x in (obs, changed))
    assert not torch.allclose(value, other_value)
    assert not torch.allclose(dist.dist[0].logits, other_dist.dist[0].logits)


def test_act_shapes_and_bounds(device):  # Review Focus 4
    model = ActorCritic(OBS_DIM).to(device)
    a, logp, v = model.act(torch.randn(16, OBS_DIM, device=device), model.initial_state(16))[:3]
    assert a.shape == (16, 6) and a.dtype == torch.long and logp.shape == v.shape == (16,)
    assert (a.cpu() < torch.tensor([3, 3, 2, 2, 2, 2])).all()


def test_deterministic_act_is_mode():
    model = ActorCritic(OBS_DIM)
    obs, state = torch.randn(4, OBS_DIM), model.initial_state(4)
    actions = model.act(obs, state, deterministic=True)[0]
    dist = model(obs, state)[0]
    expected = torch.stack([d.probs.argmax(dim=-1) for d in dist.dist], dim=1)
    torch.testing.assert_close(actions, expected)


def test_frame_stack_order_reset_and_peek():
    fs = FrameStack(2, 3, 2)
    fs.reset_all(np.array([[1, 1], [2, 2]], np.float32))
    fs.push(np.array([[3, 3], [4, 4]], np.float32))
    np.testing.assert_array_equal(fs.get()[0], [1, 1, 1, 1, 3, 3])
    before = fs.get().copy()
    np.testing.assert_array_equal(fs.peek_with(1, np.array([9, 9], np.float32)), [2, 2, 4, 4, 9, 9])
    np.testing.assert_array_equal(fs.get(), before)
    fs.reset(1, np.array([7, 7], np.float32))
    np.testing.assert_array_equal(fs.get()[1], [7] * 6)


def test_memory_changes_what_the_policy_does():
    torch.manual_seed(0)
    model = ActorCritic(10)
    obs = torch.randn(3, 10)
    fresh = model.initial_state(3)
    remembered = model.act(torch.randn(3, 10), fresh)[3]
    assert remembered.shape == fresh.shape == (3, model.state_size)
    assert not torch.allclose(model.act(obs, fresh)[2], model.act(obs, remembered)[2])


def test_sequences_give_the_same_answer_as_stepping_with_resets():
    """What PPO recomputes in training must equal what the policy did while driving."""
    torch.manual_seed(0)
    model = ActorCritic(10)
    obs, starts = torch.randn(7, 2, 10), torch.zeros(7, 2, dtype=torch.bool)
    starts[3, 1] = True  # env 1 starts a new episode at step 3
    state = first = model.act(torch.randn(2, 10), model.initial_state(2))[3]
    values, log_probs, actions = [], [], []
    for t in range(7):
        state = state * ~starts[t][:, None]
        a, lp, v, state = model.act(obs[t], state)
        values.append(v), log_probs.append(lp), actions.append(a)
    dist, seq_values = model.evaluate(obs, first, starts)
    torch.testing.assert_close(seq_values, torch.stack(values))
    torch.testing.assert_close(dist.log_prob(torch.stack(actions)), torch.stack(log_probs))
