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
    assert not torch.allclose(model(obs)[1], model(changed)[1])
    assert not torch.allclose(model(obs)[0].dist[0].logits, model(changed)[0].dist[0].logits)


def test_act_shapes_and_bounds(device):  # Review Focus 4
    model = ActorCritic(OBS_DIM).to(device)
    a, logp, v = model.act(torch.randn(16, OBS_DIM, device=device))
    assert a.shape == (16, 5) and a.dtype == torch.long and logp.shape == v.shape == (16,)
    assert (a.cpu() < torch.tensor([3, 3, 2, 2, 2])).all()


def test_deterministic_act_is_mode():
    model = ActorCritic(OBS_DIM)
    obs = torch.randn(4, OBS_DIM)
    actions = model.act(obs, True)[0]
    dist, _ = model(obs)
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
