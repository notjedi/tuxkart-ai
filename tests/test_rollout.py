import functools
import time

import gym
import numpy as np
import pytest
import torch
from conftest import save_encoder
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.checkpoint import load_agent, load_checkpoint
from src.features import STATE_DIM
from src.model import ActorCritic
from src.ppo import RolloutBuffer
from src.road import RoadEncoder
from src.rollout import ObsEncoder, RolloutCollector

ZDIM = RoadEncoder().zdim
OBS_DIM = 5 * ZDIM + STATE_DIM


class FakeVecEnv:
    """2 envs; every 3rd step env 0 is cut off (truncated) and env 1 terminates; both reset."""

    num_envs = 2

    def reset(self):
        self.t = 0
        return self._obs(0)

    def _obs(self, k):
        return {"image": np.full((2, 4, 96, 144), k, np.uint8), "state": np.full((2, STATE_DIM), k, np.float32)}

    def step(self, actions):
        self.t += 1
        done = self.t % 3 == 0
        infos = [{"truncated": done, "terminal": False}, {"truncated": False, "terminal": done}]
        if done:
            for info in infos:
                info["terminal_observation"] = {
                    "image": np.full((4, 96, 144), 200, np.uint8),
                    "state": np.zeros(STATE_DIM, np.float32),
                }
        return self._obs(0 if done else self.t), np.ones(2, np.float32), np.array([done, done]), infos


def test_collector_bootstraps_only_truncated_and_resets_stack():  # both envs done on one step
    torch.manual_seed(0)
    enc = ObsEncoder(RoadEncoder(), torch.device("cpu"))
    model = ActorCritic(OBS_DIM)
    col = RolloutCollector(FakeVecEnv(), enc, model, 5, torch.device("cpu"))
    col.reset()
    buf = RolloutBuffer(6, 2, OBS_DIM, state_size=model.state_size)
    stats = col.collect(buf)
    assert buf.dones[2].all() and buf.terminals[2].tolist() == [False, True]
    assert buf.next_values[2, 0] != pytest.approx(buf.values[3, 0])  # bootstrapped from terminal obs
    np.testing.assert_allclose(buf.next_values[:2], buf.values[1:3], rtol=1e-6)
    z0 = enc.encode(np.zeros((1, 4, 96, 144), np.uint8))[0]
    np.testing.assert_allclose(buf.obs[3, 0, : 5 * ZDIM], np.tile(z0, 5), rtol=1e-5, atol=1e-5)
    assert len(stats) == 4
    assert {s["reason"] for s in stats} == {"time_limit", "unknown"}
    assert all(s["return"] == 3.0 and s["length"] == 3 for s in stats)


@pytest.mark.parametrize("inputs", [1, 2, 4])
def test_encoder_reads_only_the_layers_it_was_trained_on(inputs):
    torch.manual_seed(0)
    enc = ObsEncoder(RoadEncoder(inputs), torch.device("cpu"))
    images = np.random.default_rng(0).integers(0, 256, (1, 4, 96, 144), np.uint8)
    other_depth = images.copy()
    other_depth[:, 1] = 0
    assert np.allclose(enc.encode(images), enc.encode(other_depth)) == (inputs == 1)


def test_obs_encoder_scales_pixels_to_one():
    model = RoadEncoder().eval()
    frames = np.random.default_rng(0).integers(0, 256, (3, 4, 96, 144), dtype=np.uint8)
    expected = model.encode(torch.from_numpy(frames).float() / 255).detach().numpy()
    np.testing.assert_allclose(ObsEncoder(model, torch.device("cpu")).encode(frames), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.slow
def test_train_smoke_resume_and_reload(tmp_path, monkeypatch):  # Review Focus 5
    import train

    save_encoder(tmp_path / "enc.pth")
    base = ["--num_envs", "2", "--num_steps", "16", "--total_steps", "32", "--eval_every", "0", "--track", "lighthouse",
            "--encoder_path", str(tmp_path / "enc.pth"), "--runs_dir", str(tmp_path), "--run_name", "r",
            "--quality", "ld"]
    train.main(train.parse_args(base))
    ck = load_checkpoint(tmp_path / "r" / "ppo-latest.pth", torch.device("cpu"))
    assert ck["global_step"] == 32 and ck["update"] == 1
    train.main(train.parse_args(base[:5] + ["64"] + base[6:] + ["--resume"]))
    ck = load_checkpoint(tmp_path / "r" / "ppo-latest.pth", torch.device("cpu"))
    assert ck["global_step"] == 64
    saves, real = [], torch.save
    monkeypatch.setattr(torch, "save", lambda data, path: (saves.append(data["global_step"]), real(data, path)))
    train.main(train.parse_args(base[:5] + ["128"] + base[6:] + ["--resume"]))
    assert saves == [128]  # not after every update
    train.main(train.parse_args(base[:5] + ["192"] + base[6:] + ["--resume", "--save_minutes", "0"]))
    assert saves == [128, 160, 192]
    _, encoder, policy = load_agent(tmp_path / "r" / "ppo-latest.pth", None, torch.device("cpu"))  # as eval.py and demo.py
    assert encoder.inputs == encoder.detail * 2 == 4 and policy.state_size > 0


def test_fresh_run_refuses_to_overwrite_checkpoints(tmp_path):  # final review (re-graded) Important
    import train

    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "ppo-latest.pth").write_bytes(b"old run")
    with pytest.raises(FileExistsError):
        train.main(train.parse_args(["--runs_dir", str(tmp_path), "--run_name", "r", "--encoder_path", str(tmp_path / "none.pth")]))
    assert (tmp_path / "r" / "ppo-latest.pth").read_bytes() == b"old run"


def test_collector_wipes_memory_between_episodes():
    torch.manual_seed(0)
    enc = ObsEncoder(RoadEncoder(), torch.device("cpu"))
    dim = ZDIM + STATE_DIM
    model = ActorCritic(dim)
    col = RolloutCollector(FakeVecEnv(), enc, model, 1, torch.device("cpu"))
    col.reset()
    buf = RolloutBuffer(6, 2, dim, state_size=model.state_size)
    col.collect(buf)
    assert buf.starts[:, 0].tolist() == [True, False, False, True, False, False]
    assert (buf.states[3] == 0).all() and (buf.states[2] != 0).any() and (buf.states[4] != 0).any()
    # what training recomputes equals what was recorded while driving
    _, values = model.evaluate(torch.from_numpy(buf.obs), torch.from_numpy(buf.states[0]), torch.from_numpy(buf.starts))
    np.testing.assert_allclose(values.detach().numpy(), buf.values, rtol=1e-4, atol=1e-5)


class CountingEnv(gym.Env):
    """Says how many steps it took, in the picture and in the state; env 0 is slow. Episodes last 5 + i steps."""

    observation_space = gym.spaces.Dict(
        image=gym.spaces.Box(0, 255, (4, 96, 144), np.uint8), state=gym.spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32))
    action_space = gym.spaces.MultiDiscrete([3, 3, 2, 2, 2, 2])

    def __init__(self, i):
        self.i, self.t = i, 0

    def _obs(self):
        return {"image": np.full((4, 96, 144), 10 * self.i + self.t, np.uint8), "state": np.full(STATE_DIM, 10 * self.i + self.t, np.float32)}

    def reset(self):
        self.t = 0
        return self._obs()

    def step(self, action):
        time.sleep(0.02 if self.i == 0 else 0.001)
        self.t += 1
        done = self.t == 5 + self.i
        return self._obs(), 10.0 * self.i + self.t, done, {"terminal": done}


@pytest.mark.parametrize("at_once", [None, 2])
def test_games_that_run_at_their_own_pace_keep_their_own_steps(at_once):
    torch.manual_seed(0)
    enc = ObsEncoder(RoadEncoder(), torch.device("cpu"))
    dim = 2 * ZDIM + STATE_DIM
    model = ActorCritic(dim)
    venv = SubprocVecEnv([functools.partial(CountingEnv, i) for i in range(4)], start_method="spawn")
    try:
        col = RolloutCollector(venv, enc, model, 2, torch.device("cpu"), at_once)
        col.reset()
        for update in range(2):  # the second one goes on where the first stopped
            buf = RolloutBuffer(16, 4, dim, state_size=model.state_size)
            col.collect(buf)
            for i in range(4):
                steps = [(update * 16 + t) % (5 + i) for t in range(16)]
                np.testing.assert_array_equal(buf.obs[:, i, -1], [10 * i + k for k in steps])
                np.testing.assert_array_equal(buf.rewards[:, i], [10 * i + k + 1 for k in steps])
                assert buf.starts[:, i].tolist() == [k == 0 for k in steps]
                assert buf.dones[:, i].tolist() == [k == 4 + i for k in steps]
            _, values = model.evaluate(torch.from_numpy(buf.obs), torch.from_numpy(buf.states[0]), torch.from_numpy(buf.starts))
            np.testing.assert_allclose(values.detach().numpy(), buf.values, rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose(buf.next_values[:-1], buf.values[1:])
    finally:
        venv.close()
