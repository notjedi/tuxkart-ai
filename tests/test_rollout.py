import numpy as np
import pytest
import torch

from src.device import load_checkpoint
from src.features import STATE_DIM
from src.model import ActorCritic
from src.ppo import RolloutBuffer
from src.rollout import ObsEncoder, RolloutCollector
from src.vae.model import SmallVAE

OBS_DIM = 5 * 64 + STATE_DIM


class FakeVecEnv:
    """2 envs; every 3rd step env 0 is cut off (truncated) and env 1 terminates; both reset."""

    num_envs = 2

    def reset(self):
        self.t = 0
        return self._obs(0)

    def _obs(self, k):
        return {"image": np.full((2, 2, 96, 144), k, np.uint8), "state": np.full((2, STATE_DIM), k, np.float32)}

    def step(self, actions):
        self.t += 1
        done = self.t % 3 == 0
        infos = [{"truncated": done, "terminal": False}, {"truncated": False, "terminal": done}]
        if done:
            for info in infos:
                info["terminal_observation"] = {
                    "image": np.full((2, 96, 144), 200, np.uint8),
                    "state": np.zeros(STATE_DIM, np.float32),
                }
        return self._obs(0 if done else self.t), np.ones(2, np.float32), np.array([done, done]), infos


def test_collector_bootstraps_only_truncated_and_resets_stack():  # both envs done on one step
    torch.manual_seed(0)
    enc = ObsEncoder(SmallVAE(64), torch.device("cpu"))
    model = ActorCritic(OBS_DIM)
    col = RolloutCollector(FakeVecEnv(), enc, model, 5, torch.device("cpu"))
    col.reset()
    buf = RolloutBuffer(6, 2, OBS_DIM)
    stats = col.collect(buf)
    assert buf.dones[2].all() and buf.terminals[2].tolist() == [False, True]
    assert buf.next_values[2, 0] != pytest.approx(buf.values[3, 0])  # bootstrapped from terminal obs
    np.testing.assert_allclose(buf.next_values[:2], buf.values[1:3], rtol=1e-6)
    z0 = enc.encode(np.zeros((1, 2, 96, 144), np.uint8))[0]
    np.testing.assert_allclose(buf.obs[3, 0, : 5 * 64], np.tile(z0, 5), rtol=1e-5, atol=1e-6)
    assert len(stats) == 4
    assert {s["reason"] for s in stats} == {"time_limit", "unknown"}
    assert all(s["return"] == 3.0 and s["length"] == 3 for s in stats)


@pytest.mark.parametrize("inputs", [1, 2])
def test_encoder_reads_only_the_layers_it_was_trained_on(inputs):
    from src.road import RoadEncoder

    torch.manual_seed(0)
    enc = ObsEncoder(RoadEncoder(inputs), torch.device("cpu"))
    images = np.random.default_rng(0).integers(0, 256, (1, 2, 96, 144), np.uint8)
    other_depth = images.copy()
    other_depth[:, 1] = 0
    assert np.allclose(enc.encode(images), enc.encode(other_depth)) == (inputs == 1)


def test_obs_encoder_matches_vae_mu():
    vae = SmallVAE(64).eval()
    enc = ObsEncoder(vae, torch.device("cpu"))
    frames = np.random.default_rng(0).integers(0, 256, (3, 96, 144), dtype=np.uint8)
    expected = vae.encode(torch.from_numpy(frames).float().unsqueeze(1) / 255)[0].detach().numpy()
    np.testing.assert_allclose(enc.encode(frames), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["road_gru", "vae_mlp"])
def test_train_smoke_resume_and_reload(tmp_path, kind):  # Review Focus 5
    import train
    from src.road import RoadEncoder

    if kind == "road_gru":
        torch.save({"kind": "road", "model": RoadEncoder().state_dict()}, tmp_path / "enc.pth")
    else:
        torch.save({"model": SmallVAE(64).state_dict(), "zdim": 64}, tmp_path / "enc.pth")
    base = ["--num_envs", "2", "--num_steps", "16", "--total_steps", "32", "--eval_every", "0", "--track", "lighthouse",
            "--encoder_path", str(tmp_path / "enc.pth"), "--runs_dir", str(tmp_path), "--run_name", "r",
            "--quality", "ld", "--policy", kind.split("_")[1]]
    train.main(train.parse_args(base))
    ck = load_checkpoint(tmp_path / "r" / "ppo-latest.pth", torch.device("cpu"))
    assert ck["global_step"] == 32 and ck["update"] == 1
    train.main(train.parse_args(base[:5] + ["64"] + base[6:] + ["--resume"]))
    ck = load_checkpoint(tmp_path / "r" / "ppo-latest.pth", torch.device("cpu"))
    assert ck["global_step"] == 64
    encoder = train.load_encoder(ck["config"]["vae_path"], torch.device("cpu"))  # what eval.py and demo.py do
    assert type(encoder) is (RoadEncoder if kind == "road_gru" else SmallVAE)
    policy = train.load_policy(ck, encoder.zdim)
    assert (policy.state_size > 0) == (kind == "road_gru")


def test_resume_refuses_a_different_vae(tmp_path):  # final review Important 2
    import train

    torch.save({"model": SmallVAE(64).state_dict(), "zdim": 64}, tmp_path / "a.pth")
    torch.save({"model": SmallVAE(64).state_dict(), "zdim": 64}, tmp_path / "b.pth")
    ckpt = {"config": {"vae_sha256": train.vae_fingerprint(tmp_path / "a.pth")}}
    train.check_vae_match(ckpt, tmp_path / "a.pth")
    with pytest.raises(ValueError, match="different VAE"):
        train.check_vae_match(ckpt, tmp_path / "b.pth")


def test_fresh_run_refuses_to_overwrite_checkpoints(tmp_path):  # final review (re-graded) Important
    import train

    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "ppo-latest.pth").write_bytes(b"old run")
    with pytest.raises(FileExistsError):
        train.main(train.parse_args(["--runs_dir", str(tmp_path), "--run_name", "r", "--vae_path", str(tmp_path / "none.pth")]))
    assert (tmp_path / "r" / "ppo-latest.pth").read_bytes() == b"old run"


def test_collector_wipes_memory_between_episodes():
    from src.model import RecurrentActorCritic

    torch.manual_seed(0)
    enc = ObsEncoder(SmallVAE(64), torch.device("cpu"))
    dim = 64 + STATE_DIM
    model = RecurrentActorCritic(dim)
    col = RolloutCollector(FakeVecEnv(), enc, model, 1, torch.device("cpu"))
    col.reset()
    buf = RolloutBuffer(6, 2, dim, state_size=model.state_size)
    col.collect(buf)
    assert buf.starts[:, 0].tolist() == [True, False, False, True, False, False]
    assert (buf.states[3] == 0).all() and (buf.states[2] != 0).any() and (buf.states[4] != 0).any()
    # what training recomputes equals what was recorded while driving
    _, values = model.evaluate(torch.from_numpy(buf.obs), torch.from_numpy(buf.states[0]), torch.from_numpy(buf.starts))
    np.testing.assert_allclose(values.detach().numpy(), buf.values, rtol=1e-4, atol=1e-5)
