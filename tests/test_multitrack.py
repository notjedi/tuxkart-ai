"""Training on a mix of tracks: config sampling, per-track stats, warm starts."""
import pytest
import torch

from src.env import is_fixed_race
from src.model import ActorCritic
from src.rollout import _episode_stats
from src.utils import STK, Logger
from src.vae.model import SmallVAE

MIX = ["lighthouse", "zengarden", "hacienda"]


def test_race_config_draws_from_a_track_list():
    drawn = {STK.get_race_config(track=MIX, kart="tux").track for _ in range(60)}
    assert drawn == set(MIX)


def test_only_a_single_track_race_is_fixed():
    assert is_fixed_race({"track": "lighthouse", "kart": "tux", "reverse": False})
    assert is_fixed_race({"track": ["lighthouse"], "kart": "tux", "reverse": False})
    assert not is_fixed_race({"track": MIX, "kart": "tux", "reverse": False})
    assert not is_fixed_race({"track": "random", "kart": "tux", "reverse": False})
    assert not is_fixed_race({"track": "lighthouse", "kart": None, "reverse": False})
    assert not is_fixed_race({"track": "lighthouse", "kart": "tux", "reverse": None})


def test_episode_stats_carry_the_track():
    assert _episode_stats({"track": "zengarden", "progress": 0.5}, 10.0, 20)["track"] == "zengarden"


class RecordingWriter:
    def __init__(self):
        self.scalars = {}

    def add_scalar(self, tag, value, step):
        self.scalars[tag] = value


def test_logger_reports_progress_per_track():
    writer = RecordingWriter()
    episodes = [
        {"track": "lighthouse", "return": 10.0, "progress": 0.8, "length": 5, "finished": False, "reason": "Stuck"},
        {"track": "lighthouse", "return": 20.0, "progress": 0.6, "length": 5, "finished": False, "reason": "Stuck"},
        {"track": "zengarden", "return": 5.0, "progress": 0.1, "length": 5, "finished": False, "reason": "Stuck"},
    ]
    Logger(writer).log_episodes(episodes, 100)
    assert writer.scalars["tracks/lighthouse/progress"] == pytest.approx(0.7)
    assert writer.scalars["tracks/zengarden/progress"] == pytest.approx(0.1)
    assert writer.scalars["charts/episode_progress"] == pytest.approx(0.5)


def test_track_flag_accepts_a_list_or_random():
    import train

    assert train.parse_args(["--track", "lighthouse", "zengarden"]).track == ["lighthouse", "zengarden"]
    assert train.parse_args([]).track == ["lighthouse"]
    assert train.parse_args(["--track", "random"]).track == ["random"]


def test_pinned_envs_each_get_one_fixed_track_in_turn():
    import train

    race_args = {"track": MIX, "kart": "tux", "reverse": False}
    pinned = [train.env_race_args(race_args, env_id, pin_tracks=True) for env_id in range(6)]
    assert [a["track"] for a in pinned] == [[t] for t in MIX + MIX]
    assert all(is_fixed_race(a) for a in pinned)
    assert race_args["track"] == MIX


def test_unpinned_envs_keep_the_whole_mix():
    import train

    race_args = {"track": MIX, "kart": "tux", "reverse": False}
    assert train.env_race_args(race_args, 4, pin_tracks=False) == race_args


def test_random_track_cannot_be_pinned():
    import train

    with pytest.raises(ValueError, match="random"):
        train.env_race_args({"track": ["random"], "kart": "tux", "reverse": False}, 0, pin_tracks=True)


def test_pin_tracks_flag_defaults_off():
    import train

    assert train.parse_args([]).pin_tracks is False
    assert train.parse_args(["--track", *MIX, "--pin_tracks"]).pin_tracks is True


def test_init_from_copies_policy_weights_and_checks_the_vae(tmp_path):
    import train

    torch.save({"model": SmallVAE(64).state_dict(), "zdim": 64}, tmp_path / "vae.pth")
    torch.save({"model": SmallVAE(64).state_dict(), "zdim": 64}, tmp_path / "other_vae.pth")
    source = ActorCritic(351)
    torch.save({"model": source.state_dict(),
                "config": {"vae_sha256": train.vae_fingerprint(tmp_path / "vae.pth")}}, tmp_path / "ppo.pth")
    target = ActorCritic(351)
    train.init_model_from(target, tmp_path / "ppo.pth", tmp_path / "vae.pth", torch.device("cpu"))
    for a, b in zip(source.parameters(), target.parameters()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="different VAE"):
        train.init_model_from(target, tmp_path / "ppo.pth", tmp_path / "other_vae.pth", torch.device("cpu"))


def test_stick_episodes_flag_defaults_to_one():
    import train

    assert train.parse_args([]).stick_episodes == 1
    assert train.parse_args(["--stick_episodes", "4"]).stick_episodes == 4
