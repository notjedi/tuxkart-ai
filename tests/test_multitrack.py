"""Training on a mix of tracks: config sampling, per-track stats, warm starts."""
import numpy as np
import pytest
import torch

from src.env import is_fixed_race
from src.features import ACTION_SPACE, STATE_DIM
from src.model import ActorCritic
from src.rollout import _episode_stats
from src.utils import STK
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


def test_episode_stats_say_which_way_the_track_was_driven():
    assert _episode_stats({"track": "zengarden", "reverse": True}, 10.0, 20)["reverse"] is True
    assert _episode_stats({"track": "zengarden"}, 10.0, 20)["reverse"] is False


def test_evaluation_always_races_forward():
    import train

    race_args = {"track": MIX, "kart": "tux", "reverse": None}
    assert train.eval_race_args(race_args) == {**race_args, "reverse": False}
    assert race_args["reverse"] is None


@pytest.mark.slow
def test_a_pinned_env_drives_its_track_both_ways():
    from src.utils import make_env

    np.random.seed(0)
    env = make_env(0, "ld", {"track": ["lighthouse"], "kart": "tux", "reverse": None}, 40, stick_episodes=2)()
    try:
        seen = []
        for _ in range(12):
            env.reset()
            done = False
            while not done:
                _, _, done, info = env.step(np.array([2, 1, 0, 0, 0]))
            seen.append(info["reverse"])
            assert info["heading_cos"] > 0.5
    finally:
        env.close()
    assert set(seen) == {True, False}
    assert seen[::2] == seen[1::2]  # direction changes only between groups of 2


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


def test_pin_tracks_flag_defaults_off():
    import train

    assert train.parse_args([]).pin_tracks is False
    assert train.parse_args(["--track", *MIX, "--pin_tracks"]).pin_tracks is True


def test_init_from_copies_policy_weights_and_checks_the_vae(tmp_path):
    import train

    torch.save({"model": SmallVAE(64).state_dict(), "zdim": 64}, tmp_path / "vae.pth")
    torch.save({"model": SmallVAE(64).state_dict(), "zdim": 64}, tmp_path / "other_vae.pth")
    source = ActorCritic(5 * 64 + STATE_DIM)
    torch.save({"model": source.state_dict(),
                "config": {"vae_sha256": train.vae_fingerprint(tmp_path / "vae.pth"),
                           "state_dim": STATE_DIM, "action_space": list(ACTION_SPACE)}}, tmp_path / "ppo.pth")
    target = ActorCritic(5 * 64 + STATE_DIM)
    train.init_model_from(target, tmp_path / "ppo.pth", tmp_path / "vae.pth", torch.device("cpu"))
    for a, b in zip(source.parameters(), target.parameters()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="different VAE"):
        train.init_model_from(target, tmp_path / "ppo.pth", tmp_path / "other_vae.pth", torch.device("cpu"))


def test_stick_episodes_flag_defaults_to_one():
    import train

    assert train.parse_args([]).stick_episodes == 1
    assert train.parse_args(["--stick_episodes", "4"]).stick_episodes == 4


@pytest.mark.slow
@pytest.mark.parametrize("track, reverse", [("zengarden", True), ("abyss", True), ("snowtuxpeak", False)])
def test_our_rules_let_the_game_ai_finish(track, reverse):
    """The game's own distance freezes or jumps on some reversed tracks; good laps used to end as "Stuck"."""
    from src.utils import make_env

    race_args = {"track": [track], "kart": "tux", "reverse": reverse, "ai_controlled": True}
    env = make_env(0, "ld", race_args, max_steps=5000)()
    try:
        env.reset()
        done = False
        while not done:
            _, _, done, info = env.step(None)
        assert info["early_end_reason"] is None and info["finish_time"] > 0
        assert info["overall_distance"] == pytest.approx(info["race_length"], abs=5)
    finally:
        env.close()
