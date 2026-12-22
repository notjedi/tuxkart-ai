import os
import subprocess

import numpy as np
import pystk
import pytest
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.env import STKAgent
from src.features import STATE_DIM
from src.utils import STK, make_env

pytestmark = pytest.mark.slow
ARGS = dict(track="lighthouse", kart="tux", reverse=False)
GO = np.array([2, 1, 0, 0, 0, 0])


@pytest.fixture(autouse=True)
def _release_pystk():
    """A failed test must not leave pystk initialised for the next one."""
    yield
    try:
        pystk.clean()
    except Exception:
        pass


def test_reset_returns_dict_obs():
    env = make_env(0, "ld", ARGS)()
    obs = env.reset()
    assert obs["image"].shape == (4, 96, 144) and obs["image"].dtype == np.uint8
    assert obs["state"].shape == (STATE_DIM,)
    env.close()


def test_info_is_from_the_returned_frame():  # bug 4
    agent = STKAgent(STK.get_graphic_config("ld"), ARGS, 0)
    agent.reset()
    for _ in range(30):
        _, _, _, info = agent.step(GO)
    fresh = pystk.WorldState()
    fresh.update()
    assert info["overall_distance"] > 0
    assert info["overall_distance"] == pytest.approx(fresh.players[0].kart.overall_distance, abs=1.0)
    agent.close()


def test_reset_starts_a_new_race():
    env = make_env(0, "ld", ARGS)()
    env.reset()
    for _ in range(60):
        *_, info = env.step(GO)
    assert info["overall_distance"] > 20
    env.reset()
    assert env.unwrapped_agent.get_info()["overall_distance"] < 5
    env.close()


def _rss_mb() -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])
    return int(out) / 1024


def test_many_resets_do_not_leak():  # Review Focus 3
    agent = STKAgent(STK.get_graphic_config("ld"), ARGS, 0)
    try:
        rss = []
        for _ in range(3):
            for track in ("lighthouse", "zengarden", "hacienda"):  # full rebuilds
                agent.race_args["track"] = track
                agent.fixed_race = False
                agent.reset()
                agent.step(GO)
            agent.fixed_race = True
            for _ in range(10):  # in-place restarts
                agent.reset()
                agent.step(GO)
            rss.append(_rss_mb())
        assert rss[-1] - rss[0] < 50  # flat after the first cycle loads everything
    finally:
        agent.close()


def test_vec_env_truncates_and_auto_resets():
    venv = SubprocVecEnv(
        [make_env(i, "ld", ARGS, max_steps=20) for i in range(2)], start_method="spawn"
    )
    venv.reset()
    for _ in range(10):  # 20 sim steps = 10 decisions
        obs, _, dones, infos = venv.step(np.tile(GO, (2, 1)))
    assert dones.all()
    assert all(i["truncated"] and not i["terminal"] for i in infos)
    assert infos[0]["terminal_observation"]["image"].shape == (4, 96, 144)
    assert obs["image"].shape == (2, 4, 96, 144)
    venv.close()


@pytest.mark.parametrize("reverse", [False, True])
def test_ai_kart_heading_is_aligned(reverse):  # Review Focus 2
    agent = STKAgent(
        STK.get_graphic_config("ld"), {**ARGS, "reverse": reverse, "ai_controlled": True}, 0
    )
    agent.reset()
    cos = [agent.step(None)[3]["heading_cos"] for _ in range(300)]
    assert np.mean(cos) > 0.5
    agent.close()


def test_fixed_race_reset_is_fast():  # race.restart() instead of a full rebuild
    import time

    env = make_env(0, "ld", ARGS)()
    env.reset()
    for _ in range(30):
        env.step(GO)
    start = time.perf_counter()
    env.reset()
    assert time.perf_counter() - start < 0.2
    assert env.unwrapped_agent.get_info()["overall_distance"] < 5
    env.close()


@pytest.mark.parametrize("stick, builds", [(1, 4), (3, 1)])
def test_mixed_tracks_keep_one_race_for_stick_episodes(stick, builds):
    mix = dict(ARGS, track=["lighthouse", "zengarden"])
    env = make_env(0, "ld", mix, stick_episodes=stick)()
    env.reset()
    agent = env.unwrapped_agent
    built, start_new_race = [], agent._start_new_race
    agent._start_new_race = lambda: (built.append(1), start_new_race())
    for _ in range(4):
        env.reset()
        assert agent.get_info()["overall_distance"] < 5
    assert len(built) == builds
    env.close()


def test_restart_after_finishing_starts_a_clean_race():  # final review Important 3
    agent = STKAgent(STK.get_graphic_config("ld"), {**ARGS, "ai_controlled": True}, 0)
    agent.reset()
    for _ in range(3000):
        _, _, done, info = agent.step(None)
        if done:
            break
    assert info["finish_time"] > 0 and info["progress"] == 1.0
    agent.reset()
    for _ in range(50):
        _, _, done, info = agent.step(None)
        assert not done and info["finish_time"] == 0
    agent.close()


def test_speeds_match_how_the_kart_really_moves():
    """Forward speed follows the pedals, and steering right turns the kart to its right."""
    env = make_env(0, "ld", ARGS)()
    env.reset()
    kart = lambda: env.unwrapped_agent.state.players[0].kart
    for _ in range(12):
        before = np.array(kart().location)
        obs, _, _, info = env.step(GO)
    moved = np.linalg.norm((np.array(kart().location) - before)[[0, 2]]) / (2 * STK.STEP_SIZE)
    assert info["forward_speed"] == pytest.approx(moved, rel=0.15)
    assert obs["state"][18] == pytest.approx(info["forward_speed"] / 30) and obs["state"][20] > 0
    for _ in range(6):
        *_, info = env.step(np.array([1, 1, 0, 0, 0, 0]))
    coasting = info["forward_speed"]
    for _ in range(6):
        obs, *_, info = env.step(np.array([0, 1, 0, 0, 0, 0]))
    assert info["forward_speed"] < coasting - 3 and obs["state"][20] < 0
    env.close()


def test_reversing_from_the_grid_gains_nothing():
    env = make_env(0, "ld", dict(ARGS, track="xr591"))()
    env.reset()
    for _ in range(80):
        *_, done, info = env.step(np.array([0, 1, 0, 0, 0, 0]))
        assert info["progress"] < 0.05 and info["overall_distance"] < 10
        if done:
            break
    assert info["position"] == 5
    env.close()


def test_restart_forgets_the_previous_lap():
    """The game keeps the old distance until the kart crosses the line; we must not."""
    env = make_env(0, "ld", ARGS)()
    env.reset()
    first = env.unwrapped_agent.distances.copy()
    for _ in range(100):
        env.step(GO)
    env.reset()
    np.testing.assert_allclose(env.unwrapped_agent.distances, first, atol=1.0)
    assert env.unwrapped_agent.get_info()["position"] == 5  # last on the grid
    env.close()


def test_a_practice_rescue_waits_until_the_bird_lets_go():
    """The game undoes moving a kart that the bird still holds, so the kart would stay far away for longer."""
    np.random.seed(0)
    env = make_env(0, "ld", {**ARGS, "track": "fortmagma"}, starts={"lost": 1.0})()
    placed, pulled, seen = [], [], []
    try:
        env.reset()
        agent = env.unwrapped_agent
        place, advance = agent._place, agent._advance
        agent._place = lambda kart, *a, **k: (place(kart, *a, **k), placed.append(kart))

        def watch(action=None):
            before, moved = np.array(agent.state.players[0].kart.location), bool(placed)
            placed.clear()
            advance(action)
            if moved:
                pulled.append(np.linalg.norm(np.array(agent.state.players[0].kart.location) - before))

        agent._advance = watch
        for _ in range(12):  # the game takes only some of these karts far away
            env.reset()
            placed.clear()
            pulled.clear()
            for t in range(20):
                env.step(np.array([1, 1, 0, 0, 0, int(t == 2)]))
            seen += pulled
        assert len(seen) >= 2 and max(seen) < 3
    finally:
        env.close()


def test_a_broken_game_ends_the_episode_without_bad_numbers():
    env = make_env(0, "ld", ARGS)()
    try:
        env.reset()
        for _ in range(5):
            env.step(GO)
        agent = env.unwrapped_agent
        nan = float("nan")
        agent.state.set_kart_location(agent.state.karts[1].id, [nan] * 3, [0.0, 0.0, 0.0, 1.0], 0.0)
        obs, reward, done, info = env.step(GO)
        assert done and info["truncated"] and not info["terminal"] and info["broken"]
        assert np.isfinite(obs["state"]).all() and reward == 0 and info["summary"]
        old = agent.config
        obs = env.reset()
        assert agent.config is not old and np.isfinite(obs["state"]).all()  # a new race, not the broken one restarted
        assert not env.step(GO)[2]
    finally:
        env.close()


def test_a_kart_without_a_position_is_not_sound():
    from types import SimpleNamespace as NS

    kart = lambda x: NS(location=[x, 0, 0], front=[0, 0, 1], velocity=[0, 0, 0])
    sound = lambda *karts: STKAgent._sound(NS(state=NS(karts=karts)))
    assert sound(kart(1.0), kart(2.0)) and not sound(kart(1.0), kart(float("nan")))
