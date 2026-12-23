"""Item practice starts and the bonus for items that really hit a rival."""
import numpy as np
import pytest

from src.features import BOWLING, SWATTER, HitDetector

NONE, PARACHUTE_ITEM = 9, 9  # attachment "nothing"; powerup "parachute"


class Scene:
    """Me at the origin driving to +z at 15 m/s, one rival ahead."""

    def __init__(self, rival=(0, 0, 15.0)):
        self.detector, self.powerups = HitDetector(), [0, 0]
        self.where, self.speed = np.array([[0, 0, 0], rival], float), np.array([[0, 0, 15.0], [0, 0, 14.0]])
        self.attachments, self.total = [NONE, NONE], 0

    def step(self, fire=False, blown_up=False, rescued=False, n=1):
        for _ in range(n):
            if blown_up or rescued:
                self.where[1, 1] += 0.3 if blown_up else 0.07  # the speed the game reports stays frozen
            else:
                self.speed[1, 2] += 0.01
                self.where[1] += self.speed[1] * 0.045
            self.where[0] += self.speed[0] * 0.045
            self.speed[0, 2] += 0.01
            self.total += self.detector.update(0, fire, self.powerups, self.attachments, self.speed, self.where, np.array([0, 0, 1.0]))
        return self

    def shoot(self, item=BOWLING):
        self.powerups[0] = item
        self.step()
        self.step(fire=True)
        self.powerups[0] = 0
        return self


def test_bowling_ball_that_blows_up_the_kart_ahead_counts_once():
    s = Scene().shoot().step(n=15).step(blown_up=True, n=30).step(n=40)
    assert s.total == 1 and s.detector.uses == 1


def test_a_shot_that_misses_earns_nothing():
    assert Scene().shoot().step(n=100).total == 0


def test_only_items_we_can_judge_count_as_shots():
    for item, shots in ((BOWLING, 1), (2, 1), (PARACHUTE_ITEM, 1), (10, 1), (SWATTER, 1), (5, 0), (1, 0), (4, 0)):
        assert Scene().shoot(item).step(n=5).detector.shots == shots  # not plunger, gum, zipper


def test_a_crash_we_did_not_cause_earns_nothing():
    assert Scene().step(n=10).step(blown_up=True, n=30).total == 0
    assert Scene().shoot().step(n=100).step(blown_up=True, n=30).total == 0  # long after the shot


def test_a_rescued_kart_is_not_a_hit():
    assert Scene().shoot().step(n=10).step(rescued=True, n=30).total == 0


def test_no_credit_when_a_rival_fired_too():
    s = Scene()
    s.powerups[1] = BOWLING
    s.shoot().step(n=3)
    s.powerups[1] = 0
    assert s.step(n=5).step(blown_up=True, n=30).total == 0


def test_no_credit_for_karts_behind_or_far_away():
    assert Scene(rival=(0, 0, -20.0)).shoot().step(n=5).step(blown_up=True, n=30).total == 0
    assert Scene(rival=(0, 0, 90.0)).shoot().step(n=5).step(blown_up=True, n=30).total == 0


def test_parachute_item_counts_when_a_rival_gets_one():
    s = Scene().shoot(PARACHUTE_ITEM)
    s.attachments[1] = 0
    assert s.step(n=20).total == 1
    s = Scene().step(n=5)
    s.attachments[1] = 0  # drove over a banana
    assert s.step(n=20).total == 0


@pytest.mark.slow
@pytest.mark.parametrize("track", ["lighthouse", "volcano_island"])
def test_item_starts_give_items_and_sane_rewards(track):
    from src.utils import make_env

    np.random.seed(0)
    env = make_env(0, "ld", dict(track=track, kart="tux", reverse=False), starts={"item": 1.0})()
    got = 0
    try:
        for _ in range(8):
            env.reset()
            start, rewards, done, steps = env.unwrapped_agent.get_info(), 0.0, False, 0
            assert start["practice"] and start["heading_cos"] > 0.7 and 1 <= start["position"] <= 5
            agent = env.unwrapped_agent
            ahead = [(spot - start["overall_distance"]) % agent.track_length for kind in agent.places["item"] for spot, _ in kind]
            assert min(ahead) < 20  # metres to the next item
            attached = False
            while not done:
                action = [2, 1 + int(np.sign(_steer(env.unwrapped_agent))), 0, 0, 0, 0]
                _, reward, done, info = env.step(np.array(action))
                rewards, steps = rewards + reward, steps + 1
                attached |= info["attachment"] != NONE
            s = info["summary"]
            got += s["items"]["pickups"] > 0 or s["items"]["nitro"] > 0 or attached
            assert s["start"] == "item" and "finish" not in s["reward_parts"]
            assert steps <= 130 and (info["truncated"] or info["early_end_reason"])
            driven = info["overall_distance"] - start["overall_distance"]
            assert -30 < driven < 30 * steps * 0.09
            assert s["reward_parts"]["progress"] == pytest.approx(0.05 * max(driven, 0), abs=1.5)
    finally:
        env.close()
    assert got >= 3  # this driver keeps to the middle and misses what lies at the edge


@pytest.mark.slow
def test_no_item_starts_by_default():
    from src.utils import make_env

    env = make_env(0, "ld", dict(track="lighthouse", kart="tux", reverse=False))()
    try:
        for _ in range(5):
            env.reset()
            info = env.unwrapped_agent.get_info()
            assert not info["practice"] and info["overall_distance"] < 5
    finally:
        env.close()


def _steer(agent):
    from src.road import RoadPath

    if getattr(agent, "_road", None) is None:
        agent._road = RoadPath(np.asarray(agent.track.path_nodes), np.asarray(agent.track.path_width))
    kart = agent.state.players[0].kart
    where, front = np.array(kart.location), np.array(kart.front)
    aim = agent._road.ahead(agent.geometry.query(where, front).segment, where, (9.0,))[0] - where
    f = front - where
    angle = np.arctan2(aim[0] * f[2] - aim[2] * f[0], aim[0] * f[0] + aim[2] * f[2])
    return 0 if abs(angle) < 0.06 else angle


def test_holding_fire_is_one_shot():
    s = Scene()
    s.powerups[0] = BOWLING  # several balls: the game keeps showing the item
    s.step().step(fire=True, n=100)
    assert s.detector.uses == 1
    assert s.step(fire=True, blown_up=True, n=30).total == 0  # 100 steps after the only real shot


@pytest.mark.slow
def test_a_lost_kart_is_rescued_to_where_it_left_the_road():
    from src.utils import make_env

    np.random.seed(0)
    env = make_env(0, "ld", dict(track="sandtrack", kart="tux", reverse=False), starts={"lost": 1.0})()
    try:
        for _ in range(6):
            env.reset()
            agent = env.unwrapped_agent
            assert agent.start == "lost"
            for t in range(20):
                if t == 2:
                    left = agent.last_on_track
                *_, done, info = env.step(np.array([1, 1, 0, 0, 0, int(t == 2)]))
                assert not done
            assert info["rescues"] == 1 and not info["rescuing"] and info["on_track"]
            assert abs(info["overall_distance"] - left) < 25  # the game itself would go hundreds of metres back
    finally:
        env.close()


@pytest.mark.slow
def test_bomb_starts_hand_out_a_bomb_and_bend_starts_reach_drifting_speed():
    from src.utils import make_env

    np.random.seed(0)
    env = make_env(0, "ld", dict(track="snowmountain", kart="tux", reverse=False), starts={"bomb": 1.0})()
    try:
        for _ in range(5):
            obs = env.reset()
            info = env.unwrapped_agent.get_info()
            assert info["start"] == "bomb" and info["attachment"] == 2 and obs["state"][28] > 2
            assert info["rival_near"] > 0.5  # somebody to pass it to
        env.unwrapped_agent.starts = {"bend": 1.0}
        env.reset()
        for _ in range(12):
            *_, info = env.step(np.array([2, 1, 0, 0, 0, 0]))
        assert info["start"] == "bend" and info["speed"] > 9
    finally:
        env.close()


def swat(speeds, gap=3.0, swatter=True):
    """The rival, `gap` metres away, goes through these speeds while we hold the swatter out."""
    s = Scene(rival=(0, 0, gap))
    s.attachments[0] = 3 if swatter else NONE
    s.step(n=3)
    for v in speeds:
        s.speed[1, 2] = v - 0.01  # `step` adds it
        s.where[0] = s.where[1] - np.array([0, 0, gap])
        s.step()
    return s.total


def test_a_swatted_rival_counts_once():
    assert swat([17.0, 17.0, 11.667] + [10.0] * 20) == 1
    assert swat([18.6, 11.083] + [9.5] * 20) == 1  # a slower kart


def test_a_rival_that_slows_down_for_another_reason_is_not_swatted():
    assert swat([17.0, 11.667] + [10.0] * 20, swatter=False) == 0
    assert swat([17.0, 11.667] + [10.0] * 20, gap=15.0) == 0
    assert swat([17.0, 14.0, 12.0, 10.0, 10.0, 10.0]) == 0  # brakes
    assert swat([17.0, 11.667, 10.0, 8.6, 7.5]) == 0
