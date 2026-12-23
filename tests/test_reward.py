from types import SimpleNamespace

import gym
import numpy as np
import pytest

from src.env import SkipFrame, STKReward

GO = np.array([2, 1, 0, 0, 0, 0])
IDLE = dict(position=3, on_track=True, done=False, finish_time=0.0, practice=False, start="grid", hits=0,
            items=dict(pickups=0, uses=0, hits=0), happened=set(), drifts=0, rescues=0, rescuing=False,
            boost=0, drift_time=0.0, burning=False, empty_nitro=False)
PRACTICE = dict(practice=True, start="bend")


class ScriptedEnv(gym.Env):
    """Replays a list of per-step info overrides; the kart moves 1 m forward per step by default."""

    observation_space = gym.spaces.Box(0, 255, (1,), np.uint8)
    action_space = gym.spaces.MultiDiscrete([3, 3, 2, 2, 2, 2])

    def __init__(self, script):
        self.script, self.t, self.distance = list(script), 0, 10.0

    def reset(self):
        self.t, self.distance = 0, 10.0
        return np.zeros(1, np.uint8)

    def step(self, action):
        step = dict(self.script[self.t])
        self.distance += step.pop("metres", 1.0)
        info = {**IDLE, "speed": 20.0, "overall_distance": self.distance, "track_length": 880.0,
                "race_length": 880.0, **step}
        self.t += 1
        return np.zeros(1, np.uint8), 0.0, info["done"], info


def play(script, action=GO):
    """Returns (rewards, last info)."""
    env = STKReward(ScriptedEnv(script), max_steps=10_000)
    env.reset()
    rewards = []
    for _ in script:
        _, r, done, info = env.step(action)
        rewards.append(r)
        if done:
            break
    return rewards, info


def test_driving_forward_earns_metres_minus_time():
    rewards, _ = play([{}, {}])
    assert rewards[1] == pytest.approx(STKReward.PROGRESS * 1.0 + STKReward.TIME)


def test_faster_lap_scores_higher_over_the_same_distance():
    slow, _ = play([{"metres": 0.5}] * 100)
    fast, _ = play([{"metres": 1.0}] * 50)
    assert sum(fast[1:]) > sum(slow[2:])


def test_the_same_ground_is_paid_only_once():
    back_and_forth = [{}, {"metres": -3.0}, {"metres": 3.0}, {"metres": -3.0}, {"metres": 3.0}]
    _, info = play(back_and_forth + [{"done": True, "finish_time": 9.0}])
    assert info["summary"]["reward_parts"]["progress"] == pytest.approx(STKReward.PROGRESS * 1.0)


def test_driving_on_after_a_lap_the_game_did_not_count_earns_nothing():
    """After a cut the game may not end the race at the line; a second lap must not be paid."""
    rewards, info = play([{"metres": 868.0}, {}] + [{}] * 300)
    assert info["early_end_reason"] == "Stuck"
    assert max(rewards[5:]) <= STKReward.TIME


def test_backing_up_is_forgiven_once_the_kart_reaches_new_ground():
    """Backing off a wall now and then is not driving the wrong way, however long the lap."""
    recover = [{"metres": -0.1}] * 20 + [{"metres": 1.0}] * 5
    _, info = play([{}] + recover * 6)
    assert info["early_end_reason"] is None


def test_driving_the_wrong_way_ends_the_episode():
    wrong_way = ([{"metres": -0.5}] * 5 + [{"metres": 0.2}]) * 20  # small moves forward do not help
    _, info = play([{}] * 5 + wrong_way)
    assert info["early_end_reason"] == "Going backwards"


def test_standing_still_loses_points():
    assert play([{}, {"metres": 0.0}])[0][1] < 0


@pytest.mark.parametrize("button", [2, 3, 4])  # fire, drift, nitro
def test_buttons_earn_nothing_by_themselves(button):
    pressed = GO.copy()
    pressed[button] = 1
    assert play([{}, {}], pressed)[0] == play([{}, {}])[0]


def test_place_changes_cancel_out():
    base = sum(play([{}] * 3)[0])
    assert play([{}, {"position": 2}])[0][1] - play([{}, {}])[0][1] == pytest.approx(STKReward.PLACE)
    assert sum(play([{}, {"position": 2}, {}])[0]) == pytest.approx(base)  # pass and be passed


def test_places_count_only_once_the_race_is_under_way():  # everyone is tied on the grid
    env = ScriptedEnv([{"position": 1, "metres": 0.0}, {"position": 5}, {"position": 5, "metres": 20.0}, {"position": 4}])
    env.reset = lambda: setattr(env, "distance", 0.0) or np.zeros(1, np.uint8)
    wrapped = STKReward(env)
    wrapped.reset()
    env.distance = 0.0
    for _ in range(4):
        wrapped.step(GO)
    assert wrapped.parts["place"] == pytest.approx(STKReward.PLACE)


def test_finishing_first_beats_finishing_last():
    def finish(place):
        end = {"position": place, "done": True, "finish_time": 50.0}
        return play([{"position": place}, end])[0][1]

    scores = [finish(p) for p in range(1, 6)]
    assert scores[0] > scores[1] > scores[2] > scores[3] == scores[4]
    assert scores[4] > STKReward.FINISH * 0.9  # finishing last still pays, and is not clipped
    assert scores[0] - scores[4] == pytest.approx(STKReward.PODIUM[1])


def test_off_track_and_backwards_cost_points():
    plain = play([{}, {}])[0][1]
    assert play([{}, {"on_track": False}])[0][1] == pytest.approx(plain + STKReward.OFF_TRACK)
    assert play([{}, {"metres": -1.0}])[0][1] == pytest.approx(STKReward.BACKWARDS + STKReward.TIME)


def test_brief_off_track_moments_do_not_add_up():
    pattern = ([{"on_track": False}] * 30 + [{}] * 30) * 10
    assert play(pattern)[1]["early_end_reason"] is None


def test_long_off_track_stretch_ends_the_episode():
    rewards, info = play([{}] * 10 + [{"on_track": False}] * 300)
    assert info["early_end_reason"] == "Outside track"
    assert len(rewards) - 1 == 10 + STKReward.OUT_OF_TRACK_THRESHOLD
    assert rewards[-1] < STKReward.EARLY_END * 0.9


def test_there_is_time_to_drive_back_onto_the_road():
    _, info = play([{}] * 10 + [{"on_track": False}] * 140 + [{}] * 10)  # 6.3 s off the road
    assert info["early_end_reason"] is None


def test_stuck_kart_ends_the_episode():
    assert play([{"metres": 0.0}] * 300)[1]["early_end_reason"] == "Stuck"


def test_last_info_carries_an_episode_summary_that_adds_up():
    script = [{}] * 5 + [{"on_track": False}] * 5 + [{"done": True, "finish_time": 9.0, "position": 1}]
    rewards, info = play(script)
    summary = info["summary"]
    assert sum(summary["reward_parts"].values()) == pytest.approx(sum(rewards))
    assert summary["reward_parts"]["finish"] == pytest.approx(STKReward.FINISH + STKReward.PODIUM[1])
    assert summary["mean_speed"] == pytest.approx(20.0)
    assert summary["off_track_share"] == pytest.approx(5 / 11)
    assert summary["action_share"]["accelerate"] == 1.0 and summary["action_share"]["drift"] == 0.0


def test_skip_frame_adds_up_rewards():
    env = SkipFrame(STKReward(ScriptedEnv([{}] * 4)), 2)
    env.reset()
    env.step(GO)
    assert env.step(GO)[1] == pytest.approx(2 * (STKReward.PROGRESS + STKReward.TIME))


def test_a_real_hit_pays_and_pressing_fire_does_not():
    gain = play([{}, {"hits": 1}])[0][1] - play([{}, {}])[0][1]
    assert gain == pytest.approx(STKReward.HIT)


def test_practice_is_cut_off_without_a_finish_bonus():
    _, info = play([PRACTICE] * 5 + [{**PRACTICE, "done": True, "finish_time": 9.0}])
    assert info["truncated"] and not info["terminal"] and "finish" not in info["summary"]["reward_parts"]
    assert info["finish_time"] == 0.0 and info["summary"]["start"] == "bend"
    _, info = play([PRACTICE] * 600)
    assert info["truncated"] and info["summary"]["reward_parts"]["time"] == pytest.approx(STKReward.TIME * STKReward.PRACTICE_STEPS)


def test_bananas_cost_and_passing_the_bomb_pays():
    base = play([{}, {}])[0][1]
    assert play([{}, {"happened": {"bananas"}}])[0][1] - base == pytest.approx(STKReward.BANANA)
    assert play([{}, {"happened": {"bombs_passed"}}])[0][1] - base == pytest.approx(STKReward.PASS_BOMB)


def extra(**step):
    """What one step earns more than plain driving."""
    return play([{}, step])[0][1] - play([{}, {}])[0][1]


def test_boxes_and_nitro_pay_and_missing_a_row_of_boxes_costs_less():
    assert extra(items=dict(pickups=1, uses=0, hits=0)) == pytest.approx(STKReward.BOX)
    assert extra(happened={"nitro"}) == pytest.approx(STKReward.NITRO)
    assert extra(happened={"missed_boxes"}) == pytest.approx(STKReward.MISSED_BOX)
    assert 0 < -STKReward.MISSED_BOX < STKReward.BOX


def test_a_shot_costs_and_only_a_hit_makes_up_for_it():
    assert extra(happened={"shots"}) == pytest.approx(STKReward.SHOT) and STKReward.SHOT < 0
    assert STKReward.HIT + STKReward.SHOT == pytest.approx(2.0)


def test_nitro_pays_while_it_burns_and_an_empty_tank_costs_a_little():
    assert extra(burning=True) == pytest.approx(STKReward.BURN)
    assert extra(empty_nitro=True) == pytest.approx(STKReward.EMPTY_NITRO)


def test_calling_the_bird_in_the_air_above_the_road_costs():
    assert extra(happened={"air_rescues"}, rescues=1, rescuing=True) == pytest.approx(STKReward.AIR_RESCUE)


def drift(steps, boost, **step):
    return [{}] + [{"drift_time": 0.045 * (i + 1), **step} for i in range(steps)] + [{"boost": boost, **step}]


def drift_pay(script):
    return play(script + [{"done": True, "finish_time": 9.0}])[1]["summary"]["reward_parts"].get("boost", 0.0)


def test_a_long_drift_pays_more_than_three_short_ones():
    short, long = drift_pay(drift(24, 1)), drift_pay(drift(68, 2))
    assert short == pytest.approx(STKReward.BOOST[1]) and long == pytest.approx(STKReward.BOOST[2])
    assert long > 3 * short


def test_drifting_without_getting_anywhere_or_off_the_road_pays_nothing():
    assert drift_pay(drift(24, 1, metres=0.05)) == 0  # circles
    assert drift_pay(drift(68, 2, metres=0.2)) == 0
    assert drift_pay(drift(24, 1, on_track=False)) == 0
    assert drift_pay(drift(10, 0)) == 0


def test_a_rescue_costs_only_time_and_ground():
    lost = [{"on_track": False}] * 140
    carried = [{"rescuing": True, "rescues": 1, "metres": -1.0, "on_track": False}] * 28
    back = [{"rescues": 1}] * 40
    rewards, info = play(lost + carried + back)
    assert info["early_end_reason"] is None  # the clock for being off the road starts again
    assert set(np.round(rewards[140:168], 6)) == {STKReward.TIME}
    assert rewards[168] == pytest.approx(STKReward.TIME)  # ground already covered earns nothing


def test_rescues_put_off_being_stuck_but_not_forever():
    still = lambda n: [{"metres": 0.0, "rescues": n}]
    _, info = play(still(0) * 100 + still(1) * 250)
    assert info["early_end_reason"] is None
    script = [step for n in range(100) for step in still(n) * 70]
    rewards, info = play(script)
    assert info["early_end_reason"] == "Stuck" and len(rewards) <= 3 * STKReward.STUCK_STEPS + 2


def test_only_the_last_step_of_a_decision_is_drawn():
    env, drawn = ScriptedEnv([{}, {}]), []
    env.agent = SimpleNamespace(draw=True)
    step = env.step
    env.step = lambda action: (drawn.append(env.agent.draw), step(action))[1]
    SkipFrame(env, 2).step(None)
    assert drawn == [False, True] and env.agent.draw


def test_a_sector_pays_by_its_time_and_needs_the_race_clock():
    from src.sectors import targets

    race = dict(track="lighthouse", reverse=False, difficulty=1)
    goal = targets(**race)[1]

    def second_sector(seconds):  # 88 to 176 m in 88 steps
        script = [{**race, "metres": 0.0, "time": 5.0}] + [{**race, "metres": 1.0, "time": 5.0 + seconds * i / 88} for i in range(1, 180)]
        return play(script + [{**race, "done": True, "finish_time": 99.0, "time": 99.0}])[1]["summary"]

    on, slow = second_sector(goal), second_sector(goal * 1.2)
    assert on["sectors"][1] == pytest.approx(1.0, abs=0.01) and slow["sectors"][1] == pytest.approx(1.2, abs=0.01)
    assert on["reward_parts"]["sector"] > slow["reward_parts"]["sector"] > 0
