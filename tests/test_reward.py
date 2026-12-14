import gym
import numpy as np

from src.env import STKReward


class ScriptedEnv(gym.Env):
    """Yields infos from a scripted on-track pattern while the kart keeps moving forward."""

    observation_space = gym.spaces.Box(0, 255, (1,), np.uint8)
    action_space = gym.spaces.MultiDiscrete([2, 2, 3, 2, 2, 2])

    def __init__(self, on_track):
        self.on_track = list(on_track)
        self.t = 0

    def reset(self):
        self.t = 0
        return np.zeros(1, np.uint8)

    def step(self, action):
        info = dict(done=False, nitro=False, speed=20.0, powerup=0, position=3, jumping=False,
                    on_track=self.on_track[self.t], overall_distance=10.0 + 2.0 * self.t,
                    track_length=880.0, finish_time=0.0)
        self.t += 1
        return np.zeros(1, np.uint8), 0.0, False, info


def run(pattern):
    env = STKReward(ScriptedEnv(pattern), max_steps=10_000)
    env.reset()
    for step in range(len(pattern)):
        _, _, done, info = env.step(np.array([1, 0, 1, 0, 0, 0]))
        if done:
            return step, info["early_end_reason"]
    return None, None


def test_brief_off_track_moments_do_not_add_up():
    # 30 off-track steps in every 60: 300 off-track steps in total, never more than 30 in a row
    pattern = ([False] * 30 + [True] * 30) * 10
    assert run(pattern) == (None, None)


def test_long_off_track_stretch_ends_the_episode():
    pattern = [True] * 10 + [False] * 100
    step, reason = run(pattern)
    assert reason == "Outside track"
    assert step == 10 + STKReward.OUT_OF_TRACK_THRESHOLD  # ends on the first step past the limit
