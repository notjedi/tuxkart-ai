"""SuperTuxKart gym environment (gym 0.21 API) built on pystk.

Wrapper stack built by `src.utils.make_env`:
    STKAgent -> STKEnv -> STKReward -> SkipFrame -> StateObservation

Runs inside game worker processes: numpy only, no torch.
"""
from typing import Optional

import gym
import numpy as np
import pystk
from gym.spaces import Box, Dict, MultiDiscrete

from src.features import STATE_DIM, encode_state, lap_progress, progress_term, to_gray
from src.geometry import TrackGeometry

ACTION_SPACE = [2, 2, 3, 2, 2, 2]  # acceleration, brake, steer, fire, drift, nitro
WARMUP_STEPS = 10
NITRO_PICKUP_RADIUS = 1.0


def is_fixed_race(race_args: dict) -> bool:
    """True when every race is identical (one track, one kart, one direction).

    Then a reset can use `race.restart()` (~3 ms) instead of rebuilding the race (~600 ms).
    """
    track = race_args.get("track")
    if isinstance(track, (list, tuple)):
        track = track[0] if len(track) == 1 else None
    return (
        track not in (None, "random")
        and race_args.get("kart") is not None
        and race_args.get("reverse", False) is not None
    )


class STKAgent:
    """Owns the pystk process state: one race at a time, restartable in place.

    :param graphics: `pystk.GraphicsConfig` (screen size sets the frame size)
    :param race_args: keyword arguments for `STK.get_race_config`; random fields are
        drawn again on every reset
    :param env_id: id used in logs
    :param stick_episodes: when races vary, keep each drawn race for this many episodes
        (restarting it in place) before drawing a new one; 1 draws every episode
    """

    def __init__(self, graphics: pystk.GraphicsConfig, race_args: dict, env_id: int = 0,
                 stick_episodes: int = 1):
        pystk.init(graphics)
        self.id = env_id
        self.race_args = dict(race_args)
        self.fixed_race = is_fixed_race(self.race_args)
        self.stick_episodes = max(1, int(stick_episodes))
        self._restarts_left = 0
        self.frame_shape = (graphics.screen_height, graphics.screen_width)
        self.race = None
        self.config = None
        self.state = pystk.WorldState()
        self.track = pystk.Track()
        self.action = pystk.Action()
        self.ai_controlled = False
        self.num_karts = 0
        self.track_length = 0.0
        self.geometry = None
        self.image = np.zeros(self.frame_shape, np.uint8)

    def _stop_race(self):
        if self.race is not None:
            self.race.stop()
            del self.race
            self.race = None

    def _set_action(self, action):
        # {acceleration, brake, steer, fire, drift, nitro}; brake only when not accelerating
        self.action.acceleration = float(action[0])
        self.action.brake = bool(max(0, action[1] - action[0]))
        self.action.steer = float(action[2] - 1)
        self.action.fire = bool(action[3])
        self.action.drift = bool(action[4])
        self.action.nitro = bool(action[5])
        self.action.rescue = False

    def _advance(self, action=None):
        if self.ai_controlled:
            self.race.step()
        else:
            if action is not None:
                self._set_action(action)
            self.race.step(self.action)
        self.state.update()
        self.image = to_gray(np.asarray(self.race.render_data[0].image))

    def reset(self) -> np.ndarray:
        if self.race is not None and (self.fixed_race or self._restarts_left > 0):
            self.race.restart()  # ~3 ms vs ~600 ms for a rebuild
            self._restarts_left -= 1
        else:
            self._start_new_race()
            self._restarts_left = self.stick_episodes - 1
        self._set_action([1, 0, 1, 0, 0, 0])
        for _ in range(WARMUP_STEPS):
            self._advance()
        return self.image

    def _start_new_race(self):
        from src.utils import STK

        self._stop_race()
        self.config = STK.get_race_config(**self.race_args)
        self.ai_controlled = (
            self.config.players[0].controller == pystk.PlayerConfig.Controller.AI_CONTROL
        )
        self.num_karts = self.config.num_kart
        self.race = pystk.Race(self.config)
        self.race.start()
        self.track.update()
        self.track_length = float(self.track.length)
        self.geometry = TrackGeometry(
            np.asarray(self.track.path_nodes), np.asarray(self.track.path_width)
        )

    def step(self, action=None):
        self._advance(action)
        info = self.get_info()
        return self.image, 0.0, info["done"], info

    def _near_nitro(self, location: np.ndarray) -> bool:
        nitro = (pystk.Item.Type.NITRO_SMALL, pystk.Item.Type.NITRO_BIG)
        for item in self.state.items:
            if item.type in nitro:
                if np.linalg.norm(location - np.asarray(item.location)) <= NITRO_PICKUP_RADIUS:
                    return True
        return False

    def get_info(self) -> dict:
        kart = self.state.players[0].kart
        location = np.asarray(kart.location, np.float64)
        pose = self.geometry.query(location, np.asarray(kart.front, np.float64))
        overall = [k.overall_distance for k in self.state.karts]
        position = 1 + sum(d > kart.overall_distance for d in overall)
        finish_time = float(kart.finish_time)
        return {
            "id": self.id,
            "track": self.config.track,
            "done": finish_time > 0,
            "finish_time": finish_time,
            "nitro": self._near_nitro(location),
            "jumping": bool(kart.jumping),
            "powerup": int(kart.powerup.type),
            "attachment": int(kart.attachment.type),
            "speed": float(np.linalg.norm(np.asarray(kart.velocity))),
            "position": int(position),
            "num_karts": self.num_karts,
            "overall_distance": max(0.0, float(kart.overall_distance)),
            "distance_down_track": float(kart.distance_down_track),
            "track_length": self.track_length,
            "progress": lap_progress(
                kart.overall_distance, finish_time, self.config.laps, self.track_length
            ),
            "offset": pose.offset,
            "half_width": pose.half_width,
            "on_track": pose.on_track,
            "heading_sin": pose.heading_sin,
            "heading_cos": pose.heading_cos,
        }

    def get_env_info(self) -> dict:
        c = self.config
        return {
            "id": self.id, "laps": c.laps, "track": c.track, "reverse": c.reverse,
            "num_kart": c.num_kart, "step_size": c.step_size, "difficulty": c.difficulty,
        }

    def close(self):
        self._stop_race()
        pystk.clean()


class STKEnv(gym.Env):
    """Gym wrapper around `STKAgent`. Observation: uint8 grayscale frame (H, W).

    Actions (MultiDiscrete):
        acceleration (0, 1), brake (0, 1), steer (-1, 0, 1), fire (0, 1), drift (0, 1), nitro (0, 1)
    """

    def __init__(self, agent: STKAgent):
        super().__init__()
        self.agent = agent
        self.observation_space = Box(0, 255, agent.frame_shape, np.uint8)
        self.action_space = MultiDiscrete(ACTION_SPACE)

    def step(self, action):
        if action is not None:
            assert self.action_space.contains(np.asarray(action)), f"Invalid action {action}"
        return self.agent.step(action)

    def reset(self):
        return self.agent.reset()

    def render(self, mode: str = "human"):
        return self.agent.image

    def get_info(self):
        return self.agent.get_info()

    def get_env_info(self):
        return self.agent.get_env_info()

    def close(self):
        self.agent.close()


class STKReward(gym.Wrapper):
    """Shaped reward, early-end rules and the episode step cap.

    Counters are in sim steps (SkipFrame wraps this, so 2 sim steps = 1 decision).
    Sets `info["terminal"]` (finish or early end) and `info["truncated"]` (step cap).
    """

    FINISH = 1
    POSITION = 0.5
    VELOCITY = 0.4
    COLLECT_POWERUP = 0.2
    USE_POWERUP = 0.2
    DRIFT = 0.2
    NITRO = 0.2
    EARLY_END = -1
    NO_MOVEMENT = -0.2
    OUT_OF_TRACK = -0.4
    BACKWARDS = -0.7
    JUMP = -0.3

    JUMP_THRESHOLD = 20
    BACKWARD_THRESHOLD = 50
    NO_MOVEMENT_THRESHOLD = 5
    OUT_OF_TRACK_THRESHOLD = 50  # consecutive sim steps (= 25 decisions, ~2.25 s of game time)
    STUCK_STEPS = 200  # = 100 decisions without 1 m of new progress
    STUCK_MIN_GAIN = 1.0

    def __init__(self, env: STKEnv, max_steps: int = 4000):
        super().__init__(env)
        self.max_steps = max_steps
        self._reset_counters()

    def _reset_counters(self):
        self.steps = 0
        self.backward = 0
        self.prevInfo = None
        self.total_jumps = 0
        self.no_movement = 0
        self.out_of_track_count = 0
        self.best_distance = 0.0
        self.since_progress = 0

    def reset(self, **kwargs):
        self._reset_counters()
        return self.env.reset(**kwargs)

    def _get_reward(self, action, info) -> float:
        reward = -0.02
        if self.prevInfo is None:
            self.prevInfo = info
        prev = self.prevInfo

        if action is not None:
            if action[5] and info["nitro"]:
                reward += self.NITRO
            if action[4] and info["speed"] > 10:
                reward += self.DRIFT
            if action[3] and info["powerup"]:
                reward += self.USE_POWERUP

        if info["done"]:
            reward += self.FINISH

        if info["position"] < prev["position"]:
            reward += self.POSITION
        elif info["position"] > prev["position"]:
            reward -= self.POSITION

        # agent might slow down and speed up again to farm this, hence the absolute term
        if info["speed"] > prev["speed"] + 1 or info["speed"] > 29:
            reward += self.VELOCITY

        if info["on_track"]:
            self.out_of_track_count = 0  # only a continuous stretch off the track ends an episode
        else:
            reward += self.OUT_OF_TRACK
            self.out_of_track_count += 1
            if self.out_of_track_count > self.OUT_OF_TRACK_THRESHOLD:
                info["early_end_reason"] = "Outside track"

        delta = info["overall_distance"] - prev["overall_distance"]
        if delta < 0:
            reward += self.BACKWARDS
            self.backward += 1
        elif delta == 0:
            self.no_movement += 1
        reward += progress_term(delta, info["track_length"])

        if self.no_movement >= self.NO_MOVEMENT_THRESHOLD:
            reward += self.NO_MOVEMENT
            self.no_movement = 0

        if info["powerup"] and not prev["powerup"]:
            reward += self.COLLECT_POWERUP

        if info["jumping"] and not prev["jumping"]:
            reward += self.JUMP
            self.total_jumps += 1

        if self.backward >= self.BACKWARD_THRESHOLD:
            info["early_end_reason"] = "Going backwards"
        if self.total_jumps > self.JUMP_THRESHOLD:
            info["early_end_reason"] = "Jump threshold reached"

        if info["overall_distance"] > self.best_distance + self.STUCK_MIN_GAIN:
            self.best_distance = info["overall_distance"]
            self.since_progress = 0
        else:
            self.since_progress += 1
            if self.since_progress >= self.STUCK_STEPS:
                info["early_end_reason"] = "Stuck"

        if info["early_end_reason"] is not None:
            reward += self.EARLY_END

        self.prevInfo = info
        return float(np.clip(reward, -5, 5))

    def step(self, action):
        state, _, _, info = self.env.step(action)
        self.steps += 1
        info["early_end_reason"] = None
        reward = self._get_reward(action, info)
        info["terminal"] = bool(info["done"] or info["early_end_reason"] is not None)
        info["truncated"] = bool(not info["terminal"] and self.steps >= self.max_steps)
        return state, reward, info["terminal"] or info["truncated"], info


class SkipFrame(gym.Wrapper):
    """Repeat each action for `skip` sim steps; reward is the mean over `skip`."""

    def __init__(self, env, skip: int):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        for _ in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            total_reward += reward
            if done:
                break
        return obs, total_reward / self._skip, done, info


class StateObservation(gym.Wrapper):
    """Return `{"image": uint8 frame, "state": encoded race facts}` observations."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = Dict(
            image=self.env.observation_space,
            state=Box(-np.inf, np.inf, (STATE_DIM,), np.float32),
        )
        self._zero_action = np.zeros(len(ACTION_SPACE), np.float32)

    @property
    def unwrapped_agent(self) -> STKAgent:
        return self.unwrapped.agent

    def _obs(self, frame, info, action) -> dict:
        prev = self._zero_action if action is None else np.asarray(action, np.float32)
        return {"image": frame, "state": encode_state(info, prev, self.unwrapped_agent.num_karts)}

    def reset(self, **kwargs):
        frame = self.env.reset(**kwargs)
        return self._obs(frame, self.unwrapped_agent.get_info(), None)

    def step(self, action):
        frame, reward, done, info = self.env.step(action)
        return self._obs(frame, info, action), reward, done, info
