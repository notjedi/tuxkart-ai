"""SuperTuxKart gym environment (gym 0.21 API) built on pystk.

Wrapper stack built by `src.utils.make_env`:
    STKAgent -> STKEnv -> STKReward -> SkipFrame -> StateObservation

Runs inside game worker processes: numpy only, no torch.
"""

import gym
import numpy as np
import pystk
from gym.spaces import Box, Dict, MultiDiscrete

from src.features import (
    ACCELERATE,
    ACTION_SPACE,
    HitDetector,
    NEUTRAL_ACTION,
    PathDistance,
    STATE_DIM,
    action_to_controls,
    encode_state,
    lap_progress,
    local_velocity,
    picture,
    progress_term,
)
from src.geometry import TrackGeometry
from src.items import kind_of
from src.utils import STK

WARMUP_STEPS = 10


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
    :param item_starts: share of episodes that start just before an item box or banana, with the
        rivals around ("practice"); the rest start on the grid
    """

    def __init__(self, graphics: pystk.GraphicsConfig, race_args: dict, env_id: int = 0,
                 stick_episodes: int = 1, item_starts: float = 0.0):
        pystk.init(graphics)
        self.id = env_id
        self.race_args = dict(race_args)
        self.fixed_race = is_fixed_race(self.race_args)
        self.stick_episodes = max(1, int(stick_episodes))
        self._restarts_left = 0
        self.detail = graphics.screen_height // STK.HEIGHT
        self.frame_shape = (4, STK.HEIGHT, STK.WIDTH)  # see `picture`
        self.race = None
        self.config = None
        self.state = pystk.WorldState()
        self.track = pystk.Track()
        self.action = pystk.Action()
        self.ai_controlled = False
        self.num_karts = 0
        self.track_length = 0.0
        self.geometry = None
        self.tracker = None
        self.distances = None
        self.item_starts = item_starts
        self.item_places = []
        self.practice = False
        self.hits = HitDetector()
        self.new_hits = 0
        self.image = np.zeros(self.frame_shape, np.uint8)

    def stop_race(self):
        if self.race is not None:
            self.race.stop()
            del self.race
            self.race = None

    def _set_action(self, action):
        for name, value in action_to_controls(action).items():
            setattr(self.action, name, value)
        self.action.rescue = False

    def _advance(self, action=None):
        if self.ai_controlled:
            self.race.step()
        else:
            if action is not None:
                self._set_action(action)
            self.race.step(self.action)
        self.state.update()
        self._track_distances()
        view = self.race.render_data[0]
        self.image = picture(np.asarray(view.image), np.asarray(view.depth), self.detail)

    def _track_distances(self):
        karts = self.state.karts
        self.distances = self.tracker.update([k.location for k in karts])
        me = self._me()
        nose = np.asarray(karts[me].front, np.float64) - np.asarray(karts[me].location, np.float64)
        self.new_hits = self.hits.update(
            me, bool(self.action.fire), [int(k.powerup.type) for k in karts], [int(k.attachment.type) for k in karts],
            [k.velocity for k in karts], [k.location for k in karts], nose / max(np.linalg.norm(nose), 1e-8),
        )

    def _me(self) -> int:
        return [k.id for k in self.state.karts].index(self.state.players[0].kart.id)

    def reset(self) -> np.ndarray:
        if self.race is not None and (self.fixed_race or self._restarts_left > 0):
            self.race.restart()  # ~3 ms vs ~600 ms for a rebuild
            self._restarts_left -= 1
        else:
            self._start_new_race()
            self._restarts_left = self.stick_episodes - 1
        self._set_action((ACCELERATE, 1, 0, 0, 0))
        self.tracker = PathDistance(self.geometry, self._path_ends, self.track_length)
        self.practice = bool(self.item_places) and np.random.random() < self.item_starts
        warmup = WARMUP_STEPS
        if self.practice:
            for _ in range(3):
                self._advance()
            self._move_to_item()
            warmup = 5
        for _ in range(warmup):
            self.hits = HitDetector()  # nothing before the first decision counts
            self._advance()
        return self.image

    def find_items(self) -> dict:
        """Boxes, nitro and bananas on the road, each as a list of (metres along the track, side -1 to 1)."""
        places, nodes = {"box": [], "nitro": [], "banana": []}, self.geometry.path_nodes
        for item in self.state.items:
            kind, at = kind_of(item), np.asarray(item.location, np.float64)
            pose = self.geometry.query(at, at + 1.0)
            start, end = nodes[pose.segment]
            t = float(np.clip((at - start) @ (end - start) / max((end - start) @ (end - start), 1e-9), 0, 1))
            if kind and pose.on_track and abs(at[1] - (start + t * (end - start))[1]) < 3:
                along = self._path_ends[pose.segment, 0] + t * np.ptp(self._path_ends[pose.segment])
                side = -pose.offset / max(pose.half_width, 1e-6)
                if np.linalg.norm(self._spot(along - 7.5, side)[0] - at) < 12:  # else the path jumps here
                    places[kind].append((along, side))
        return places

    def _spot(self, distance: float, side: float) -> tuple:
        """(position, direction) `distance` metres along the track, `side` (-1 to 1) across it."""
        distance = distance % self.track_length
        inside = (self._path_ends[:, 0] <= distance) & (distance <= self._path_ends[:, 1])
        s = int(np.argmax(inside)) if inside.any() else int(np.abs(self._path_ends[:, 0] - distance).argmin())
        start, end = self.geometry.path_nodes[s]
        ahead = (end - start) / max(np.linalg.norm(end - start), 1e-9)
        t = np.clip((distance - self._path_ends[s, 0]) / max(np.ptp(self._path_ends[s]), 1e-9), 0, 1)
        right = np.array([ahead[2], 0.0, -ahead[0]])
        width = 0.5 * self.geometry.path_width.reshape(-1)[s]
        return start + t * (end - start) + side * width * right, ahead

    def _place(self, kart_id: int, distance: float, side: float, turn: float = 0.0):
        """Put a kart there, facing along the track, or `turn` radians to the right of it."""
        where, ahead = self._spot(distance, side)
        where = where + [0, 0.5, 0]
        yaw = np.arctan2(ahead[0], ahead[2]) + turn
        self.state.set_kart_location(kart_id, where.tolist(), [0.0, float(np.sin(yaw / 2)), 0.0, float(np.cos(yaw / 2))], 10.0)

    def move_anywhere(self, rng, distance: float = None, side: float = None, turn: float = 0.0):
        """This kart at a point of the lap (random unless given), with the rivals around it."""
        me = self.state.players[0].kart.id
        distance = rng.uniform(0, self.track_length) if distance is None else distance
        self._place(me, distance, rng.uniform(-0.9, 0.9) if side is None else side, turn)
        for kart in self.state.karts:
            if kart.id != me:
                self._place(kart.id, distance + rng.choice([-1, 1]) * rng.uniform(4, 30), rng.uniform(-0.8, 0.8))
        self.state.update()
        self.tracker = PathDistance(self.geometry, self._path_ends, self.track_length, self._me())
        for _ in range(5):
            self._advance()

    def _move_to_item(self):
        """This kart 5-10 m before an item, two rivals just past it, the others behind."""
        places = self.item_places[-1] if np.random.random() < 0.25 else self.item_places[0]
        pick, side = places[np.random.randint(len(places))]
        mine = pick - np.random.uniform(5, 10)
        me = self.state.players[0].kart.id
        self._place(me, mine, float(np.clip(side + np.random.normal(0, 0.1), -0.95, 0.95)))
        gaps = [pick + np.random.uniform(3, 9), pick + np.random.uniform(13, 24), mine - np.random.uniform(7, 11)]
        rivals = np.random.permutation([k.id for k in self.state.karts if k.id != me])
        for i, rival in enumerate(rivals):
            gap = gaps[i] if i < 3 else mine - 8.0 * i
            self._place(int(rival), gap, np.random.uniform(-0.8, 0.8))
        self.state.update()
        self.tracker = PathDistance(self.geometry, self._path_ends, self.track_length, self._me())

    def _start_new_race(self):
        from src.utils import STK

        self.stop_race()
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
        self._path_ends = np.asarray(self.track.path_distance, np.float64).reshape(-1, 2)
        if self.item_starts > 0:
            self.race.step(self.action)
            self.state.update()
            found = self.find_items()
            self.item_places = [found[kind] for kind in ("box", "banana") if found[kind]]

    def step(self, action=None):
        self._advance(action)
        info = self.get_info()
        return self.image, 0.0, info["done"], info

    def get_info(self) -> dict:
        kart = self.state.players[0].kart
        location = np.asarray(kart.location, np.float64)
        front = np.asarray(kart.front, np.float64)
        velocity = np.asarray(kart.velocity, np.float64)
        forward_speed, side_speed = local_velocity(velocity, location, front)
        pose = self.geometry.query(location, front)
        distance = float(self.distances[[k.id for k in self.state.karts].index(kart.id)])
        position = 1 + int((self.distances > distance).sum())
        finish_time = float(kart.finish_time)
        return {
            "id": self.id,
            "track": self.config.track,
            "done": finish_time > 0,
            "finish_time": finish_time,
            "jumping": bool(kart.jumping),
            "reverse": bool(self.config.reverse),
            "practice": self.practice,
            "hits": self.new_hits,
            "items": {k: int(getattr(self.hits, k)) for k in ("pickups", "uses", "hits")},
            "powerup": int(kart.powerup.type),
            "attachment": int(kart.attachment.type),
            "speed": float(np.linalg.norm(velocity)),
            "forward_speed": forward_speed,
            "side_speed": side_speed,
            "position": int(position),
            "num_karts": self.num_karts,
            "overall_distance": distance,
            "distance_down_track": float(kart.distance_down_track),
            "track_length": self.track_length,
            "race_length": self.config.laps * self.track_length,
            "progress": lap_progress(
                distance, finish_time, self.config.laps, self.track_length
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
        self.stop_race()
        pystk.clean()


class STKEnv(gym.Env):
    """Gym wrapper around `STKAgent`. Observation: uint8 grayscale frame (H, W).

    Actions (MultiDiscrete):
        drive (brake, coast, accelerate), steer (left, straight, right), fire, drift, nitro (off, on)
    """

    def __init__(self, agent: STKAgent):
        super().__init__()
        self.agent = agent
        self.observation_space = Box(0, 255, agent.frame_shape, np.uint8)
        self.action_space = MultiDiscrete(list(ACTION_SPACE))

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
    """Reward, early-end rules and the episode step cap.

    The reward says "get round fast and beat the others": metres driven minus a time cost,
    places won or lost, a finish bonus by place, and a bonus when an item we fired really hits a
    rival. Buttons (drift, nitro, fire) earn nothing by themselves. Track geometry is used here for scoring only; the policy never sees it.

    Counters are in sim steps (SkipFrame wraps this, so 2 sim steps = 1 decision).
    Sets `info["terminal"]` (finish or early end) and `info["truncated"]` (step cap), and
    `info["summary"]` on the last step of an episode.
    """

    PROGRESS = 0.05  # per metre: about 50 a lap
    TIME = -0.01  # breaks even with progress at 4.4 m/s
    PLACE = 1.0  # per place won (or lost)
    FINISH = 10.0
    PODIUM = {1: 10.0, 2: 6.0, 3: 3.0}  # on top of FINISH
    HIT = 2.0  # an item we fired blew up a rival (or gave it a parachute / anvil)
    OFF_TRACK = -0.03
    BACKWARDS = -0.05
    EARLY_END = -5.0

    PRACTICE_STEPS = 260  # ~12 s: length of an episode that starts at an item
    GRID_METRES = 10.0  # places count from here on
    BACKWARD_THRESHOLD = 50  # sim steps (~2.3 s) of moving back since the furthest point
    OUT_OF_TRACK_THRESHOLD = 150  # consecutive sim steps (~6.8 s): karts often get back within it, rarely later
    STUCK_STEPS = 200  # = 100 decisions without 1 m of new progress
    STUCK_MIN_GAIN = 1.0

    @classmethod
    def settings(cls) -> dict:
        """Every reward constant, for the run config."""
        return {k: v for k, v in vars(cls).items() if k.isupper()}

    def __init__(self, env: STKEnv, max_steps: int = 4000):
        super().__init__(env)
        self.max_steps = max_steps
        self._reset_counters()

    def _reset_counters(self):
        self.steps = 0
        self.backward = 0
        self.prev = None
        self.furthest = None
        self.place = None
        self.out_of_track_count = 0
        self.best_distance = 0.0
        self.since_progress = 0
        self.parts = {}
        self.speed_sum = 0.0
        self.off_track_steps = 0
        self.action_counts = np.zeros(6)

    def reset(self, **kwargs):
        self._reset_counters()
        return self.env.reset(**kwargs)

    def _get_reward(self, info) -> float:
        prev = self.prev or info
        parts = {"time": self.TIME}
        delta = info["overall_distance"] - prev["overall_distance"]
        here = info["overall_distance"]
        if not info["practice"]:  # the game may refuse a lap after a cut: driving on past the line earns nothing
            here = min(here, info["race_length"])
        if self.furthest is None:
            self.furthest = here
        gain = here - self.furthest  # new ground only: no pay for going back and forth
        parts["progress"] = self.PROGRESS * progress_term(gain, info["track_length"])
        if gain > 0:
            self.backward = 0  # back on new ground: only driving the wrong way without recovering ends an episode
        self.furthest = max(self.furthest, here)
        if self.place is None and info["overall_distance"] >= self.GRID_METRES:
            self.place = info["position"]  # on the grid everyone is tied
        if self.place is not None:
            parts["place"] = self.PLACE * (self.place - info["position"])
            self.place = info["position"]

        if info["hits"]:
            parts["hit"] = self.HIT  # once per step, even if a parachute slows several

        if -info["track_length"] / 2 < delta < 0:
            parts["backwards"] = self.BACKWARDS
            self.backward += 1
            if self.backward >= self.BACKWARD_THRESHOLD:
                info["early_end_reason"] = "Going backwards"

        if info["on_track"]:
            self.out_of_track_count = 0  # only a continuous stretch off the track ends an episode
        else:
            parts["off_track"] = self.OFF_TRACK
            self.out_of_track_count += 1
            if self.out_of_track_count > self.OUT_OF_TRACK_THRESHOLD:
                info["early_end_reason"] = "Outside track"

        if here > self.best_distance + self.STUCK_MIN_GAIN:
            self.best_distance = here
            self.since_progress = 0
        else:
            self.since_progress += 1
            if self.since_progress >= self.STUCK_STEPS:
                info["early_end_reason"] = "Stuck"

        if info["done"]:
            info["early_end_reason"] = None  # crossed the line: nothing ended early
            parts["finish"] = self.FINISH + self.PODIUM.get(info["position"], 0.0)
        elif info["early_end_reason"] is not None:
            parts["early_end"] = self.EARLY_END

        for name, value in parts.items():
            self.parts[name] = self.parts.get(name, 0.0) + value
        self.prev = info
        return float(sum(parts.values()))

    def _summary(self) -> dict:
        names = ("accelerate", "brake", "turn", "fire", "drift", "nitro")
        return {
            "start": "item" if self.prev["practice"] else "grid",
            "items": self.prev["items"],
            "reward_parts": dict(self.parts),
            "mean_speed": self.speed_sum / self.steps,
            "off_track_share": self.off_track_steps / self.steps,
            "action_share": dict(zip(names, (self.action_counts / self.steps).tolist())),
        }

    def step(self, action):
        state, _, _, info = self.env.step(action)
        self.steps += 1
        self.speed_sum += info["speed"]
        self.off_track_steps += not info["on_track"]
        if action is not None:
            c = action_to_controls(action)
            self.action_counts += [c["acceleration"], c["brake"], c["steer"] != 0, c["fire"], c["drift"], c["nitro"]]
        info["early_end_reason"] = None
        crossed_line = info["practice"] and info["done"]  # half a lap is not a finish
        if crossed_line:
            info["done"], info["finish_time"] = False, 0.0
        reward = self._get_reward(info)
        info["terminal"] = bool(info["done"] or info["early_end_reason"] is not None)
        limit = min(self.max_steps, self.PRACTICE_STEPS) if info["practice"] else self.max_steps
        info["truncated"] = bool(not info["terminal"] and (self.steps >= limit or crossed_line))
        over = info["terminal"] or info["truncated"]
        if over:
            info["summary"] = self._summary()
        return state, reward, over, info


class SkipFrame(gym.Wrapper):
    """Repeat each action for `skip` sim steps and add up the rewards."""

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
        return obs, total_reward, done, info


class StateObservation(gym.Wrapper):
    """Return `{"image": uint8 frame, "state": encoded race facts}` observations."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = Dict(
            image=self.env.observation_space,
            state=Box(-np.inf, np.inf, (STATE_DIM,), np.float32),
        )
        self._prev_speed = None

    @property
    def unwrapped_agent(self) -> STKAgent:
        return self.unwrapped.agent

    def _obs(self, frame, info, action) -> dict:
        prev = NEUTRAL_ACTION if action is None else action
        state = encode_state(info, prev, self.unwrapped_agent.num_karts, self._prev_speed)
        self._prev_speed = info["forward_speed"]
        return {"image": frame, "state": state}

    def reset(self, **kwargs):
        frame = self.env.reset(**kwargs)
        self._prev_speed = None
        return self._obs(frame, self.unwrapped_agent.get_info(), None)

    def step(self, action):
        frame, reward, done, info = self.env.step(action)
        return self._obs(frame, info, action), reward, done, info
