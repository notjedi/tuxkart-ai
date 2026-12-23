"""SuperTuxKart gym environment (gym 0.21 API) built on pystk.

Wrapper stack built by `src.utils.make_env`:
    STKAgent -> STKEnv -> STKReward -> SkipFrame -> StateObservation

Runs inside game worker processes: numpy only, no torch.
"""

import gym
import numpy as np
import pystk
from gym.spaces import Box, Dict, MultiDiscrete

from src.buttons import Buttons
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
from src.items import BoxRows, ItemEvents, NitroTank, kind_of, rival_ahead
from src.sectors import SectorClock, targets
from src.starts import choose, find_places, go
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
    :param starts: share of episodes per kind of start, see `src.starts.STARTS`; all but "grid" are short
        practice drives. None = always the grid
    """

    COUNTED = ("missed_boxes", "shots", "air_rescues")
    BIRD_JUMP = 20.0  # metres in one sim step: only the rescue bird does that
    BIRD_LANDS = 17  # sim steps from that jump until the kart is free: the bird holds it for 16

    def __init__(self, graphics: pystk.GraphicsConfig, race_args: dict, env_id: int = 0,
                 stick_episodes: int = 1, starts: dict = None):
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
        self.starts, self.places = starts or {"grid": 1.0}, {}
        self.start = "grid"
        self.buttons, self.events = Buttons(), ItemEvents()
        self.happened, self.counts = set(), dict.fromkeys(self.COUNTED, 0)
        self.tank, self.burning, self.empty_nitro = NitroTank(STK.STEP_SIZE), False, False
        self.rows = None
        self.air_rescue = False
        self.carried = 0  # sim steps until a kart the bird moved far away is down again
        self.last_on_track = None  # metres along the track where the kart last was on the road
        self.last_location = None
        self.on_track = True
        self.hits = HitDetector()
        self.new_hits = 0
        self.draw = True  # False: nobody looks at the picture of the next sim step
        self.difficulties = None  # share of races per difficulty, see `set_difficulties`
        self.broken = False  # the game lost a kart: its position is not a number any more
        self.last_info = None
        self.image = np.zeros(self.frame_shape, np.uint8)

    def stop_race(self):
        if self.race is not None:
            self.race.stop()
            del self.race
            self.race = None

    def _set_action(self, action):
        controls, rescues = action_to_controls(action), self.buttons.rescues
        speed = float(np.linalg.norm(self.state.players[0].kart.velocity)) if self.state.players else 0.0
        controls["drift"], controls["rescue"] = self.buttons.press(
            controls["drift"], controls["steer"] != 0, controls["rescue"], speed)
        # over a cliff the bird is right; above the road the kart would have landed
        self.air_rescue = bool(self.buttons.rescues > rescues and self.state.players[0].kart.jumping and self.on_track)
        for name, value in controls.items():
            setattr(self.action, name, value)

    def _advance(self, action=None):
        if hasattr(self.race, "draw"):  # only in the game built by tools/build_pystk.sh: twice as fast
            self.race.draw = self.draw
        if self.ai_controlled:
            self.race.step()
        else:
            if action is not None:
                self._set_action(action)
            self.race.step(self.action)
        self.state.update()
        self.broken = not self._sound()
        if self.broken:
            return  # keep the last good picture and facts; the episode ends here
        self._track_distances()
        if not self.draw:
            return
        view = self.race.render_data[0]
        self.image = picture(np.asarray(view.image), np.asarray(view.depth), self.detail)

    def _sound(self) -> bool:
        """Whether every kart still is somewhere. The game's physics can, very rarely, turn one into NaN."""
        return all(np.isfinite([*k.location, *k.front, *k.velocity]).all() for k in self.state.karts)

    @property
    def practice(self) -> bool:
        return self.start != "grid"

    def _follow_bird(self, me: int) -> dict:
        """Which kart distance to hold or to believe while a rescue moves this kart.

        Only once the bird lets go: a kart moved while it is held is pulled back.
        The game brings a kart back to the last place it remembers. After a practice start, which moves karts by
        hand, that is hundreds of metres away, so there the kart is put down where it left the road instead.
        """
        where = np.array(self.state.karts[me].location, np.float64)
        jumped = self.last_location is not None and np.linalg.norm(where - self.last_location) > self.BIRD_JUMP
        self.last_location = where
        if self.carried == 0 and not jumped:
            return {}
        self.carried = self.BIRD_LANDS if self.carried == 0 else self.carried - 1
        if self.carried:
            return {"held": me}
        if self.practice:
            self._place(self.state.karts[me].id, self.last_on_track - 5.0, 0.0)
            self.state.update()
            self.last_location = np.array(self.state.karts[me].location, np.float64)
        return {"landed": me}

    def _track_distances(self):
        me = self._me()
        bird = self._follow_bird(me)
        karts = self.state.karts
        self.distances = self.tracker.update([k.location for k in karts], **bird)
        here = karts[me]
        self.on_track = self.geometry.query(np.asarray(here.location), np.asarray(here.front)).on_track
        if self.last_on_track is None or not bird and self.on_track:
            self.last_on_track = float(self.distances[me])
        self.happened = self.events.update(self.state.items, here.location, me, [int(k.attachment.type) for k in karts])
        nose = np.asarray(karts[me].front, np.float64) - np.asarray(karts[me].location, np.float64)
        pickups, shots = self.hits.pickups, self.hits.shots
        self.new_hits = self.hits.update(
            me, bool(self.action.fire), [int(k.powerup.type) for k in karts], [int(k.attachment.type) for k in karts],
            [k.velocity for k in karts], [k.location for k in karts], nose / max(np.linalg.norm(nose), 1e-8),
        )

        missed = self.rows is not None and self.rows.update(
            float(self.distances[me]), [k.location for k in karts], me, int(here.powerup.type) != 0,
            self.hits.pickups > pickups, bool(bird) or self.buttons.rescuing)
        for name, now in zip(self.COUNTED, (missed, self.hits.shots > shots, self.air_rescue)):
            if now:
                self.happened.add(name)
                self.counts[name] += 1
        self.air_rescue = False
        self.burning, self.empty_nitro = self.tank.update(self.events.cans, bool(self.action.nitro))

    def _me(self) -> int:
        return [k.id for k in self.state.karts].index(self.state.players[0].kart.id)

    def reset(self) -> np.ndarray:
        for _ in range(5):
            self._begin()
            if not self.broken:
                self.last_info = self.get_info()
                return self.image
        raise RuntimeError(f"{self.config.track}: the game loses karts at every start")

    def _begin(self):
        """Start an episode: restart the race or build a new one, move the karts, let them settle."""
        if self.race is not None and not self.broken and (self.fixed_race or self._restarts_left > 0):
            self.race.restart()  # ~3 ms vs ~600 ms for a rebuild
            self._restarts_left -= 1
        else:
            self._start_new_race()
            self._restarts_left = self.stick_episodes - 1
        self.buttons, self.events = Buttons(), ItemEvents()
        self._set_action((ACCELERATE, 1, 0, 0, 0, 0))
        self.start = choose(self.starts, self.places)
        self.carried, self.last_location, self.last_on_track = 0, None, None
        warmup = WARMUP_STEPS
        if self.practice:
            for _ in range(3):
                self.race.step(self.action)
            self.state.update()
            self.start = go(self, self.start, self.places)
            self.state.update()
            warmup = 5
        self.tracker = PathDistance(self.geometry, self._path_ends, self.track_length, self._me() if self.practice else None)
        for _ in range(warmup):
            self._forget()  # nothing before the first decision counts
            self._advance()
            if self.broken:
                return
        if self.rows is None:
            self.rows = BoxRows(self.find_boxes(), self.track_length)
        self.rows.reset()

    def _forget(self):
        self.hits, self.events, self.tank = HitDetector(), ItemEvents(), NitroTank(self.config.step_size)
        self.counts = dict.fromkeys(self.COUNTED, 0)

    def find_items(self) -> dict:
        """Boxes, nitro and bananas on the road, each as a list of (metres along the track, side -1 to 1)."""
        places = {"box": [], "nitro": [], "banana": []}
        for item in self.state.items:
            spot = self._on_road(item)
            if spot is not None:
                places[kind_of(item)].append(spot)
        return places

    def find_boxes(self) -> list:
        """(metres along the track, location) of every box on the road."""
        spots = [(self._on_road(i), i.location) for i in self.state.items if kind_of(i) == "box"]
        return [(spot[0], tuple(where)) for spot, where in spots if spot is not None]

    def _on_road(self, item):
        """(metres along the track, side -1 to 1) of an item, or None if it is not on the road."""
        at = np.asarray(item.location, np.float64)
        pose = self.geometry.query(at, at + 1.0)
        start, end = self.geometry.path_nodes[pose.segment]
        t = float(np.clip((at - start) @ (end - start) / max((end - start) @ (end - start), 1e-9), 0, 1))
        if kind_of(item) and pose.on_track and abs(at[1] - (start + t * (end - start))[1]) < 3:
            along = self._path_ends[pose.segment, 0] + t * np.ptp(self._path_ends[pose.segment])
            side = -pose.offset / max(pose.half_width, 1e-6)
            if np.linalg.norm(self._spot(along - 7.5, side)[0] - at) < 12:  # else the path jumps here
                return along, side
        return None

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
        self.state.set_kart_location(kart_id, where.tolist(), [0.0, float(np.sin(yaw / 2)), 0.0, float(np.cos(yaw / 2))], 0.0)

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
        self.carried, self.last_location, self.last_on_track = 0, None, None
        for _ in range(5):
            self._advance()

    def set_difficulties(self, shares):
        """From the next episode on, draw the difficulty of each new race: `shares` of 0, 1, 2 (None = as in race_args)."""
        self.difficulties, self.fixed_race = shares, shares is None and is_fixed_race(self.race_args)
        self._restarts_left = 0

    def _start_new_race(self):
        self.stop_race()
        self.config = STK.get_race_config(**self.race_args)
        if self.difficulties is not None:
            self.config.difficulty = int(np.random.choice(len(self.difficulties), p=self.difficulties))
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
        self.places, self.rows = {}, None
        if any(share > 0 for kind, share in self.starts.items() if kind != "grid"):
            self.race.step(self.action)
            self.state.update()
            self.places = find_places(self)

    def step(self, action=None):
        self._advance(action)
        if self.broken:
            print(f"game {self.id} ({self.config.track}, {self.start} start) lost a kart, starting a new race", flush=True)
            return self.image, 0.0, False, {**self.last_info, "broken": True}
        self.last_info = info = self.get_info()
        return self.image, 0.0, info["done"], dict(info)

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
        rival = rival_ahead(location, front, [k.location for k in self.state.karts if k.id != kart.id])
        return {
            "id": self.id,
            "track": self.config.track,
            "broken": False,
            "done": finish_time > 0,
            "finish_time": finish_time,
            "jumping": bool(kart.jumping),
            "reverse": bool(self.config.reverse),
            "practice": self.practice,
            "start": self.start,
            "hits": self.new_hits,
            "items": {**{k: int(getattr(self.hits, k)) for k in ("pickups", "uses", "hits")}, **self.events.counts,
                      **self.counts, "long_drifts": self.buttons.long_drifts},
            "happened": self.happened,
            "drifts": self.buttons.drifts,
            "rescues": self.buttons.rescues,
            "rescuing": self.buttons.rescuing or self.carried > 0,
            "boost": self.buttons.boost,
            "burning": self.burning,
            "empty_nitro": self.empty_nitro,
            "drift_time": self.buttons.drift_steps * self.config.step_size,
            "powerup": int(kart.powerup.type),
            "powerup_count": int(kart.powerup.num),
            "attachment": int(kart.attachment.type),
            "attachment_time": float(kart.attachment.time_left),
            "shield_time": float(kart.shield_time),
            "rival_near": rival[0],
            "rival_side": rival[1],
            "speed": float(np.linalg.norm(velocity)),
            "forward_speed": forward_speed,
            "side_speed": side_speed,
            "position": int(position),
            "num_karts": self.num_karts,
            "overall_distance": distance,
            "distance_down_track": float(kart.distance_down_track),
            "time": float(self.state.time),
            "difficulty": int(self.config.difficulty),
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
        drive (brake, coast, accelerate), steer (left, straight, right), fire, drift, nitro, rescue (off, on);
        `Buttons` says what drift and rescue do
    """

    def __init__(self, agent: STKAgent):
        super().__init__()
        self.agent = agent
        self.observation_space = Box(0, 255, agent.frame_shape, np.uint8)
        self.action_space = MultiDiscrete(list(ACTION_SPACE))
        self.set_difficulties = agent.set_difficulties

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
    rival or our bomb ends up on one. Firing costs a little, so only a hit is worth it. Taking boxes and nitro,
    burning nitro and drifts that end in a boost earn a little; pressing the buttons for nothing does not.
    Each tenth of the lap (a sector, see `src.sectors`) pays more the closer its time is to the target.
    Track geometry is used here for scoring only; the policy never sees it.

    Counters are in sim steps (SkipFrame wraps this, so 2 sim steps = 1 decision).
    Sets `info["terminal"]` (finish or early end) and `info["truncated"]` (step cap), and
    `info["summary"]` on the last step of an episode.
    """

    PROGRESS = 0.05  # per metre: about 50 a lap
    TIME = -0.01  # breaks even with progress at 4.4 m/s
    PLACE = 1.0  # per place won (or lost)
    FINISH = 10.0
    PODIUM = {1: 10.0, 2: 6.0, 3: 3.0}  # on top of FINISH
    HIT = 2.3  # an item we fired blew up a rival (or gave it a parachute / anvil): 2 after paying for the shot
    SHOT = -0.3  # cake, bowling ball, parachute or anvil fired
    PASS_BOMB = 2.0  # our bomb went over to a rival
    BANANA = -1.0  # also gum
    BOX = 1.0  # at full strength for the whole training: a reward that faded out taught V1.5 to ignore boxes it saw
    MISSED_BOX = -0.5  # per row of boxes driven past, see `BoxRows`
    NITRO = 0.4
    BURN = 0.009  # per sim step in which nitro burns: 0.2 for a small can
    EMPTY_NITRO = -0.002  # per sim step of pressing it on an empty tank
    BOOST = {1: 0.1, 2: 1.0}  # a drift that ends with the short or the long boost: three short ones must not pay like a long one
    BOOST_METRES = {1: 8.0, 2: 24.0}  # of new ground during that drift: circles do not count
    AIR_RESCUE = -1.0  # calling the bird in the air above the road
    OFF_TRACK = -0.03
    BACKWARDS = -0.05
    EARLY_END = -5.0

    PRACTICE_STEPS = 260  # ~12 s: length of a practice drive
    GRID_METRES = 10.0  # places count from here on
    BACKWARD_THRESHOLD = 50  # sim steps (~2.3 s) of moving back since the furthest point
    OUT_OF_TRACK_THRESHOLD = 150  # consecutive sim steps (~6.8 s): karts often get back within it, rarely later
    STUCK_STEPS = 200  # = 100 decisions without 1 m of new progress
    STUCK_MIN_GAIN = 1.0
    STUCK_RESCUES = 2  # each of the first rescues without new progress gives STUCK_STEPS more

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
        self.action_counts = np.zeros(7)
        self.pickups = self.rescues_before = 0
        self.drift_from = None  # furthest point when the current drift began
        self.clock = None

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
        if self.clock is None:
            goal = targets(info["track"], info["reverse"], info["difficulty"]) if "difficulty" in info else None
            self.clock = SectorClock(goal, info["track_length"], race=not info["practice"])
        sector = self.clock.update(info.get("time", 0.0), self.furthest, info["finish_time"] if info["done"] else None)
        if sector:
            parts["sector"] = sector
        if self.place is None and info["overall_distance"] >= self.GRID_METRES:
            self.place = info["position"]  # on the grid everyone is tied
        if self.place is not None:
            parts["place"] = self.PLACE * (self.place - info["position"])
            self.place = info["position"]

        if info["hits"]:
            parts["hit"] = self.HIT  # once per step, even if a parachute slows several

        if "bombs_passed" in info["happened"]:
            parts["pass_bomb"] = self.PASS_BOMB
        if "bananas" in info["happened"]:
            parts["banana"] = self.BANANA
        if info["items"]["pickups"] > self.pickups:
            parts["box"] = self.BOX
        for name, value in (("missed_boxes", self.MISSED_BOX), ("nitro", self.NITRO), ("shots", self.SHOT),
                            ("air_rescues", self.AIR_RESCUE)):
            if name in info["happened"]:
                parts[name] = value
        if info["burning"]:
            parts["burn"] = self.BURN
        if info["empty_nitro"]:
            parts["empty_nitro"] = self.EMPTY_NITRO
        if info["boost"] and info["on_track"] and self.furthest - self.drift_from >= self.BOOST_METRES[info["boost"]]:
            parts["boost"] = self.BOOST[info["boost"]]
        if info["drift_time"] == 0 or self.drift_from is None:
            self.drift_from = self.furthest
        self.pickups = info["items"]["pickups"]

        if info["rescuing"]:  # costs time and ground; the way there is not the kart's doing
            self.backward = self.out_of_track_count = 0
        elif -info["track_length"] / 2 < delta < 0:
            parts["backwards"] = self.BACKWARDS
            self.backward += 1
            if self.backward >= self.BACKWARD_THRESHOLD:
                info["early_end_reason"] = "Going backwards"

        if info["on_track"] or info["rescuing"]:
            self.out_of_track_count = 0  # only a continuous stretch off the track ends an episode
        else:
            parts["off_track"] = self.OFF_TRACK
            self.out_of_track_count += 1
            if self.out_of_track_count > self.OUT_OF_TRACK_THRESHOLD:
                info["early_end_reason"] = "Outside track"

        if here > self.best_distance + self.STUCK_MIN_GAIN:
            self.best_distance = here
            self.since_progress = 0
            self.rescues_before = info["rescues"]
        else:
            self.since_progress += 1
            rescues = min(info["rescues"] - self.rescues_before, self.STUCK_RESCUES)
            if self.since_progress >= self.STUCK_STEPS * (1 + rescues):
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
        names = ("accelerate", "brake", "turn", "fire", "drift", "nitro", "rescue")
        return {
            "start": self.prev["start"],
            "items": self.prev["items"],
            "drifts": self.prev["drifts"],
            "rescues": self.prev["rescues"],
            "reward_parts": dict(self.parts),
            "difficulty": self.prev.get("difficulty", 1),
            "sectors": self.clock.ratios if self.clock else [],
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
            self.action_counts += [c["acceleration"], c["brake"], c["steer"] != 0, c["fire"], c["drift"], c["nitro"], c["rescue"]]
        info["early_end_reason"] = None
        crossed_line = info["practice"] and info["done"]  # half a lap is not a finish
        if crossed_line:
            info["done"], info["finish_time"] = False, 0.0
        reward = 0.0 if info.get("broken") else self._get_reward(info)
        info["terminal"] = bool(info["done"] or info["early_end_reason"] is not None)
        limit = min(self.max_steps, self.PRACTICE_STEPS) if info["practice"] else self.max_steps
        info["truncated"] = bool(not info["terminal"] and (self.steps >= limit or crossed_line or info.get("broken")))
        over = info["terminal"] or info["truncated"]
        if over:
            self.prev = self.prev or info
            info["summary"] = self._summary()
        return state, reward, over, info


class SkipFrame(gym.Wrapper):
    """Repeat each action for `skip` sim steps and add up the rewards. Only the last step's picture is made."""

    def __init__(self, env, skip: int):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        agent = getattr(self.unwrapped, "agent", None)
        for i in range(self._skip):
            if agent is not None:
                agent.draw = i == self._skip - 1
            obs, reward, done, info = self.env.step(action)
            total_reward += reward
            if done:
                break
        if agent is not None:
            agent.draw = True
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
