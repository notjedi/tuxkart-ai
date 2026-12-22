"""Policy state features, grayscale conversion and the progress reward term.

Runs inside the game worker processes, so it must stay numpy-only (no torch).
"""
import numpy as np

# action heads: drive (brake, coast, accelerate), steer (left, straight, right), fire, drift, nitro
ACTION_SPACE = (3, 3, 2, 2, 2)
BRAKE, COAST, ACCELERATE = 0, 1, 2
NEUTRAL_ACTION = (COAST, 1, 0, 0, 0)

STATE_DIM = 26
POWERUP_COUNT = 11  # pystk.Powerup.Type values 0..10
ATTACHMENT_VALUES = (9, 0, 1, 2, 3, 6)  # pystk.Attachment.Type values; 9 = NOTHING

SPEED_SCALE = 30.0
SPEED_CHANGE_SCALE = 5.0  # m/s per decision
SPEED_CHANGE_CLIP = 2.0
_GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], np.float32)


def action_to_controls(action) -> dict:
    """Turn one action (an index per head) into game controls."""
    drive, steer, fire, drift, nitro = (int(a) for a in action)
    return {
        "acceleration": float(drive == ACCELERATE),
        "brake": drive == BRAKE,  # also reverses once the kart has stopped
        "steer": float(steer - 1),
        "fire": bool(fire),
        "drift": bool(drift),
        "nitro": bool(nitro),
    }


def local_velocity(velocity: np.ndarray, location: np.ndarray, front: np.ndarray) -> tuple:
    """Split world velocity into (forward, right) m/s relative to where the kart points.

    Horizontal only: falling is not forward speed. Uses the kart alone, no track data.
    """
    hx, hz = front[0] - location[0], front[2] - location[2]
    norm = max(float(np.hypot(hx, hz)), 1e-8)
    hx, hz = hx / norm, hz / norm
    return float(velocity[0] * hx + velocity[2] * hz), float(velocity[0] * hz - velocity[2] * hx)


class DistanceTracker:
    """Metres each kart has really driven past the start line (negative while behind it).

    The game's `overall_distance` cannot be used as it is:
    - behind the line it is stale: about -length plus wherever the kart was before a restart;
    - reversing over the line reads as almost a full lap done.

    :param line: a point on the start line
    :param ahead: the driving direction there
    """

    def __init__(self, track_length: float, line: np.ndarray, ahead: np.ndarray):
        self.length = track_length
        self.line = np.asarray(line, np.float64)
        self.ahead = np.asarray(ahead, np.float64) / np.linalg.norm(ahead)
        self.raw = None
        self.distance = None
        self.crossed = None

    def update(self, overall_distances, locations) -> np.ndarray:
        raw = np.asarray(overall_distances, np.float64)
        if self.raw is None:
            self.raw, self.distance, self.crossed = raw, np.zeros(len(raw)), np.zeros(len(raw), bool)
        step = raw - self.raw
        along = self.distance + step - self.length * np.rint(step / self.length)
        first = (raw + self.length / 2) % self.length - self.length / 2  # just crossed: close to 0
        grid = np.minimum((np.asarray(locations, np.float64) - self.line) @ self.ahead, 0.0)
        now = self.crossed | (raw >= 0)
        self.distance = np.where(self.crossed, along, np.where(now, first, grid))
        self.crossed, self.raw = now, raw
        return self.distance.copy()


class PathDistance:
    """Metres along the track from the kart positions alone, for races that start in the middle.

    After a kart is moved the game's own distances are wrong until it crosses the line, so practice
    starts use this instead of `DistanceTracker`. Karts begin within half a lap of kart `me`.
    """

    def __init__(self, geometry, path_distance, track_length: float, me: int):
        self.geometry, self.ends = geometry, np.asarray(path_distance, np.float64).reshape(-1, 2)
        self.length, self.me = track_length, me
        self.distance = None

    def _along(self, location) -> float:
        location = np.asarray(location, np.float64)
        s = self.geometry.query(location, location + 1.0).segment
        start, end = self.geometry.path_nodes[s]
        t = np.clip((location - start) @ (end - start) / max((end - start) @ (end - start), 1e-9), 0.0, 1.0)
        return self.ends[s, 0] + t * (self.ends[s, 1] - self.ends[s, 0])

    def update(self, overall_distances, locations) -> np.ndarray:
        along = np.array([self._along(p) for p in locations])
        near = along[self.me] if self.distance is None else self.distance
        self.distance = near + (along - near + self.length / 2) % self.length - self.length / 2
        return self.distance.copy()


CAKE, BOWLING, PARACHUTE, ANVIL = 2, 3, 9, 10  # pystk.Powerup.Type values
EXPLOSIVES = (CAKE, BOWLING)
GIVES_ATTACHMENT = {PARACHUTE: 0, ANVIL: 1}  # powerup -> attachment the rivals get


class HitDetector:
    """Tells when an item this kart fired really hit a rival. Call once per sim step.

    - Bowling ball, cake: a blown-up kart is thrown up while the velocity the game reports stays
      frozen. A rescue freezes it too but lifts slowly; a plain crash never does. It counts when we
      fired within `WINDOW` steps, the kart is ahead of where we fired and close, and no rival
      fired an explosive in that time.
    - Parachute, anvil: a rival gets the attachment right after we fire it.
    Other items (plunger, swatter, switch, bubblegum) leave no clear trace and never count.
    """

    WINDOW = 70  # sim steps, ~3 s
    RANGE = 45.0  # metres
    FROZEN_STEPS = 3
    MIN_RISE = 0.5  # metres in FROZEN_STEPS: explosions 0.8-0.9, rescues ~0.2

    def __init__(self):
        self.t = 0
        self.uses = self.pickups = self.hits = 0
        self.prev = None
        self.holding_fire = False
        self.shot = self.gift = None  # (time, place, direction) / (time, attachment)
        self.rival_shot = -10**6
        self.frozen = None

    def update(self, me: int, fire: bool, powerups, attachments, velocities, locations, heading) -> int:
        """Number of rivals hit in this step. `heading`: unit vector the kart points to."""
        powerups, attachments = np.asarray(powerups), np.asarray(attachments)
        velocities, locations = np.asarray(velocities, np.float64), np.asarray(locations, np.float64)
        self.t += 1
        hits = 0
        fire, self.holding_fire = fire and not self.holding_fire, fire  # the game fires on a new press only
        if self.prev is None:
            self.frozen, self.frozen_from = np.zeros(len(powerups), int), locations[:, 1].copy()
        else:
            old_powerups, old_attachments, old_velocities, old_locations = self.prev
            held = int(old_powerups[me])
            self.pickups += held == 0 and powerups[me] != 0
            self.uses += bool(fire and held)
            if fire and held in EXPLOSIVES:
                self.shot = (self.t, old_locations[me].copy(), np.asarray(heading, np.float64))
            if fire and held in GIVES_ATTACHMENT:
                self.gift = (self.t, GIVES_ATTACHMENT[held])
            rivals = np.arange(len(powerups)) != me
            if (rivals & np.isin(old_powerups, EXPLOSIVES) & (powerups != old_powerups)).any():
                self.rival_shot = self.t

            still = (velocities == old_velocities).all(axis=1) & (np.abs(velocities).sum(axis=1) > 0)
            self.frozen_from = np.where(still & (self.frozen == 0), old_locations[:, 1], self.frozen_from)
            self.frozen = np.where(still, self.frozen + 1, 0)
            thrown = rivals & (self.frozen == self.FROZEN_STEPS) & (locations[:, 1] - self.frozen_from >= self.MIN_RISE)
            if self.shot is not None and thrown.any():
                when, where, ahead = self.shot
                gap = locations - where
                reach = (gap @ ahead > 0) & (np.linalg.norm(gap, axis=1) < self.RANGE)
                if self.t - when <= self.WINDOW and self.t - self.rival_shot > self.WINDOW:
                    hits += int((thrown & reach).sum())
            if self.gift is not None and self.t - self.gift[0] <= 3:
                got = rivals & (attachments == self.gift[1]) & (old_attachments != self.gift[1])
                hits += int(got.sum())
        self.prev = (powerups.copy(), attachments.copy(), velocities.copy(), locations.copy())
        self.hits += hits
        return hits


def encode_state(info: dict, prev_action, num_karts: int, prev_forward_speed: float = None) -> np.ndarray:
    """Encode what a player knows besides the picture into a (STATE_DIM,) float32 vector.

    [0] place, [1:12] powerup, [12:18] attachment, [18] forward speed, [19] sideways speed,
    [20] change in forward speed since the last decision, [21:26] previous action.
    Track position, heading and lap progress are left out on purpose.
    """
    state = np.zeros(STATE_DIM, np.float32)
    state[0] = (info["position"] - 1) / max(num_karts - 1, 1)

    powerup = int(info["powerup"])
    if 0 <= powerup < POWERUP_COUNT:
        state[1 + powerup] = 1.0
    attachment = int(info["attachment"])
    if attachment in ATTACHMENT_VALUES:
        state[12 + ATTACHMENT_VALUES.index(attachment)] = 1.0

    forward = info["forward_speed"]
    change = 0.0 if prev_forward_speed is None else forward - prev_forward_speed
    state[18] = forward / SPEED_SCALE
    state[19] = info["side_speed"] / SPEED_SCALE
    state[20] = np.clip(change / SPEED_CHANGE_SCALE, -SPEED_CHANGE_CLIP, SPEED_CHANGE_CLIP)
    state[21:26] = np.asarray(prev_action, np.float32) - np.array([1, 1, 0, 0, 0], np.float32)
    return state


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert a uint8 (H, W, 3) RGB frame to uint8 (H, W) luma."""
    return np.rint(rgb.astype(np.float32) @ _GRAY_WEIGHTS).astype(np.uint8)


def lap_progress(overall_distance: float, finish_time: float, laps: int, track_length: float) -> float:
    """Race completion in [0, 1] from the monotonic overall distance.

    `distance_down_track` wraps to ~0 at the finish line, so it cannot be used here.
    """
    if finish_time > 0:
        return 1.0
    return float(np.clip(overall_distance / (laps * track_length), 0.0, 1.0))


def progress_term(delta: float, track_length: float, max_delta: float = 5.0) -> float:
    """Reward for forward progress `delta` (metres) in one step.

    Linear and capped at `max_delta`; jumps larger than half a lap are lap-line wrap or
    reset glitches and earn nothing.
    """
    if abs(delta) > track_length / 2:
        return 0.0
    return float(min(max(delta, 0.0), max_delta))
