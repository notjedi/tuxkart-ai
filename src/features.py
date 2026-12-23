"""Policy state features, grayscale conversion and the progress reward term.

Runs inside the game worker processes, so it must stay numpy-only (no torch).
"""
import numpy as np

# action heads: drive (brake, coast, accelerate), steer (left, straight, right), fire, drift, nitro, rescue
ACTION_SPACE = (3, 3, 2, 2, 2, 2)
BRAKE, COAST, ACCELERATE = 0, 1, 2
NEUTRAL_ACTION = (COAST, 1, 0, 0, 0, 0)

STATE_DIM = 35
POWERUP_COUNT = 11  # pystk.Powerup.Type values 0..10
ATTACHMENT_VALUES = (9, 0, 1, 2, 3, 6)  # pystk.Attachment.Type values; 9 = NOTHING

SPEED_SCALE = 30.0
SPEED_CHANGE_SCALE = 5.0  # m/s per decision
SPEED_CHANGE_CLIP = 2.0
_GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], np.float32)


def action_to_controls(action) -> dict:
    """Turn one action (an index per head) into game controls."""
    drive, steer, fire, drift, nitro, rescue = (int(a) for a in action)
    return {
        "acceleration": float(drive == ACCELERATE),
        "brake": drive == BRAKE,  # also reverses once the kart has stopped
        "steer": float(steer - 1),
        "fire": bool(fire),
        "drift": bool(drift),
        "nitro": bool(nitro),
        "rescue": bool(rescue),
    }


def local_velocity(velocity: np.ndarray, location: np.ndarray, front: np.ndarray) -> tuple:
    """Split world velocity into (forward, right) m/s relative to where the kart points.

    Horizontal only: falling is not forward speed. Uses the kart alone, no track data.
    """
    hx, hz = front[0] - location[0], front[2] - location[2]
    norm = max(float(np.hypot(hx, hz)), 1e-8)
    hx, hz = hx / norm, hz / norm
    return float(velocity[0] * hx + velocity[2] * hz), float(velocity[0] * hz - velocity[2] * hx)


class PathDistance:
    """Metres each kart has driven past the start line (negative on the grid), from its position alone.

    The game's `overall_distance` is not used. It can stand still for hundreds of metres after a kart
    misses one of the game's hidden check lines, and jump far ahead for a moment; both ended good
    laps as "Stuck". It is also stale on the grid and wrong after a kart has been moved.

    :param path_distance: (start, end) of every path segment, metres along the track
    :param me: index of the kart the others are near, for races that start in the middle;
        None when they start at the line
    """

    MAX_STEP = 3.0  # metres per sim step (67 m/s): more than any kart, so jumps are caught up with, not believed

    def __init__(self, geometry, path_distance, track_length: float, me: int = None):
        self.geometry, self.ends = geometry, np.asarray(path_distance, np.float64).reshape(-1, 2)
        self.length, self.me = track_length, me
        self.distance = None

    def _along(self, locations) -> np.ndarray:
        s, t = self.geometry.nearest(locations)
        return self.ends[s, 0] + t * (self.ends[s, 1] - self.ends[s, 0])

    def update(self, locations, held: int = None, landed: int = None) -> np.ndarray:
        """`held`: kart whose distance stands still (the rescue bird carries it); `landed`: kart that was put
        down somewhere else, so this once its whole way back is believed. A way
        forwards is not: a rescue gains no ground, and the reading may be wrong."""
        along = self._along(locations)
        first = self.distance is None
        near = (0.0 if self.me is None else along[self.me]) if first else self.distance
        step = (along - near + self.length / 2) % self.length - self.length / 2  # the short way round
        if not first:
            whole = step.copy()
            step = np.clip(step, -self.MAX_STEP, self.MAX_STEP)
            if landed is not None:
                step[landed] = min(whole[landed], self.MAX_STEP)
            if held is not None:
                step[held] = 0.0
        self.distance = near + step
        return self.distance.copy()


CAKE, BOWLING, SWATTER, PARACHUTE, ANVIL = 2, 3, 7, 9, 10  # pystk.Powerup.Type values
SWATTER_OUT = 3  # pystk.Attachment.Type of a kart that holds its swatter out
EXPLOSIVES = (CAKE, BOWLING)
GIVES_ATTACHMENT = {PARACHUTE: 0, ANVIL: 1}  # powerup -> attachment the rivals get
JUDGED = (CAKE, BOWLING, SWATTER, PARACHUTE, ANVIL)  # items whose hits we can tell, so only these can be wasted


class HitDetector:
    """Tells when an item this kart fired really hit a rival. Call once per sim step.

    - Bowling ball, cake: a blown-up kart is thrown up while the velocity the game reports stays
      frozen. A rescue freezes it too but lifts slowly; a plain crash never does. It counts when we
      fired within `WINDOW` steps, the kart is ahead of where we fired and close, and no rival
      fired an explosive in that time.
    - Parachute, anvil: a rival gets the attachment right after we fire it.
    - Swatter: the game halves a swatted kart's top speed within two steps, so its speed falls to 7/6 of the new
      limit and then stays exactly on it. It counts for a kart close to us while our swatter is out. A kart
      that was already slower than the limit shows nothing and is missed.
    Other items (plunger, switch, bubblegum) leave no clear trace and never count, as a hit or as a
    shot: a plunger that hits and a rival that brakes look too much alike.
    """

    WINDOW = 70  # sim steps, ~3 s
    RANGE = 45.0  # metres
    FROZEN_STEPS = 3
    SWAT_RANGE = 6.0  # metres
    MIN_RISE = 0.5  # metres in FROZEN_STEPS: explosions 0.8-0.9, rescues ~0.2

    def __init__(self):
        self.t = 0
        self.uses = self.shots = self.pickups = self.hits = 0
        self.prev = None
        self.holding_fire = False
        self.shot = self.gift = None  # (time, place, direction) / (time, attachment)
        self.rival_shot = -10**6
        self.speeds = []  # of every kart, last four steps
        self.swatter_out = -10**6  # when our swatter was last out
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
            self.shots += bool(fire and held in JUDGED)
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
        hits += self._swatted(me, attachments, velocities, locations)
        self.prev = (powerups.copy(), attachments.copy(), velocities.copy(), locations.copy())
        self.hits += hits
        return hits

    def _swatted(self, me: int, attachments, velocities, locations) -> int:
        self.speeds = self.speeds[-3:] + [np.linalg.norm(velocities, axis=1)]
        if attachments[me] == SWATTER_OUT:
            self.swatter_out = self.t
        if len(self.speeds) < 4 or self.t - self.swatter_out > 3:
            return 0
        before, falling, limit, now = self.speeds
        pinned = (before > falling) & (np.abs(6 * falling - 7 * limit) < 0.03 * limit) & (np.abs(now - limit) < 0.01) & (limit > 5)
        near = np.linalg.norm(locations - locations[me], axis=1) < self.SWAT_RANGE
        return int((pinned & near & (np.arange(len(near)) != me)).sum())


def encode_state(info: dict, prev_action, num_karts: int, prev_forward_speed: float = None) -> np.ndarray:
    """Encode what a player knows besides the picture into a (STATE_DIM,) float32 vector.

    [0] place, [1:12] powerup, [12:18] attachment, [18] forward speed, [19] sideways speed,
    [20] change in forward speed since the last decision, [21:27] previous action, [27] how many of the powerup
    are left, [28] seconds left on the attachment (the bomb's timer), [29] on the shield, [30] in the air,
    [31] how long this drift has lasted, [32] being rescued, [33:35] nearest rival ahead: near, side.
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
    state[21:27] = np.asarray(prev_action, np.float32) - np.array([1, 1, 0, 0, 0, 0], np.float32)
    state[27] = min(info["powerup_count"] / 3, 2.0)
    state[28] = min(info["attachment_time"] / 10, 3.0)
    state[29] = min(info["shield_time"] / 10, 3.0)
    state[30] = info["jumping"]
    state[31] = min(info["drift_time"] / 3, 1.5)  # the boost grows at 1 s and at 3 s
    state[32] = info["rescuing"]
    state[33:35] = info["rival_near"], info["rival_side"]
    return state


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert a uint8 (H, W, 3) RGB frame to uint8 (H, W) luma."""
    return np.rint(rgb.astype(np.float32) @ _GRAY_WEIGHTS).astype(np.uint8)


def depth_to_byte(depth: np.ndarray) -> np.ndarray:
    """The game's depth picture (1 = sky) as uint8: black = far away, white = right in front.

    Nearly all of the game's values lie between 0.9 and 1; the root spreads them out.
    """
    return np.clip(255 * np.sqrt(np.clip(1 - np.asarray(depth, np.float32), 0, 1) / 0.45), 0, 255).astype(np.uint8)


def picture(rgb: np.ndarray, depth: np.ndarray, detail: int = 1) -> np.ndarray:
    """What the encoders see, uint8 (4, H, W): grey, depth, and how much redder and bluer than grey each
    spot is (128 = not at all). The game's picture is `detail` times larger; blocks of pixels are averaged,
    which keeps small things visible."""
    rgb, near = shrink(rgb, detail), shrink(depth_to_byte(depth), detail)
    luma = rgb @ _GRAY_WEIGHTS
    layers = np.stack([luma, near, (rgb[..., 0] - luma) / 2 + 128, (rgb[..., 2] - luma) / 2 + 128])
    return np.clip(np.rint(layers), 0, 255).astype(np.uint8)


def shrink(x: np.ndarray, by: int) -> np.ndarray:
    """Average of every block of `by` x `by` pixels of a uint8 picture, as float32."""
    total = sum(x[i::by, j::by].astype(np.uint16) for i in range(by) for j in range(by))
    return total.astype(np.float32) / by**2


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
