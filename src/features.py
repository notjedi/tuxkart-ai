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
