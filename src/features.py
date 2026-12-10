"""Policy state features, grayscale conversion and the progress reward term.

Runs inside the game worker processes, so it must stay numpy-only (no torch).
"""
import numpy as np

STATE_DIM = 31
POWERUP_COUNT = 11  # pystk.Powerup.Type values 0..10
ATTACHMENT_VALUES = (9, 0, 1, 2, 3, 6)  # pystk.Attachment.Type values; 9 = NOTHING
ACTION_SCALE = np.array([1, 1, 2, 1, 1, 1], np.float32)  # max of each action head

SPEED_SCALE = 30.0
OFFSET_CLIP = 2.0
_GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], np.float32)


def encode_state(info: dict, prev_action: np.ndarray, num_karts: int) -> np.ndarray:
    """Encode race facts into a fixed (STATE_DIM,) float32 vector, each roughly in [-1, 1]."""
    state = np.zeros(STATE_DIM, np.float32)
    state[0] = float(info["nitro"])
    state[1] = (info["position"] - 1) / max(num_karts - 1, 1)

    powerup = int(info["powerup"])
    if 0 <= powerup < POWERUP_COUNT:
        state[2 + powerup] = 1.0
    attachment = int(info["attachment"])
    if attachment in ATTACHMENT_VALUES:
        state[13 + ATTACHMENT_VALUES.index(attachment)] = 1.0

    state[19] = info["speed"] / SPEED_SCALE
    state[20] = info["heading_sin"]
    state[21] = info["heading_cos"]
    state[22] = np.clip(info["offset"] / max(info["half_width"], 1e-6), -OFFSET_CLIP, OFFSET_CLIP)
    state[23] = float(info["on_track"])
    state[24] = info["progress"]
    state[25:31] = np.asarray(prev_action, np.float32) / ACTION_SCALE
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
