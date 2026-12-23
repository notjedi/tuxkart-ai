"""comma.ai's openpilot driving model (1.0.1, "supercombo"), fed with game frames.

The model wants two views from a camera 1.22 m above the road, looking along the car: a narrow one and a
wide one. The game's camera sits about 1.2 m up, so both views are cut out of the game frame by turning
the picture until it looks along the kart.

Input layout, slices and view sizes follow openpilot (MIT licence): https://github.com/commaai/openpilot
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SHA256 = "586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c"
CAMERA_HEIGHT = 1.22
VIEW_SIZE = (512, 256)
NARROW = np.array([[910, 0, 256], [0, 910, 47.6], [0, 0, 1.0]])
WIDE = np.array([[455, 0, 256], [0, 455, 151.8], [0, 0, 1.0]])
DISTANCES = 192 * (np.arange(33) / 32) ** 2  # metres ahead at which lanes and edges are given

# where each answer sits in the 2580 outputs of this exact file
LANES, LANE_PROBS, EDGES = slice(0, 264), slice(528, 536), slice(536, 668)
SPEED, PLAN = 887, slice(917, 1412)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def pack(rgb: np.ndarray) -> np.ndarray:
    """(256, 512, 3) RGB -> (6, 128, 256) YUV420: four interleaved brightness planes, then U and V."""
    yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)
    y, uv = yuv[:256], yuv[256:].reshape(2, 128, 256)
    return np.stack([y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], uv[0], uv[1]])


class Openpilot:
    """Call it once per frame; it remembers the last seconds by itself until `reset`.

    Positions it returns are (forward, right, down) in metres, seen from the camera.
    """

    def __init__(self, path: Path, threads: int = 4):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: download it first, see 'Openpilot' in the README")
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"{path} is not the openpilot 1.0.1 model this code reads; download it again")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.names = [o.name for o in self.session.get_outputs()]
        self.views = None
        self.reset()

    def reset(self):
        self.memory = {
            i.name: np.zeros(i.shape, np.uint8 if "uint8" in i.type else np.float32)
            for i in self.session.get_inputs() if i.name.startswith("state_")
        }

    def __call__(self, rgb: np.ndarray, camera: np.ndarray, turn: np.ndarray) -> dict:
        """
        :param camera: 3x3 matrix from camera axes (right, down, forward) to pixels of `rgb`
        :param turn: 3x3 rotation from kart axes (right, down, forward) to camera axes
        """
        self.views = [
            cv2.warpPerspective(rgb, camera @ turn @ np.linalg.inv(view), VIEW_SIZE,
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            for view in (NARROW, WIDE)
        ]
        out = dict(zip(self.names, self.session.run(None, {
            **self.memory,
            "new_img": np.stack([pack(v) for v in self.views]),
            "desire": np.zeros(8, np.float32),  # no lane change
            "traffic_convention": np.array([[1, 0]], np.float32),  # drives on the right
            "action_t": np.array([[0.2, 0.5]], np.float32),  # steering and pedal delay, seconds
        })))
        self.memory = {name: out[f"next_{name}"] for name in self.memory}
        y = out["outputs"][0]
        return {
            "path": y[PLAN].reshape(33, 15)[:, :3],
            "lanes": y[LANES].reshape(4, 33, 2),  # (right, down) at each of DISTANCES
            "lane_probs": sigmoid(y[LANE_PROBS])[1::2],
            "edges": y[EDGES].reshape(2, 33, 2),
            "speed": float(y[SPEED]),
        }


def path_curvature(path: np.ndarray, kart: np.ndarray, look_ahead: float) -> float:
    """Curvature (1/m, right is positive) of the arc from the kart to the path `look_ahead` metres on."""
    forward = np.maximum.accumulate(path[:, 0])
    side = np.interp(kart[0] + look_ahead, forward, path[:, 1]) - kart[1]
    return float(2 * side / (look_ahead**2 + side**2))
