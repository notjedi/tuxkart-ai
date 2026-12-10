"""Track geometry in plain numpy (replaces the sympy distance code).

Coordinates follow SuperTuxKart: x and z are horizontal, y is up.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackPose:
    segment: int
    offset: float  # signed horizontal distance to the centre line, metres
    half_width: float
    on_track: bool  # abs(offset) <= half_width
    heading_sin: float  # sin of the angle from the driving direction to the kart heading
    heading_cos: float


def _unit_xz(vec: np.ndarray) -> np.ndarray:
    """Project 3D vectors onto the xz plane and normalise; returns (..., 2) as (x, z)."""
    xz = np.stack([vec[..., 0], vec[..., 2]], axis=-1)
    norm = np.linalg.norm(xz, axis=-1, keepdims=True)
    return xz / np.maximum(norm, 1e-8)


class TrackGeometry:
    """Nearest-segment queries against a track's centre-line path.

    :param path_nodes: (N, 2, 3) start and end point of each path segment
    :param path_width: (N, 1) or (N,) full track width at each segment
    :param flip_direction: negate the driving direction (for reversed tracks)
    """

    def __init__(self, path_nodes: np.ndarray, path_width: np.ndarray, flip_direction: bool = False):
        self.path_nodes = np.asarray(path_nodes, dtype=np.float64)
        self.path_width = np.asarray(path_width, dtype=np.float64)
        self.flip_direction = flip_direction

        self._start = self.path_nodes[:, 0]
        self._vec = self.path_nodes[:, 1] - self._start
        self._len_sq = np.maximum(np.sum(self._vec**2, axis=1), 1e-12)
        direction = _unit_xz(self._vec)
        self._dir = -direction if flip_direction else direction
        self._half_width = self.path_width.reshape(len(self.path_nodes)) / 2.0

    def query(self, location: np.ndarray, front: np.ndarray) -> TrackPose:
        location = np.asarray(location, dtype=np.float64)
        front = np.asarray(front, dtype=np.float64)

        rel = location - self._start
        t = np.clip(np.sum(rel * self._vec, axis=1) / self._len_sq, 0.0, 1.0)
        closest = self._start + t[:, None] * self._vec
        seg = int(np.argmin(np.sum((location - closest) ** 2, axis=1)))

        d = self._dir[seg]
        v = rel[seg]
        offset = float(d[0] * v[2] - d[1] * v[0])

        h = _unit_xz(front - location)
        heading_sin = float(d[0] * h[1] - d[1] * h[0])
        heading_cos = float(d[0] * h[0] + d[1] * h[1])

        half_width = float(self._half_width[seg])
        return TrackPose(
            segment=seg,
            offset=offset,
            half_width=half_width,
            on_track=abs(offset) <= half_width,
            heading_sin=heading_sin,
            heading_cos=heading_cos,
        )
