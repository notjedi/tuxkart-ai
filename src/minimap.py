"""Track map and F1-style sector times for play.py. Only for people watching: the model never gets any of this."""
import json
from pathlib import Path

import numpy as np

SECTORS = 10
RECORD, BEST, SLOWER = "record", "best", "slower"  # purple, green, yellow


class MapView:
    """Turns track coordinates into pixels, seen from above. The longer side is `size` pixels."""

    def __init__(self, path_nodes, path_distance, track_length: float, size: int, margin: int = 12):
        ends = np.asarray(path_nodes, np.float64)[:, :, [0, 2]]
        low, high = ends.min(axis=(0, 1)), ends.max(axis=(0, 1))
        self.scale = (size - 2 * margin) / max((high - low).max(), 1e-6)
        self.middle = (low + high) / 2
        self.size = np.ceil((high - low) * self.scale + 2 * margin).astype(int)  # width, height
        self.lines = self.pixels(ends)  # (N, 2, 2)
        middles = np.asarray(path_distance, np.float64).reshape(-1, 2).mean(axis=1)
        self.sectors = np.clip(middles / track_length * SECTORS, 0, SECTORS - 1).astype(int)

    def pixels(self, points) -> np.ndarray:
        """(..., 2) of (x, z) in metres -> (..., 2) of pixels; z points up on the screen."""
        return (np.asarray(points, np.float64) - self.middle) * [self.scale, -self.scale] + self.size / 2


class SectorTimes:
    """Times every kart over every sector, and rates yours as F1 does.

    `record`: the fastest anyone has driven it. `best`: your own fastest. `slower`: neither.
    The first sector of a race is kept apart ("start"): it begins almost from standstill.
    """

    def __init__(self, track_length: float, laps: int, me: int, saved: dict = None):
        self.sector_length, self.last, self.me = track_length / SECTORS, laps * SECTORS, me
        saved = saved or {}
        self.records, self.bests = dict(saved.get("records", {})), dict(saved.get("bests", {}))
        self.restart()

    def restart(self):
        self.previous = self.time = self.crossed = self.entered = None
        self.ratings = [None] * SECTORS  # of your latest time in each sector
        self.latest = None  # (sector, seconds, seconds to the record before it, None if there was none)

    def update(self, distances, time: float):
        """`distances`: metres past the start line of every kart; `time`: seconds. Call once per step."""
        distances = np.asarray(distances, np.float64)
        if self.previous is None:
            self.crossed = np.zeros(len(distances), int)  # sector lines crossed so far, the start line included
            self.entered = np.full(len(distances), np.nan)
            self.previous, self.time = distances, time
            return
        for kart in range(len(distances)):
            line = self.crossed[kart] * self.sector_length
            if self.crossed[kart] > self.last or distances[kart] < line:
                continue
            moved = distances[kart] - self.previous[kart]
            part = np.clip((line - self.previous[kart]) / moved, 0, 1) if moved > 0 else 1.0
            crossed_at = self.time + part * (time - self.time)
            if self.crossed[kart] > 0:
                self._finish(kart, self.crossed[kart] - 1, float(crossed_at - self.entered[kart]))
            self.entered[kart] = crossed_at
            self.crossed[kart] += 1
        self.previous, self.time = distances, time

    def _finish(self, kart: int, index: int, seconds: float):
        key = "start" if index == 0 else str(index % SECTORS)
        record = self.records.get(key)
        if kart == self.me:
            best = self.bests.get(key)
            if record is None or seconds < record:
                rating = RECORD
            else:
                rating = BEST if best is None or seconds < best else SLOWER
            self.ratings[index % SECTORS] = rating
            self.latest = (index % SECTORS, seconds, None if record is None else seconds - record)
            self.bests[key] = seconds if best is None else min(best, seconds)
        self.records[key] = seconds if record is None else min(record, seconds)

    def saved(self) -> dict:
        return {"records": self.records, "bests": self.bests}


def load_times(path: Path, race: str) -> dict:
    return json.loads(path.read_text()).get(race, {}) if path.exists() else {}


def save_times(path: Path, race: str, times: dict):
    everything = json.loads(path.read_text()) if path.exists() else {}
    everything[race] = times
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(everything, indent=1))
