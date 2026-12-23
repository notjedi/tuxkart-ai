"""Track map and F1-style sector times for play.py and demo.py. Only for people watching: the model never gets any of this."""
import json
from pathlib import Path

import numpy as np

SECTORS = 10
TIMES = Path(__file__).parents[1] / "runs" / "play-sectors.json"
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

    def update(self, distances, time: float, finished=None):
        """`distances`: metres past the start line of every kart; `time`: seconds; `finished`: whether the game says
        each kart is done. It says so a little before our last line, and then the race stands still. Call once per step."""
        distances = np.array(distances, np.float64)
        if finished is not None and self.previous is not None:
            on_last = np.asarray(finished, bool) & (self.crossed == self.last)
            distances[on_last] = np.maximum(distances[on_last], self.last * self.sector_length)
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


def race_name(track: str, reverse: bool, difficulty: int) -> str:
    return f"{track} {'reversed' if reverse else 'forward'} difficulty {difficulty}"


def load_times(path: Path, race: str, driver: str = "bests") -> dict:
    """Everybody's records and one driver's own bests: "bests" is you, "model" the model."""
    kept = json.loads(path.read_text()).get(race, {}) if path.exists() else {}
    return {"records": kept.get("records", {}), "bests": kept.get(driver, {})}


def save_times(path: Path, race: str, times: dict, driver: str = "bests"):
    """Only ever improves what is in the file, so a game and a demo can run at the same time."""
    everything = json.loads(path.read_text()) if path.exists() else {}
    kept = everything.setdefault(race, {})
    for name, new in (("records", times["records"]), (driver, times["bests"])):
        old = kept.setdefault(name, {})
        old.update({key: min(seconds, old.get(key, seconds)) for key, seconds in new.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(everything, indent=1))


def draw_map(view, info, right: int, top: int, hud=None):
    """Draw the map with raylib, its top right corner at (right, top). `info`: where, me, ratings, sector_time.
    `hud`: one of `src.hud.STYLES`, for its panel, font and a legend."""
    import raylib as rl

    def colour(r, g, b, a=255):
        return rl.ffi.new("Color *", [r, g, b, a])[0]

    def at(point):
        return rl.ffi.new("Vector2 *", [left + point[0], top + point[1]])[0]

    width, height = (int(side) for side in view.size)
    wide = max(width, hud.MAP_WIDTH) if hud else width  # of the panel; the map sits in its middle
    left, dark = right - (wide + width) // 2, colour(12, 14, 20)
    paint = {RECORD: colour(186, 85, 255), BEST: colour(62, 214, 120), SLOWER: colour(255, 209, 71),
             None: colour(205, 210, 220)}
    if hud:
        hud.panel(right - wide, top, wide, height + hud.MAP_TEXT)
    else:
        panel = rl.ffi.new("Rectangle *", [left, top, width, height])[0]
        rl.DrawRectangleRounded(panel, 0.12, 8, colour(12, 14, 20, 110))
    for thick, pick in ((6.5, lambda s: dark), (3.5, lambda s: paint[info["ratings"][s]])):
        for (start, end), sector in zip(view.lines, view.sectors):
            rl.DrawLineEx(at(start), at(end), thick, pick(sector))
            rl.DrawCircleV(at(end), thick / 2, pick(sector))  # no gaps in the corners

    where = view.pixels(info["where"])
    for kart in sorted(range(len(where)), key=lambda k: k == info["me"]):  # you on top
        mine = kart == info["me"]
        rl.DrawCircleV(at(where[kart]), 7 if mine else 5, rl.WHITE if mine else dark)
        rl.DrawCircleV(at(where[kart]), 5 if mine else 3.5, colour(235, 50, 50) if mine else colour(70, 160, 255))

    if hud:
        hud.legend(paint, right, top + height + 4)
    if info["sector_time"]:
        sector, seconds, gap = info["sector_time"]
        line = f"S{sector + 1}  {seconds:.2f}" + (f"  {gap:+.2f}" if gap is not None else "")
        if hud:
            hud.text(line, right - 12, top + height + 27, 20, paint[info["ratings"][sector]], "right")
            return
        x, y = right - rl.MeasureText(line.encode(), 20), top + height + 8
        rl.DrawText(line.encode(), x + 1, y + 1, 20, rl.BLACK)
        rl.DrawText(line.encode(), x, y, 20, paint[info["ratings"][sector]])
