"""A lap is split into sectors, each with its own target time. Used to score driving, never as a model input.

The targets are how fast the game's own drivers win on that track, direction and difficulty, cut by the margin
the user has over them on lighthouse (tools/measure_sectors.py writes sectors.json).
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SECTORS = 10  # per lap, equally long
FILE = Path(__file__).with_name("sectors.json")
ON_TARGET, CAP = 2.0, 4.0  # pay for a sector on target, and at most
STEP = 0.10  # this much closer to the target doubles the pay


@lru_cache(maxsize=1)
def _all() -> dict:
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def targets(track: str, reverse: bool, difficulty: int) -> list:
    """Seconds for each sector, or None if this track was never measured."""
    return _all().get(track, {}).get("reversed" if reverse else "forward", {}).get(str(difficulty))


def pace(lap: dict) -> float:
    """Share of the target pace of a finished lap (1 = on target, more = faster); 0 if it was not finished."""
    goal = targets(lap["track"], lap.get("reverse", False), lap.get("difficulty", 1))
    return sum(goal) / lap["finish_time"] if goal and lap["finished"] else 0.0


def pay(ratio: float) -> float:
    """Bonus for a sector driven in `ratio` times its target time."""
    return float(min(ON_TARGET * 2 ** ((1 - ratio) / STEP), CAP))


class SectorClock:
    """Times the sectors of the first lap. Only a sector driven from its start to its end counts, so a practice
    drive that begins in the middle of one is paid from the next one on.

    :param goal: seconds per sector (see `targets`); None = no pay
    :param race: the last sector ends at the finish line; practice drives have none and end it by the metres
    """

    def __init__(self, goal: list, track_length: float, race: bool = True):
        self.goal, self.length, self.race = goal, track_length / SECTORS, race
        self.sector = self.since = self.last = None
        self.ratios = []

    def update(self, time: float, furthest: float, finish_time: float = None) -> float:
        """Call once per sim step with the race clock and the furthest metres driven; returns the pay."""
        if self.goal is None:
            return 0.0
        last, self.last = self.last, (time, furthest)
        sector = int(np.floor(furthest / self.length))
        if last is None:
            self.sector = max(sector, 0)
            self.since = 0.0 if self.race and furthest < self.length / 2 else None  # the race clock starts the first sector
            return 0.0
        if finish_time is not None:  # the line decides, not the metres
            return self._close(finish_time) if self.sector == SECTORS - 1 else 0.0
        if sector <= self.sector or self.sector >= SECTORS or self.race and sector >= SECTORS:
            return 0.0
        mark = sector * self.length
        t = last[0] + (time - last[0]) * (mark - last[1]) / max(furthest - last[1], 1e-9)
        earned = self._close(t)
        self.sector, self.since = sector, t
        return earned

    def _close(self, t: float) -> float:
        if self.since is None:
            return 0.0
        ratio = (t - self.since) / self.goal[self.sector]
        self.since = None
        self.ratios.append(round(ratio, 3))
        return pay(ratio)
