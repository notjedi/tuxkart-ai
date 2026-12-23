"""Write src/sectors.json: the target time of every sector, from races between the game's own drivers.

Usage: PYTHONPATH=. python tools/measure_sectors.py [--races 8] [--workers 14]
Track geometry is used for scoring only; the policy never sees a sector or its target.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pystk

from src.features import PathDistance
from src.geometry import TrackGeometry
from src.sectors import FILE, SECTORS
from src.utils import STK

# A person's best laps on lighthouse, forward, by difficulty, and how the game's drivers do there on the same
# computer (middle winning time of 24 races). Not measured here: on another computer the drivers can be 2 s slower.
BEST, DRIVERS = {1: 39.6, 2: 35.0}, {1: 45.3, 2: 35.7}
MARGIN = {d: BEST[d] / DRIVERS[d] for d in BEST}
MARGIN[0] = MARGIN[1]  # nobody timed difficulty 0
MAX_STEPS = 7000


def race(job) -> tuple:
    """Seconds at which the winner had driven each tenth of the lap, or None if nobody finished."""
    track, reverse, difficulty, seed = job
    config = STK.get_race_config(track, "tux", 5, 1, reverse, difficulty, ai_controlled=True)
    config.seed = seed
    game = pystk.Race(config)
    game.start()
    state, info = pystk.WorldState(), pystk.Track()
    game.step()
    info.update()
    length = float(info.length)
    distances = PathDistance(TrackGeometry(np.asarray(info.path_nodes), np.asarray(info.path_width)),
                             np.asarray(info.path_distance), length)
    times, metres, winner = [], [], None
    for _ in range(MAX_STEPS):
        game.step()
        state.update()
        times.append(float(state.time))
        metres.append(distances.update([k.location for k in state.karts]))
        done = [i for i, k in enumerate(state.karts) if k.finish_time > 0]
        if done:
            winner = min(done, key=lambda i: state.karts[i].finish_time)
            finish = float(state.karts[winner].finish_time)
            break
    game.stop()
    if winner is None:
        return job, None
    furthest = np.maximum.accumulate(np.array(metres)[:, winner])
    marks = np.arange(1, SECTORS) * length / SECTORS
    return job, [float(np.interp(m, furthest, times)) for m in marks] + [finish]


def _start():
    pystk.init(STK.get_graphic_config("none"))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--races", type=int, default=8)
    p.add_argument("--workers", type=int, default=14)
    args = p.parse_args()
    jobs = [(t, r, d, s) for t in STK.TRACKS for r in (False, True) for d in (0, 1, 2) for s in range(1, args.races + 1)]
    laps = {}
    with mp.get_context("spawn").Pool(args.workers, _start, maxtasksperchild=20) as pool:
        for (track, reverse, difficulty, _), marks in pool.imap_unordered(race, jobs):
            if marks is not None:
                laps.setdefault((track, reverse, difficulty), []).append(marks)
    out, before = {}, {}
    for (track, reverse, difficulty), marks in sorted(laps.items()):
        splits = np.median(np.diff(np.array(marks), axis=1, prepend=0.0), axis=0)
        lap = float(np.median([m[-1] for m in marks])) * MARGIN[difficulty]
        if (track, reverse) == ("lighthouse", False):
            lap = BEST.get(difficulty, lap)
        # karts are faster on a higher difficulty, so its target must not be slower
        lap = before[track, reverse] = min(lap, before.get((track, reverse), lap))
        times = splits / splits.sum() * lap
        out.setdefault(track, {}).setdefault("reversed" if reverse else "forward", {})[str(difficulty)] = [round(float(t), 2) for t in times]
        print(f"{track:22} {'rev' if reverse else 'fwd'} {difficulty}  races {len(marks)}  target {lap:6.1f}  " + " ".join(f"{t:5.1f}" for t in times))
    Path(FILE).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
