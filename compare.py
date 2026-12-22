"""Compare training runs side by side from their evals.jsonl files.

Usage: .venv/bin/python compare.py runs/v1-baseline runs/v1.1-short
"""
import argparse
from pathlib import Path

import numpy as np

from src.runlog import read_rows


def last_evals(run: Path) -> list:
    """The run's final evaluation: `final.jsonl` from eval.py if present, else its last in-training eval."""
    rows = read_rows(Path(run) / "final.jsonl") or read_rows(Path(run) / "evals.jsonl")
    last = max((r["step"] for r in rows), default=None)
    return [r for r in rows if r["step"] == last]


def cell(laps: list) -> str:
    """finished/laps, mean lap progress, then mean time and place of the finished laps."""
    if not laps:
        return "-"
    finished = [r for r in laps if r["finished"]]
    text = f"{len(finished)}/{len(laps)}  {np.mean([r['progress'] for r in laps]):.2f}"
    if finished:
        text += f"  {np.mean([r['finish_time'] for r in finished]):.0f}s  P{np.mean([r['place'] for r in finished]):.1f}"
    return text


def table(runs: list) -> str:
    evals = {Path(r).name: last_evals(r) for r in runs}
    rows = [("track (finished/laps, progress, time, place)", list(evals))]
    for split, title in (("held_out", "ALL HELD-OUT"), ("train", "ALL TRAINING")):
        of_split = {name: [r for r in laps if r["split"] == split] for name, laps in evals.items()}
        rows.append((title, [cell(laps) for laps in of_split.values()]))
        for track in sorted({r["track"] for laps in of_split.values() for r in laps}):
            rows.append((f"  {track}", [cell([r for r in laps if r["track"] == track]) for laps in of_split.values()]))
    widths = [max(len(r[0]) for r in rows)] + [max(len(r[1][i]) for r in rows) for i in range(len(evals))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip([name] + cells, widths)).rstrip() for name, cells in rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", type=Path, nargs="+")
    print(table(p.parse_args().runs))
