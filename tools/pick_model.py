"""Score the snapshots of a run properly and pick the best: on training tracks only, both ways, difficulty 1 and 2.

First every snapshot gets a few laps, then the best three get more; those new laps alone decide. The held-out
tracks are raced once, by the winner and by the old model.
Usage: python tools/pick_model.py runs/<run> --old models/driving-v1.5.pth
Finished parts are kept, so it can be started again.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from src.runlog import read_rows  # noqa: E402
from src.sectors import pace  # noqa: E402


def score(laps: list) -> float:
    """Mean share of the target pace, 0 for a lap that was not finished: being fast and getting there both count."""
    return float(np.mean([pace(lap) for lap in laps]))


def race(model: Path, out: Path, laps: int, held_out: int, envs: int) -> list:
    rows = []
    for way in ("false", "true"):
        folder = out / f"reverse-{way}"
        if not (folder / "done").exists():
            subprocess.run([sys.executable, "eval.py", "--model_path", str(model), "--laps", str(laps), "--held_out_laps",
                            str(held_out), "--difficulty", "1", "2", "--reverse", way, "--envs", str(envs), "--out_dir", str(folder)],
                           check=True, stdout=subprocess.DEVNULL)
            (folder / "done").touch()
        rows += read_rows(folder / "final.jsonl")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--old", type=Path, required=True, help="model to beat")
    p.add_argument("--every", type=int, default=2, help="score every n-th snapshot, counted from the last one")
    p.add_argument("--laps", type=int, nargs=2, default=(2, 5), help="laps per track, direction and difficulty in the two rounds")
    p.add_argument("--held_out_laps", type=int, default=10)
    p.add_argument("--envs", type=int, default=18)
    args = p.parse_args()
    snapshots = sorted(args.run_dir.glob("ppo-step*.pth"))[::-1][:: args.every]
    out = args.run_dir / "scores"
    first = {s: score(race(s, out / f"first-{s.stem}", args.laps[0], 0, args.envs)) for s in snapshots}
    print("first round", {s.stem: round(v, 3) for s, v in first.items()}, flush=True)
    finalists = sorted(first, key=first.get, reverse=True)[:3]
    second = {s: score(race(s, out / f"second-{s.stem}", args.laps[1], 0, args.envs)) for s in finalists}
    print("second round", {s.stem: round(v, 3) for s, v in second.items()}, flush=True)
    winner = max(second, key=second.get)
    shutil.copy(winner, args.run_dir / "ppo-picked.pth")
    result = {"picked": winner.stem, "first": {s.stem: v for s, v in first.items()}, "second": {s.stem: v for s, v in second.items()}}
    for name, model in (("picked", winner), ("old", args.old)):
        laps = race(model, out / name, args.laps[1], args.held_out_laps, args.envs)
        for split in ("train", "held_out"):
            for level in (1, 2):
                rows = [lap for lap in laps if lap["split"] == split and lap["difficulty"] == level]
                if rows:
                    result[f"{name} {split} difficulty {level}"] = {"finished": float(np.mean([r["finished"] for r in rows])), "pace": score(rows)}
    (args.run_dir / "picked.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
