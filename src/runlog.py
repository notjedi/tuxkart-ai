"""Everything a training run leaves behind, in one folder, so runs can be compared later.

    config.json      arguments, reward constants, git commit, library versions
    episodes.jsonl   one line per training episode
    updates.jsonl    one line per PPO update (losses, speed)
    evals.jsonl      one line per evaluation lap
    videos/          held-out laps in colour
    tb/              TensorBoard events
"""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.env import STKReward
from src.features import ACTION_SPACE, STATE_DIM
from src.sectors import pace
from src.utils import STK

ROOT = Path(__file__).absolute().parents[1]


def git_commit() -> str:
    """Commit of the code, with "-dirty" for uncommitted changes. Copies without git set GIT_COMMIT."""
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        run = lambda *a: subprocess.check_output(("git", "-C", str(ROOT)) + a, text=True, stderr=subprocess.DEVNULL)
        dirty = run("status", "--porcelain", "--untracked-files=no").strip()
        return run("rev-parse", "HEAD").strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _plain(value):
    return value.item() if isinstance(value, np.generic) else str(value)


def append_rows(path: Path, rows: list):
    with open(path, "a") as f:
        for row in rows:
            f.write(json.dumps(row, default=_plain) + "\n")


def read_rows(path: Path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def _mean(rows: list, key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


class RunLog:
    """Writes each record both to TensorBoard and to the run's JSON-lines files."""

    def __init__(self, run_dir: Path, writer):
        self.dir, self.writer = Path(run_dir), writer
        self.dir.mkdir(parents=True, exist_ok=True)

    def write_config(self, args: dict, **extra):
        config = {
            "args": args, "commit": git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": sys.argv, "platform": platform.platform(), "torch": torch.__version__,
            "state_dim": STATE_DIM, "action_space": ACTION_SPACE, "reward": STKReward.settings(),
            "held_out": STK.HELD_OUT, **extra,
        }
        name = "config.json" if not (self.dir / "config.json").exists() else f"config-resume-{int(time.time())}.json"
        (self.dir / name).write_text(json.dumps(config, indent=2, default=_plain))

    def _scalars(self, prefix: str, rows: list, step: int):
        for key in ("return", "progress", "length", "mean_speed", "off_track_share"):
            if key in rows[0]:
                self.writer.add_scalar(f"{prefix}/{key}", _mean(rows, key), step)
        self.writer.add_scalar(f"{prefix}/finish_rate", _mean(rows, "finished"), step)
        finished = [r for r in rows if r["finished"]]
        if finished:
            self.writer.add_scalar(f"{prefix}/finish_place", _mean(finished, "place"), step)
            self.writer.add_scalar(f"{prefix}/finish_time", _mean(finished, "finish_time"), step)
            self.writer.add_scalar(f"{prefix}/pace", np.mean([pace(r) for r in finished]), step)
        for level in {r["difficulty"] for r in rows if "difficulty" in r}:
            same = [r for r in rows if r.get("difficulty") == level]
            self.writer.add_scalar(f"{prefix}/finish_rate_difficulty_{level}", _mean(same, "finished"), step)
        sectors = [ratio for r in rows for ratio in r.get("sectors", [])]
        if sectors:
            self.writer.add_scalar(f"{prefix}/sector_time_to_target", np.median(sectors), step)

    def episodes(self, episodes: list, step: int):
        if not episodes:
            return
        append_rows(self.dir / "episodes.jsonl", [{"step": step, **e} for e in episodes])
        everything, episodes = episodes, [e for e in episodes if e.get("start", "grid") == "grid"]
        for kind in {e.get("start", "grid") for e in everything} - {"grid"}:
            practice = [e for e in everything if e.get("start") == kind]
            self.writer.add_scalar(f"practice_{kind}/return", _mean(practice, "return"), step)
            for name in practice[0]["items"]:
                self.writer.add_scalar(f"practice_{kind}/{name}", np.mean([e["items"][name] for e in practice]), step)
            for name in ("drifts", "rescues"):
                self.writer.add_scalar(f"practice_{kind}/{name}", np.mean([e.get(name, 0) for e in practice]), step)
        if not episodes:
            return
        self._scalars("charts", episodes, step)  # full races only
        for name in ("drifts", "rescues"):
            self.writer.add_scalar(f"actions/{name}", np.mean([e.get(name, 0) for e in episodes]), step)
        for group, prefix in (("reward_parts", "reward"), ("action_share", "actions"), ("items", "items")):
            names = {n for e in episodes for n in e.get(group, {})}
            for name in names:
                self.writer.add_scalar(f"{prefix}/{name}", np.mean([e.get(group, {}).get(name, 0.0) for e in episodes]), step)
        for track in {e["track"] for e in episodes}:
            rows = [e for e in episodes if e["track"] == track]
            self.writer.add_scalar(f"tracks/{track}/progress", _mean(rows, "progress"), step)
            self.writer.add_scalar(f"tracks/{track}/return", _mean(rows, "return"), step)
        for reason in {e["reason"] for e in episodes}:
            count = sum(e["reason"] == reason for e in episodes)
            self.writer.add_scalar(f"episodes/reason_{reason.replace(' ', '_')}", count, step)

    def update(self, losses: dict, charts: dict, step: int):
        append_rows(self.dir / "updates.jsonl", [{"step": step, **losses, **charts}])
        for prefix, values in (("losses", losses), ("charts", charts)):
            for key, value in values.items():
                self.writer.add_scalar(f"{prefix}/{key}", value, step)

    def evals(self, laps: list, step: int):
        append_rows(self.dir / "evals.jsonl", [{"step": step, **lap} for lap in laps])
        for split in {lap["split"] for lap in laps}:
            self._scalars(f"eval_{split}", [lap for lap in laps if lap["split"] == split], step)
        for track in {lap["track"] for lap in laps}:
            rows = [lap for lap in laps if lap["track"] == track]
            self.writer.add_scalar(f"eval_tracks/{track}", _mean(rows, "progress"), step)

    def close(self):
        self.writer.close()
