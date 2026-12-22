import json

import numpy as np
import pytest
import torch

import compare
from src.runlog import RunLog
from src.utils import STK


class Writer:
    def __init__(self):
        self.scalars = {}

    def add_scalar(self, tag, value, step):
        self.scalars[tag] = value

    def close(self):
        pass


def lap(track, split="held_out", finished=True, **kw):
    return {"track": track, "split": split, "finished": finished, "progress": 1.0 if finished else 0.4,
            "finish_time": 60.0 if finished else 0.0, "place": 2, "return": 5.0, "length": 700,
            "reason": "finished" if finished else "Stuck", "mean_speed": 18.0, "off_track_share": 0.1,
            "reward_parts": {"progress": 6.0, "time": -1.0}, "action_share": {"drift": 0.5}, **kw}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_held_out_tracks_are_never_training_tracks():
    assert set(STK.HELD_OUT) == {"xr591", "candela_city"}
    assert not set(STK.HELD_OUT) & set(STK.TRAIN_TRACKS)
    assert set(STK.HELD_OUT) | set(STK.TRAIN_TRACKS) == set(STK.TRACKS)


def test_train_refuses_held_out_and_random_tracks():
    import train

    assert train.parse_args([]).track == STK.TRAIN_TRACKS
    for bad in ("xr591", "candela_city", "random"):
        with pytest.raises(SystemExit):
            train.parse_args(["--track", "lighthouse", bad])


def test_config_records_settings_and_commit(tmp_path):
    RunLog(tmp_path, Writer()).write_config({"lr": 0.1, "path": tmp_path})
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["args"]["lr"] == 0.1 and config["commit"] and config["torch"] == torch.__version__
    assert config["reward"]["FINISH"] > 0 and config["held_out"] == list(STK.HELD_OUT)


def test_every_episode_and_update_is_written(tmp_path):
    w = Writer()
    log = RunLog(tmp_path, w)
    log.episodes([lap("lighthouse", "train"), lap("abyss", "train", False)], 100)
    log.update({"entropy": np.float32(1.5)}, {"sps": 9.0}, 100)
    saved = rows(tmp_path / "episodes.jsonl")
    assert [r["track"] for r in saved] == ["lighthouse", "abyss"] and saved[0]["step"] == 100
    assert saved[0]["reward_parts"] == {"progress": 6.0, "time": -1.0}
    assert rows(tmp_path / "updates.jsonl")[0]["entropy"] == 1.5
    assert w.scalars["charts/finish_rate"] == 0.5 and w.scalars["reward/progress"] == 6.0
    assert w.scalars["tracks/abyss/progress"] == pytest.approx(0.4)


def test_eval_splits_are_logged_apart(tmp_path):
    w = Writer()
    RunLog(tmp_path, w).evals([lap("xr591", finished=False), lap("lighthouse", "train")], 200)
    assert w.scalars["eval_held_out/finish_rate"] == 0 and w.scalars["eval_train/finish_rate"] == 1
    assert len(rows(tmp_path / "evals.jsonl")) == 2


def test_compare_uses_the_last_eval_step_of_each_run(tmp_path):
    for name, last in (("a", False), ("b", True)):
        log = RunLog(tmp_path / name, Writer())
        log.evals([lap("xr591", finished=False)], 100)
        log.evals([lap("xr591", finished=last), lap("lighthouse", "train")], 200)
    table = compare.table([tmp_path / "a", tmp_path / "b"])
    line = next(l for l in table.splitlines() if "xr591" in l)
    assert "0/1" in line and "1/1" in line
