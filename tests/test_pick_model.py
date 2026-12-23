import json
import sys

from tools import pick_model


def test_the_fastest_finisher_is_picked_without_looking_at_held_out_tracks(tmp_path, monkeypatch):
    seconds = {"ppo-step000000001": 80.0, "ppo-step000000002": 45.0, "ppo-step000000003": 60.0, "ppo-step000000004": 50.0, "old": 55.0}
    for name in seconds:
        (tmp_path / f"{name}.pth").write_text(name)
    raced = []

    def race(model, out, laps, held_out, envs):
        raced.append((model.stem, held_out))
        lap = dict(track="lighthouse", reverse=False, finished=True, finish_time=seconds[model.stem], split="train")
        rows = [{**lap, "difficulty": d} for d in (1, 2)]
        return rows + ([{**r, "split": "held_out", "track": "xr591"} for r in rows] if held_out else [])

    monkeypatch.setattr(pick_model, "race", race)
    monkeypatch.setattr(sys, "argv", ["pick_model.py", str(tmp_path), "--old", str(tmp_path / "old.pth"), "--every", "1"])
    pick_model.main()
    assert (tmp_path / "ppo-picked.pth").read_text() == "ppo-step000000002"
    result = json.loads((tmp_path / "picked.json").read_text())
    assert result["picked"] == "ppo-step000000002" and len(result["second"]) == 3
    assert [m for m, held_out in raced if held_out] == ["ppo-step000000002", "old"]
