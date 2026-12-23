import numpy as np
import pytest

from src.minimap import BEST, RECORD, SECTORS, SLOWER, MapView, SectorTimes, load_times, save_times


def drive(times, speeds, start=-5.0, dt=0.1, steps=2000):
    """Every kart at its own constant speed (m/s)."""
    for i in range(steps):
        times.update(start + np.array(speeds) * i * dt, i * dt)


def test_sector_time_is_exact_between_steps():
    times = SectorTimes(100.0, laps=1, me=0)
    drive(times, [7.0])
    assert times.bests["start"] == pytest.approx(10 / 7)
    assert len(times.bests) == SECTORS
    assert times.ratings == [RECORD] * SECTORS


def test_faster_rival_ahead_takes_the_record():
    times = SectorTimes(100.0, laps=1, me=0)
    drive(times, [5.0, 10.0])
    assert times.ratings == [BEST] * SECTORS  # first time here, so your own best
    assert times.records["3"] == pytest.approx(1.0)
    assert times.latest == (SECTORS - 1, pytest.approx(2.0), pytest.approx(1.0))
    times.restart()
    drive(times, [4.0, 4.0])
    assert times.ratings == [SLOWER] * SECTORS


def test_going_back_over_a_line_does_not_count_twice():
    times = SectorTimes(100.0, laps=1, me=0)
    for i, d in enumerate([-1, 1, 9, 11, 8, 11, 15]):
        times.update([d], float(i))
    assert times.crossed[0] == 2
    assert times.ratings[0] == RECORD and times.ratings[1] is None


def test_nothing_counts_after_the_finish():
    times = SectorTimes(100.0, laps=2, me=0)
    drive(times, [10.0])
    assert times.crossed[0] == 2 * SECTORS + 1
    assert set(times.records) == {"start"} | {str(i) for i in range(SECTORS)}


def test_last_sector_counts_when_the_game_stops_just_before_the_line():
    times = SectorTimes(100.0, laps=1, me=0)
    for i in range(100):
        times.update([i * 1.0], float(i), [False])
    assert times.ratings[-1] is None
    for i in range(100, 103):
        times.update([99.2], float(i), [True])
    assert times.ratings[-1] == RECORD
    assert times.latest == (SECTORS - 1, pytest.approx(10.0), None)


def test_times_are_kept_per_race(tmp_path):
    path = tmp_path / "runs" / "times.json"
    assert load_times(path, "a") == {"records": {}, "bests": {}}
    save_times(path, "a", {"records": {"1": 2.0}, "bests": {}})
    save_times(path, "b", {"records": {}, "bests": {}})
    assert load_times(path, "a")["records"] == {"1": 2.0}


def test_you_and_the_model_share_records_but_not_bests(tmp_path):
    path = tmp_path / "times.json"
    save_times(path, "a", {"records": {"1": 2.0}, "bests": {"1": 2.0}})
    save_times(path, "a", {"records": {"1": 3.0, "2": 1.0}, "bests": {"1": 3.0}}, "model")
    assert load_times(path, "a") == {"records": {"1": 2.0, "2": 1.0}, "bests": {"1": 2.0}}
    assert load_times(path, "a", "model")["bests"] == {"1": 3.0}


def test_map_fits_its_box_and_z_points_up():
    nodes = np.array([[[0, 5, 0], [0, 5, 100]], [[0, 5, 100], [50, 5, 100]]], float)
    view = MapView(nodes, [[0, 100], [100, 150]], 150.0, size=200, margin=10)
    assert list(view.size) == [110, 200]
    assert view.lines.min() >= 10 and (view.lines.max(axis=(0, 1)) <= view.size - 10).all()
    assert view.lines[0, 0, 1] > view.lines[0, 1, 1]  # further along z is higher up
    assert view.lines[1, 0, 0] < view.lines[1, 1, 0]
    assert list(view.sectors) == [3, 8]
