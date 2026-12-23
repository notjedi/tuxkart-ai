import numpy as np
import pytest

from src.sectors import CAP, ON_TARGET, SECTORS, SectorClock, pace, pay, targets
from src.utils import STK

GOAL = [5.0] + [4.0] * 9


def drive(clock, speed, start=-10.0, until=1000.0, time=0.0, dt=0.045, finish=True):
    """Pay for a drive at a steady speed on a 1000 m lap."""
    metres, total = start, 0.0
    while metres < until:
        total += clock.update(time, metres)
        metres, time = metres + speed * dt, time + dt
    if finish:
        total += clock.update(time, until, finish_time=time)
    return total


def test_every_tenth_closer_to_the_target_doubles_the_pay():
    assert pay(1.0) == pytest.approx(ON_TARGET)
    assert pay(1.1) == pytest.approx(ON_TARGET / 2) and pay(1.2) == pytest.approx(ON_TARGET / 4)
    assert pay(0.9) == pytest.approx(CAP) and pay(0.5) == CAP


def test_a_race_is_paid_for_every_sector():
    clock = SectorClock(GOAL, 1000.0)
    total = drive(clock, 25.0)
    assert len(clock.ratios) == SECTORS
    assert clock.ratios[0] == pytest.approx(110 / 25 / 5, abs=0.02)  # the way from the grid counts
    assert clock.ratios[1:] == pytest.approx([1.0] * 9, abs=0.02)
    assert total == pytest.approx(sum(pay(r) for r in clock.ratios), abs=0.01)
    assert drive(SectorClock(GOAL, 1000.0), 30.0) > total > drive(SectorClock(GOAL, 1000.0), 20.0)


def test_a_practice_drive_is_paid_only_for_whole_sectors():
    clock = SectorClock(GOAL, 1000.0, race=False)
    drive(clock, 25.0, start=250.0, until=480.0, time=3.0, finish=False)
    assert clock.ratios == pytest.approx([1.0], abs=0.02)  # 300 to 400 m
    near_the_line = SectorClock(GOAL, 1000.0, race=False)
    drive(near_the_line, 25.0, start=-30.0, until=150.0, finish=False)
    assert near_the_line.ratios == []  # the first sector needs a start on the grid
    over_the_line = SectorClock(GOAL, 1000.0, race=False)
    drive(over_the_line, 25.0, start=880.0, until=1300.0, finish=False)
    assert len(over_the_line.ratios) == 1


def test_standing_still_or_an_unmeasured_track_pays_nothing():
    clock = SectorClock(GOAL, 1000.0)
    assert sum(clock.update(0.045 * i, 50.0) for i in range(500)) == 0
    assert drive(SectorClock(None, 1000.0), 25.0) == 0


def test_there_are_targets_for_every_race():
    for track in STK.TRACKS:
        for reverse in (False, True):
            laps = [sum(targets(track, reverse, d)) for d in (0, 1, 2)]
            assert len(targets(track, reverse, 1)) == SECTORS and laps[0] > laps[1] >= laps[2] - 0.05
    assert sum(targets("lighthouse", False, 1)) == pytest.approx(39.6, abs=0.1)
    assert sum(targets("lighthouse", False, 2)) == pytest.approx(35.0, abs=0.1)


def test_pace_needs_a_finish():
    lap = dict(track="lighthouse", reverse=False, difficulty=1, finished=True, finish_time=39.6 * 2)
    assert pace(lap) == pytest.approx(0.5, abs=0.01) and pace({**lap, "finished": False}) == 0


@pytest.mark.slow
def test_the_games_own_driver_is_a_bit_slower_than_the_targets_everywhere():
    from src.utils import make_env

    env = make_env(0, "ld", {"track": ["lighthouse"], "kart": "tux", "ai_controlled": True, "difficulty": 1}, 4000)()
    try:
        env.reset()
        done = False
        while not done:
            _, _, done, info = env.step(np.array([2, 1, 0, 0, 0, 0]))
    finally:
        env.close()
    s = info["summary"]
    assert info["finish_time"] > 0 and len(s["sectors"]) == SECTORS and s["difficulty"] == 1
    assert 1.0 < np.median(s["sectors"]) < 1.4 and max(s["sectors"]) < 2
    assert s["reward_parts"]["sector"] == pytest.approx(sum(pay(r) for r in s["sectors"]), abs=0.05)
    whole = sum(r * t for r, t in zip(s["sectors"], targets("lighthouse", False, 1)))
    assert whole == pytest.approx(info["finish_time"], abs=0.1)


@pytest.mark.slow
def test_harder_races_come_with_the_next_episode():
    from src.utils import make_env

    env = make_env(0, "ld", {"track": ["lighthouse"], "kart": "tux", "reverse": False}, 20, stick_episodes=3)()
    seen = []
    try:
        for shares in (None, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
            env.set_difficulties(shares)
            for _ in range(4):
                env.reset()
                done = False
                while not done:
                    _, _, done, info = env.step(np.array([2, 1, 0, 0, 0, 0]))
                seen.append(info["difficulty"])
    finally:
        env.close()
    assert seen == [1] * 4 + [0] * 4 + [2] * 4
