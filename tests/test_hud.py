from src.hud import LapTimes, clock, ordinal


def test_ordinals():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21)] == ["st", "nd", "rd", "th", "th", "th", "th", "st"]


def test_clock():
    assert [clock(s) for s in (-1, 0, 9.96, 39.6, 75.25)] == ["0:00.0", "0:00.0", "0:09.9", "0:39.6", "1:15.2"]


def test_a_lap_time_is_shown_for_a_while_and_a_finish_time_stays():
    laps, shown = LapTimes(100.0, 3), {}
    for t in range(0, 41):  # kart 0 does 10 m/s, kart 1 does 5 m/s
        distances = [-5 + 10 * t, -5 + 5 * t]
        shown[t] = laps.update(distances, float(t), [31.0 if t >= 31 else 0.0, 0.0])
    assert shown[10] == [None, None]
    assert [shown[t][0] for t in (11, 15, 16, 20)] == [11.0, 11.0, None, None]  # the first lap counts from the start
    assert [shown[t][0] for t in (21, 25, 26)] == [10.0, 10.0, None]
    assert [shown[t][0] for t in (31, 40)] == [31.0, 31.0]  # the whole race, for good
    assert [shown[t][1] for t in (20, 21, 26, 40)] == [None, 21.0, None, None]


def test_rolling_back_over_the_line_is_not_another_lap_and_a_restart_forgets():
    laps = LapTimes(100.0, 2)
    for t, d in enumerate((50, 101, 99, 101)):
        shown = laps.update([d], float(t), [0.0])
    assert shown == [1.0]
    laps.restart()
    assert laps.update([-5.0], 0.1, [0.0]) == [None]
