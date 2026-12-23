from src.hud import clock, ordinal


def test_ordinals():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21)] == ["st", "nd", "rd", "th", "th", "th", "th", "st"]


def test_clock():
    assert [clock(s) for s in (-1, 0, 9.96, 39.6, 75.25)] == ["0:00.0", "0:00.0", "0:09.9", "0:39.6", "1:15.2"]
