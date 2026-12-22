"""Drifts that last, the rescue button, and what counts as touching an item."""
from types import SimpleNamespace

import numpy as np
import pystk
import pytest

from src.buttons import DRIFT_STEPS, RESCUE_WAIT, Buttons
from src.items import ItemEvents, rival_ahead
from src.starts import STARTS, choose


def hold(buttons, n, drift=False, turning=True, rescue=False, speed=15.0):
    return [buttons.press(drift, turning, rescue, speed) for _ in range(n)]


def test_a_drift_is_held_long_enough_for_the_boost():
    b = Buttons()
    pressed = hold(b, 1, drift=True) + hold(b, 60)  # chosen once, then no more
    assert sum(d for d, _ in pressed) == DRIFT_STEPS and all(d for d, _ in pressed[:DRIFT_STEPS])
    assert b.drifts == 1


def test_a_drift_goes_on_while_chosen():
    b = Buttons()
    assert all(d for d, _ in hold(b, 70, drift=True)) and b.drifts == 0
    hold(b, 1)
    assert b.drifts == 1


def test_no_drift_without_a_turn_or_speed_and_none_after_a_crash():
    assert not any(d for d, _ in hold(Buttons(), 5, drift=True, turning=False))
    assert not any(d for d, _ in hold(Buttons(), 5, drift=True, speed=9.0))
    b = Buttons()
    hold(b, 5, drift=True)
    assert not hold(b, 1, drift=True, speed=1.0)[0][0] and b.drifts == 0


def test_rescue_is_one_press_then_a_pause():
    b = Buttons()
    pressed = [r for _, r in hold(b, 2 * RESCUE_WAIT, rescue=True)]
    assert np.flatnonzero(pressed).tolist() == [0, RESCUE_WAIT] and b.rescues == 2
    assert Buttons().rescuing is False


def item(kind, *where):
    return SimpleNamespace(type=getattr(pystk.Item.Type, kind), location=where)


def test_item_events():
    e, items = ItemEvents(), [item("NITRO_BIG", 0, 0, 5), item("BANANA", 0, 0, 10), item("BUBBLEGUM", 0, 0, 20)]
    see = lambda z, mine=9, rival=9: e.update(items, (0.0, 0.0, z), 0, [mine, rival])
    assert see(0) == set() and see(4) == {"nitro"} and see(5) == set()  # once, not every step
    assert see(9) == set()  # near a banana that somebody just took
    assert see(9.5, mine=2) == {"bananas"}  # it gave us a bomb
    assert see(20, mine=2) == {"bananas"}  # gum
    for _ in range(30):
        assert see(30, mine=2) == set()
    assert see(31, mine=9, rival=2) == {"bombs_passed"}
    assert e.counts == {"nitro": 1, "bananas": 2, "bombs_passed": 1}


def test_a_bomb_that_goes_off_or_comes_straight_back_is_not_passed():
    e = ItemEvents()
    see = lambda mine, rival: e.update([], (0.0, 0, 0), 0, [mine, rival])
    for _ in range(30):
        see(2, 9)
    assert see(9, 9) == set()
    see(2, 9)
    assert see(9, 2) == set()  # had it for one step only


def test_rival_ahead_reports_the_nearest_in_front_only():
    me, nose = (0.0, 0, 0), (0.0, 0, 1)
    assert rival_ahead(me, nose, [(0, 0, -3), (0, 0, 90)]) == (0.0, 0.0)
    near, side = rival_ahead(me, nose, [(0, 0, 30), (6, 0, 8), (0, 0, -3)])
    assert near == pytest.approx(0.75) and side == pytest.approx(0.6)  # to the right


def test_starts_keep_their_shares_and_skip_what_a_track_lacks():
    rng, everything = np.random.RandomState(0), dict(bend=[1], item=[[1]], lost=[0], bomb=[1])
    picks = [choose(STARTS, everything, rng) for _ in range(20000)]
    for kind, share in STARTS.items():
        assert picks.count(kind) / 20000 == pytest.approx(share, abs=0.015)
    assert sum(STARTS.values()) == pytest.approx(1)
    assert "bomb" not in {choose(STARTS, {**everything, "bomb": []}, rng) for _ in range(500)}
    assert choose({"grid": 1.0}, everything, rng) == "grid"
