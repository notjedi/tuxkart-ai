"""Drifts that last, the rescue button, and what counts as touching an item."""
from types import SimpleNamespace

import numpy as np
import pystk
import pytest

from src.buttons import DRIFT_STEPS, LONG_DRIFT_STEPS, RESCUE_WAIT, Buttons
from src.items import BoxRows, ItemEvents, NitroTank, rival_ahead
from src.starts import STARTS, choose


def hold(buttons, n, drift=False, turning=True, rescue=False, speed=15.0):
    return [buttons.press(drift, turning, rescue, speed) for _ in range(n)]


def test_a_drift_is_held_long_enough_for_the_boost():
    b = Buttons()
    pressed = hold(b, 1, drift=True) + hold(b, 60)  # chosen once, then no more
    assert sum(d for d, _ in pressed) == DRIFT_STEPS and all(d for d, _ in pressed[:DRIFT_STEPS])
    assert b.drifts == 1


def test_choosing_to_drift_on_holds_it_for_the_second_boost():
    b = Buttons()
    hold(b, DRIFT_STEPS, drift=True)
    assert b.boost == 0
    pressed = hold(b, 1, drift=True) + hold(b, 100)  # one more yes is enough
    assert sum(d for d, _ in pressed) == LONG_DRIFT_STEPS - DRIFT_STEPS
    assert b.drifts == b.long_drifts == 1


def test_a_boost_is_reported_once_when_the_drift_ends():
    for more, boost in ((0, 1), (1, 2)):
        b, seen = Buttons(), []
        for i in range(120):
            hold(b, 1, drift=i < DRIFT_STEPS + more)
            seen.append(b.boost)
        assert [x for x in seen if x] == [boost]
    b = Buttons()
    hold(b, 30, drift=True)
    hold(b, 1, speed=1.0)  # crashed
    assert b.boost == 0 and b.drifts == 0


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
    assert see(0) == set() and see(4) == {"nitro"} and e.cans == {"NITRO_BIG"} and see(5) == set()  # once, not every step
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


def test_nitro_tank_fills_by_can_and_burns_only_while_pressed():
    tank, step = NitroTank(0.045), []
    assert tank.update(set(), True) == (False, True) and tank.update(set(), False) == (False, False)  # (burning, empty)
    tank.update({"NITRO_SMALL"}, False)
    assert [tank.update(set(), True)[0] for _ in range(40)].count(True) == pytest.approx(22, abs=1)  # 1 s
    tank.update({"NITRO_BIG"}, False)
    assert [tank.update(set(), True)[0] for _ in range(90)].count(True) == pytest.approx(66, abs=1)


ROW = [(50.0, (-3.0, 0, 50.0)), (50.5, (0.0, 0, 50.0)), (51.0, (3.0, 0, 50.0))]  # three boxes side by side


def pass_row(x=6.0, holding=False, rival=None, took=False, boxes=ROW, length=500.0, carried=False):
    """Drive past at `x` metres right of the middle; how many rows count as missed."""
    rows, missed = BoxRows(boxes, length), 0
    for z in np.arange(30.0, 80.0, 0.8):
        others = [rival] if rival and 40 < z < 48 else [(0, 0, -50.0)]
        missed += rows.update(z, [(x, 0, z)] + others, 0, holding, took and 49 < z < 50, carried)
    return missed


def test_a_row_of_boxes_is_missed_once_and_only_if_none_was_taken():
    assert pass_row() == 1
    assert pass_row(x=0.0, took=True) == 0  # one of three is enough
    two_rows = ROW + [(65.0, (0.0, 0, 65.0))]
    assert pass_row(boxes=two_rows) == 2


def test_no_miss_when_there_was_nothing_to_take():
    assert pass_row(holding=True) == 0  # already has an item
    assert pass_row(x=60.0) == 0  # out of reach: another branch of the road
    assert pass_row(carried=True) == 0  # the rescue bird took it past
    assert pass_row(boxes=[ROW[1]], rival=(0.0, 0, 50.0)) == 0  # a rival just took the only one
    assert pass_row(rival=(0.0, 0, 50.0)) == 1  # it left two others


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
