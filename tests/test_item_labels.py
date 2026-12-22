"""Labels of items and rivals, taken from the game's instance map."""
import numpy as np
import pytest

from src.items import CELLS, FAR, ITEM_LABELS, item_labels, item_map, nearness

ME, NOSE = np.array([0.0, 0, 0]), np.array([0.0, 0, 1])  # facing +z, so the right is +x


def picture(*ids):
    instance = np.zeros((96, 144), np.uint32)
    for row, i in enumerate(ids):
        instance[row, :5] = i
    return instance


def labels(objects, *visible):
    return dict(zip(ITEM_LABELS, item_labels(objects, picture(*visible), ME, NOSE)))


def test_nearest_visible_object_of_each_kind():
    out = labels([("box", 1, [5, 0, 10]), ("box", 2, [-3, 0, 30]), ("banana", 3, [-2, 0, 20])], 1, 2, 3)
    assert out["box_seen"] == 1 and out["box_side"] == pytest.approx(0.5)  # to the right
    assert out["box_near"] == pytest.approx(1 - np.hypot(5, 10) / 40)
    assert out["banana_seen"] == 1 and out["banana_side"] == pytest.approx(-0.1)
    assert out["nitro_seen"] == out["nitro_side"] == out["nitro_near"] == out["rival_seen"] == 0


def test_only_what_is_in_the_picture_counts():
    hidden_first = labels([("box", 1, [0, 0, 5]), ("box", 2, [3, 0, 30])], 2)
    assert hidden_first["box_side"] == pytest.approx(0.1)  # box 1 is behind a hill
    assert labels([("box", 1, [0, 0, 5])])["box_seen"] == 0
    assert labels([("box", 1, [0, 0, 60])], 1)["box_seen"] == 0  # too far to matter
    one_pixel = picture()
    one_pixel[0, 0] = 1
    assert item_labels([("box", 1, [0, 0, 5])], one_pixel, ME, NOSE).sum() == 0


def test_item_map_marks_the_cell_and_how_near():
    instance = np.zeros((192, 288), np.uint32)
    instance[80:84, 16:20], instance[83, 20] = 1, 2  # both in cell (10, 2)
    instance[0, 280] = 3
    out = item_map([("box", 1, [0, 0, 30]), ("box", 2, [0, 0, 10]), ("rival", 3, [0, 0, 90])], instance, ME)
    assert out.shape == (4, *CELLS) and (out > 0).sum() == 2
    assert nearness(out[0, 10, 2]) == pytest.approx(0.75, abs=0.01)  # the nearer one
    assert out[3, 0, 35] == FAR
