"""Road labels, the data-collecting driver and the road encoder."""
import numpy as np
import pytest
import torch

from src.road import (
    AHEAD,
    LABELS,
    NUM_LABELS,
    RoadDriver,
    RoadEncoder,
    RoadPath,
    augment,
    collect_track,
    mirror_labels,
    road_loss,
)
from src.utils import STK


def loop(n=100, radius=50.0, clockwise=False):
    """Circular track, 10 m wide, driven counter-clockwise seen with x right and z up."""
    a = np.linspace(0, 2 * np.pi, n + 1) * (-1 if clockwise else 1)
    p = np.stack([radius * np.cos(a), np.zeros(n + 1), radius * np.sin(a)], axis=1)
    return RoadPath(np.stack([p[:-1], p[1:]], axis=1), np.full(n, 10.0))


def named(labels):
    return dict(zip(LABELS, labels))


def straight(reverse=False):
    z = np.arange(0, 210, 10.0)
    p = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    nodes = np.stack([p[:-1], p[1:]], axis=1)
    return RoadPath(nodes[:, ::-1] if reverse else nodes, np.full(len(nodes), 10.0), reverse)


def test_straight_road_ahead():
    label = named(straight().labels(np.array([0, 0, 50.0]), np.array([0, 0, 51.0])))
    for d in AHEAD:
        assert label[f"right_{d}"] == pytest.approx(0, abs=1e-6) and label[f"forward_{d}"] == pytest.approx(1.0)
    assert label["offset"] == 0 and label["heading_cos"] == pytest.approx(1) and label["on_track"] == 1


def test_signs_are_positive_to_the_right():
    # facing +z with y up, the driver's right is +x
    right_of_line = named(straight().labels(np.array([2.5, 0, 50.0]), np.array([2.5, 0, 51.0])))
    assert right_of_line["offset"] == pytest.approx(0.5) and right_of_line["right_10"] < 0
    pointing_right = named(straight().labels(np.array([0, 0, 50.0]), np.array([1.0, 0, 51.0])))
    assert pointing_right["heading_sin"] > 0 and pointing_right["right_20"] < 0


def test_reversed_track_looks_the_other_way():
    label = named(straight(reverse=True).labels(np.array([0, 0, 150.0]), np.array([0, 0, 149.0])))
    assert label["forward_40"] == pytest.approx(1.0) and label["heading_cos"] == pytest.approx(1)


def test_bends_show_which_way_they_go():
    left, right = loop(), loop(clockwise=True)
    # counter-clockwise from (50, 0): driving +z, the road bends to -x, which is the left
    assert named(left.labels(np.array([50.0, 0, 0]), np.array([50.0, 0, 1])))["right_40"] < -0.2
    assert named(right.labels(np.array([50.0, 0, 0]), np.array([50.0, 0, -1])))["right_40"] > 0.2


def test_path_continues_over_gaps_and_the_finish_line():
    z = np.array([0, 10, 20, 30.0])
    a = np.stack([np.zeros(4), np.zeros(4), z], 1)
    b = a + [0, 0, 35.0]  # a 5 m gap, like a jump
    road = RoadPath(np.concatenate([np.stack([a[:-1], a[1:]], 1), np.stack([b[:-1], b[1:]], 1)]), np.full(6, 10.0))
    assert road.next[2] == 3
    assert named(road.labels(np.array([0, 0, 25.0]), np.array([0, 0, 26.0])))["forward_30"] > 0.9
    assert loop().next[99] == 0


def test_mirroring_twice_is_identity_and_flips_sides():
    label = loop().labels(np.array([52.0, 0, 3]), np.array([52.5, 0, 4]))
    m = mirror_labels(torch.tensor(label[None]))
    assert named(m[0].tolist())["offset"] == pytest.approx(-named(label)["offset"])
    assert named(m[0].tolist())["forward_20"] == pytest.approx(named(label)["forward_20"], abs=1e-6)
    torch.testing.assert_close(mirror_labels(m), torch.tensor(label[None]))


def test_driver_steers_back_to_its_line():
    driver = RoadDriver(np.random.default_rng(0), burst_prob=0.0)
    driver.target_offset, driver.hold = 0.0, 1000
    road = straight()
    left_of_line = driver.act(road, np.array([-4.0, 0, 50.0]), np.array([-4.0, 0, 51.0]), 10.0)
    right_of_line = driver.act(road, np.array([4.0, 0, 50.0]), np.array([4.0, 0, 51.0]), 10.0)
    assert left_of_line[1] == 2 and right_of_line[1] == 0


def test_augment_mirrors_depth_but_keeps_its_distances():
    """Brightness is the look of a track; depth is how far things are, so it must not be changed."""
    torch.manual_seed(0)
    depth = torch.linspace(0, 1, 144).expand(64, 1, 96, 144)
    x, _ = augment(torch.cat([depth, depth], 1), torch.zeros(64, NUM_LABELS))
    error = torch.minimum((x[:, 1:] - depth).abs(), (x[:, 1:] - depth.flip(-1)).abs())
    assert x.shape == (64, 2, 96, 144)
    assert error.flatten(1).median(1).values.max() < 0.03  # apart from the covered patches
    grey = torch.minimum((x[:, :1] - depth).abs(), (x[:, :1] - depth.flip(-1)).abs())
    assert grey.mean() > 0.08


def test_mistakes_on_sharp_turns_cost_more():
    straight_road, sharp = torch.zeros(1, NUM_LABELS), torch.zeros(1, NUM_LABELS)
    sharp[0, LABELS.index("right_20")] = 0.6
    batch = torch.cat([straight_road, sharp])
    wrong_on_straight, wrong_on_turn = batch.clone(), batch.clone()
    wrong_on_straight[0] += 0.5
    wrong_on_turn[1] += 0.5
    assert road_loss(wrong_on_turn, batch) == pytest.approx(3 * road_loss(wrong_on_straight, batch).item())


@pytest.mark.parametrize("inputs", [1, 2])
def test_encoder_plugs_into_the_policy_and_learns(inputs):
    torch.manual_seed(0)
    model = RoadEncoder(inputs)
    x, y = torch.rand(16, inputs, 96, 144), torch.randn(16, NUM_LABELS)
    z = model.encode(x)
    assert z.shape == (16, model.zdim)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    losses = []
    for _ in range(40):
        loss = road_loss(model(x), y)
        opt.zero_grad(), loss.backward(), opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_collector_refuses_held_out_tracks():
    for track in STK.HELD_OUT:
        with pytest.raises(ValueError, match="held-out"):
            collect_track(track, False, 10, 0)


@pytest.mark.slow
@pytest.mark.parametrize("reverse", [False, True])
def test_collected_labels_match_the_real_race(reverse):
    data = collect_track("lighthouse", reverse, 300, 0)
    assert data["frames"].shape == (300, 2, 96, 144) and data["labels"].shape == (300, NUM_LABELS)
    label = dict(zip(LABELS, data["labels"].T))
    assert np.isfinite(data["labels"]).all() and data["frames"].std() > 0
    assert label["heading_cos"].mean() > 0.7 and label["forward_10"].mean() > 0.6
    assert data["frames"][:, 1].std() > 0  # depth
    assert (data["driver"] == "game").sum() == 150 and (data["driver"] == "script").sum() == 150
    assert np.ptp(data["along"]) > 0.7  # drives start all over the lap
    assert label["on_track"].mean() > 0.5 and label["offset"].std() > 0.1  # drives, but wanders
