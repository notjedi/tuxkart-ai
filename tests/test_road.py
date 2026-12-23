"""Road labels, the data-collecting driver and the road encoder."""
import multiprocessing as mp

import numpy as np
import pytest
import torch

from src.items import CELLS, FAR
from src.road import (
    AHEAD,
    GROUPS,
    LABELS,
    NUM_LABELS,
    NUM_ROAD,
    RoadDriver,
    RoadEncoder,
    RoadPath,
    augment,
    calibrate,
    collect_track,
    mirror_labels,
    ItemFinder,
    MixedBatches,
    group_frames,
    item_loss,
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
    label = np.concatenate([loop().labels(np.array([52.0, 0, 3]), np.array([52.5, 0, 4])), np.arange(12, dtype=np.float32) / 12])
    m = mirror_labels(torch.tensor(label[None]))
    assert named(m[0].tolist())["offset"] == pytest.approx(-named(label)["offset"])
    assert named(m[0].tolist())["forward_20"] == pytest.approx(named(label)["forward_20"], abs=1e-6)
    assert named(m[0].tolist())["box_side"] == pytest.approx(-1 / 12) and named(m[0].tolist())["box_near"] > 0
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
    x, _, _ = augment(torch.cat([depth, depth], 1), torch.zeros(64, NUM_LABELS), torch.zeros(64, 4, *CELLS))
    error = torch.minimum((x[:, 1:] - depth).abs(), (x[:, 1:] - depth.flip(-1)).abs())
    assert x.shape == (64, 2, 96, 144)
    assert error.flatten(1).median(1).values.max() < 0.03  # apart from the covered patches
    grey = torch.minimum((x[:, :1] - depth).abs(), (x[:, :1] - depth.flip(-1)).abs())
    assert grey.mean() > 0.08


def test_item_loss_wants_the_right_cell_and_ignores_far_ones():
    maps = torch.zeros(1, 4, *CELLS, dtype=torch.uint8)
    maps[0, 2, 10, 5], maps[0, 0, 3, 3] = 255, FAR
    logits, near = torch.full((1, 4, *CELLS), -6.0), torch.ones(1, 4, *CELLS)
    missed = item_loss((logits, near), maps)
    logits[0, 2, 10, 5] = 6.0
    right = item_loss((logits, near), maps)
    logits[0, 0, 3, 3] = 6.0  # a box too far away: neither right nor wrong
    assert right < 0.01 < missed and item_loss((logits, near), maps) == pytest.approx(right.item())
    logits[0, 1, 3, 3] = 6.0  # nitro that is not there
    assert item_loss((logits, near), maps) > right + 0.1


def test_summary_reports_the_nearest_of_each_kind():
    finder = ItemFinder(4)
    logits, near = torch.full((1, 4, *CELLS), -9.0), torch.zeros(1, 4, *CELLS)
    logits[0, 0, 5, 0], near[0, 0, 5, 0] = 4.0, 0.2  # far box at the left edge
    logits[0, 0, 9, 35], near[0, 0, 9, 35] = 4.0, 0.8  # near box at the right edge
    finder.forward = lambda x: (logits, near)
    box, nitro = finder.summary(None)[0].view(4, 3)[:2]
    seen = torch.sigmoid(torch.tensor(4.0)).item()
    assert box.tolist() == pytest.approx([seen, seen * 35 / 36, seen * 0.8])
    assert nitro.abs().max() < 0.01


def test_calibration_turns_raw_confidence_into_real_odds():
    rng = np.random.default_rng(0)
    there = rng.random(40000) < 0.2  # rare, which must not matter
    logit = rng.normal(np.where(there, 2.0, 0.0), 1.0)  # the fair guess is sigmoid(2 * logit - 2), so 12% at 0
    a, b = calibrate(1 / (1 + np.exp(-logit)), there)
    assert a == pytest.approx(2, abs=0.1) and b == pytest.approx(-2, abs=0.1)
    finder = ItemFinder(4)
    finder.forward = lambda x: (torch.zeros(1, 4, *CELLS), torch.ones(1, 4, *CELLS))
    finder.calibration[2] = torch.tensor([a, b])
    seen = finder.summary(None)[0].view(4, 3)[:, 0]
    assert seen[0] == pytest.approx(0.5) and seen[2] == pytest.approx(0.12, abs=0.01)


def frames_of_every_group(n=100):
    y = np.zeros((n, NUM_LABELS), np.float32)
    y[:, LABELS.index("on_track")] = y[:, LABELS.index("heading_cos")] = 1
    y[10:14, LABELS.index("banana_seen")] = 1
    y[12:40, LABELS.index("right_20")] = 0.5
    y[40:50, LABELS.index("nitro_seen")] = 1
    y[50:60, LABELS.index("rival_seen")], y[50:55, LABELS.index("rival_near")] = 1, 0.8
    y[60:62, LABELS.index("heading_cos")] = -1
    return y


def test_a_frame_belongs_to_its_rarest_group():
    names = np.array(list(GROUPS))[group_frames(frames_of_every_group())]
    assert (names[10:14] == "banana").all() and (names[14:40] == "sharp turn").all()  # 12 and 13 fit both
    assert (names[40:50] == "box or nitro").all() and (names[60:62] == "lost").all()
    assert (names[50:55] == "rival").all() and (names[55:60] == "normal").all()  # a far rival is nothing special


def test_pictures_from_trouble_spots_count_as_sharp_turns():
    trouble = np.zeros(100, bool)
    trouble[[40, 90]] = True
    names = np.array(list(GROUPS))[group_frames(frames_of_every_group(), trouble)]
    assert names[90] == "sharp turn" and names[40] == "box or nitro" and names[91] == "normal"


def test_batches_have_the_locked_mix():
    y = frames_of_every_group()
    batches = MixedBatches(y, np.array(["a"] * 13 + ["b"] * 87), 200, np.random.default_rng(0))
    groups = group_frames(y)
    for _ in range(5):
        idx = batches.draw()
        assert np.bincount(groups[idx]).tolist() == [50, 40, 40, 30, 20, 20]
    seen = np.concatenate([batches.draw() for _ in range(50)])
    assert 0.55 < np.isin(seen, [10, 11, 12]).sum() / np.isin(seen, [10, 11, 12, 13]).sum() < 0.72  # sqrt(3) to 1


@pytest.mark.parametrize("inputs", [1, 2, 4])
def test_encoder_plugs_into_the_policy_and_learns(inputs, device):
    torch.manual_seed(0)
    model = RoadEncoder(inputs).to(device)
    x, y = torch.rand(8, inputs, 96, 144, device=device), torch.randn(8, NUM_LABELS, device=device)
    maps = torch.zeros(8, 4, *CELLS, dtype=torch.uint8, device=device)
    maps[torch.arange(8), torch.arange(8) % 4, torch.arange(8), torch.arange(8) + 9] = 200
    assert model.encode(x).shape == (8, model.zdim)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    road, items = [], []
    for _ in range(40):
        a, b = road_loss(model(x), y[:, :NUM_ROAD]), item_loss(model.items(x), maps)
        opt.zero_grad(), (a + b).backward(), opt.step()
        road.append(a.item()), items.append(b.item())
    assert road[-1] < 0.6 * road[0] and items[-1] < 0.8 * items[0]


def test_collector_refuses_held_out_tracks():
    for track in STK.HELD_OUT:
        with pytest.raises(ValueError, match="held-out"):
            collect_track(track, False, 10, 0)


@pytest.mark.slow
@pytest.mark.parametrize("reverse", [False, True])
def test_collected_labels_match_the_real_race(reverse):
    with mp.get_context("spawn").Pool(1) as pool:  # only the first game of a process has an instance map
        data = pool.apply(collect_track, ("lighthouse", reverse, 300, 0))
    assert data["frames"].shape == (300, 4, 96, 144) and data["labels"].shape == (300, NUM_LABELS)
    label = dict(zip(LABELS, data["labels"].T))
    assert np.isfinite(data["labels"]).all() and data["frames"].std() > 0
    assert label["heading_cos"].mean() > 0.4 and label["forward_10"].mean() > 0.3
    assert (label["heading_cos"] < 0).any()  # some drives start turned away
    assert data["maps"].shape == (300, 4, *CELLS)
    assert ((data["maps"][:, 0] > FAR).any((1, 2)) >= (label["box_seen"] > 0)).all()
    assert min(label["box_seen"].mean(), label["rival_seen"].mean()) > 0.1
    assert data["frames"][:, 1].std() > 0  # depth
    assert (data["driver"] == "game").sum() == 150 and (data["driver"] == "script").sum() == 150
    assert np.ptp(data["along"]) > 0.7  # drives start all over the lap
    assert label["on_track"].mean() > 0.5 and label["offset"].std() > 0.1  # drives, but wanders
