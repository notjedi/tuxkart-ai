"""Loading recorded pictures and scoring the encoder."""
import numpy as np

from src.road import LABELS, NUM_LABELS
from train_road import Frames, scores


def test_frames_are_read_across_files(tmp_path):
    rng = np.random.default_rng(0)
    a, b = (rng.integers(0, 256, (n, 4, 96, 144), dtype=np.uint8) for n in (3, 4))
    np.save(tmp_path / "a.npy", a), np.save(tmp_path / "b.npy", b)
    frames = Frames([tmp_path / "a.npy", tmp_path / "b.npy"])
    assert frames.shape == (7, 4, 96, 144)
    np.testing.assert_array_equal(frames[[1, 2, 3, 3, 6]], np.stack([a[1], a[2], b[0], b[0], b[3]]))


def test_scores_tell_a_good_reader_from_a_blind_one():
    rng = np.random.default_rng(0)
    y = np.zeros((400, NUM_LABELS), np.float32)
    y[:, LABELS.index("right_30")] = y[:, LABELS.index("right_20")] = rng.choice([-0.5, 0.5], 400)
    for kind in ("box", "nitro", "banana", "rival"):
        there = rng.random(400) < 0.3
        y[there, LABELS.index(f"{kind}_seen")] = 1
        y[there, LABELS.index(f"{kind}_side")] = rng.choice([-0.5, 0.5], there.sum())
        y[there, LABELS.index(f"{kind}_near")] = 0.8
    good = y.copy()
    good[:, [LABELS.index(f"{k}_seen") for k in ("box", "nitro", "banana", "rival")]] *= 0.9
    maps = np.zeros((400, 4, 24, 36), np.uint8)
    maps[:, :, 0, 0] = 200 * y[:, [LABELS.index(f"{k}_seen") for k in ("box", "nitro", "banana", "rival")]]
    far = np.flatnonzero(maps[:, 2, 0, 0] == 0)[:20]
    maps[far, 2, 5, 5] = 1  # bananas too far away to be labelled: seeing them is no false alarm
    good[far, LABELS.index("banana_seen")] = 0.9
    s = scores(good, y, maps)
    assert s["sharp"] == s["bends"] == 1 and s["banana"]["auc"] == s["banana"]["found"] == s["banana"]["side"] == 1
    assert s["banana"]["false_alarms"] == 0
    blind = scores(rng.normal(size=y.shape), y, maps)
    assert abs(blind["banana"]["auc"] - 0.5) < 0.1 and abs(blind["sharp"] - 0.5) < 0.1
