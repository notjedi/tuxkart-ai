import numpy as np

from src.features import ATTACHMENT_VALUES, STATE_DIM, encode_state, progress_term, to_gray

BASE = dict(
    nitro=False, position=1, powerup=0, attachment=9, speed=15.0, heading_sin=0.0,
    heading_cos=1.0, offset=2.0, half_width=4.0, on_track=True, progress=0.25,
)


def test_shape_dtype():
    s = encode_state(BASE, np.zeros(6), 5)
    assert s.shape == (STATE_DIM,) and s.dtype == np.float32


def test_position_scaling():
    assert encode_state({**BASE, "position": 1}, np.zeros(6), 5)[1] == 0.0
    assert encode_state({**BASE, "position": 5}, np.zeros(6), 5)[1] == 1.0


def test_one_hots():
    s = encode_state({**BASE, "powerup": 7, "attachment": 6}, np.zeros(6), 5)
    assert s[2 + 7] == 1 and s[2:13].sum() == 1
    assert s[13 + ATTACHMENT_VALUES.index(6)] == 1 and s[13:19].sum() == 1


def test_unknown_attachment_is_all_zero():
    assert encode_state({**BASE, "attachment": 42}, np.zeros(6), 5)[13:19].sum() == 0


def test_offset_clip_and_prev_action_scale():
    s = encode_state({**BASE, "offset": 40.0}, np.array([1, 0, 2, 0, 1, 0]), 5)
    assert s[22] == 2.0
    np.testing.assert_allclose(s[25:31], [1, 0, 1, 0, 1, 0])


def test_to_gray():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[0, 0] = [255, 255, 255]
    rgb[1, 1] = [255, 0, 0]
    g = to_gray(rgb)
    assert g.dtype == np.uint8 and g[0, 0] == 255 and g[1, 1] == 76 and g[0, 1] == 0


def test_progress_term_linear_and_capped():
    assert progress_term(1.5, 880.0) == 1.5
    assert progress_term(6.0, 880.0) == 5.0  # no jump at 5
    assert progress_term(-2.0, 880.0) == 0.0


def test_progress_term_ignores_wrap_and_reset_spike():  # Review Focus 1
    assert progress_term(879.0, 880.0) == 0.0
    assert progress_term(-870.0, 880.0) == 0.0
