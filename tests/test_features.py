import numpy as np
import pytest

from src.features import (
    ACTION_SPACE,
    ATTACHMENT_VALUES,
    STATE_DIM,
    PathDistance,
    action_to_controls,
    depth_to_byte,
    encode_state,
    lap_progress,
    local_velocity,
    progress_term,
    to_gray,
    picture,
)
from src.geometry import TrackGeometry

BASE = dict(position=1, powerup=0, attachment=9, forward_speed=15.0, side_speed=0.0,
            powerup_count=0, attachment_time=0.0, shield_time=0.0, jumping=False, drift_time=0.0, rescuing=False,
            rival_near=0.0, rival_side=0.0)
COAST = np.array([1, 1, 0, 0, 0, 0])


def test_shape_dtype():
    s = encode_state(BASE, COAST, 5)
    assert s.shape == (STATE_DIM,) == (35,) and s.dtype == np.float32


def test_state_uses_only_what_a_player_knows():  # no track geometry, lap progress or pickup radar
    s = encode_state(BASE, COAST, 5)  # BASE has none of those keys, so using one would raise
    hidden = dict(offset=9.0, half_width=1.0, on_track=False, heading_sin=1.0, heading_cos=0.0,
                  progress=0.9, nitro=True)
    np.testing.assert_array_equal(encode_state({**BASE, **hidden}, COAST, 5), s)


def test_position_scaling():
    assert encode_state({**BASE, "position": 1}, COAST, 5)[0] == 0.0
    assert encode_state({**BASE, "position": 5}, COAST, 5)[0] == 1.0


def test_one_hots():
    s = encode_state({**BASE, "powerup": 7, "attachment": 6}, COAST, 5)
    assert s[1 + 7] == 1 and s[1:12].sum() == 1
    assert s[12 + ATTACHMENT_VALUES.index(6)] == 1 and s[12:18].sum() == 1


def test_unknown_attachment_is_all_zero():
    assert encode_state({**BASE, "attachment": 42}, COAST, 5)[12:18].sum() == 0


def test_speeds_are_signed_and_scaled():
    s = encode_state({**BASE, "forward_speed": -6.0, "side_speed": 3.0}, COAST, 5, prev_forward_speed=-4.0)
    np.testing.assert_allclose(s[18:21], [-0.2, 0.1, -0.4])


def test_speed_change_is_zero_without_a_previous_step_and_clipped():
    assert encode_state(BASE, COAST, 5)[20] == 0.0
    assert encode_state(BASE, COAST, 5, prev_forward_speed=-15.0)[20] == 2.0


def test_previous_action_is_centred():
    np.testing.assert_allclose(encode_state(BASE, np.array([2, 0, 1, 0, 1, 1]), 5)[21:27], [1, -1, 1, 0, 1, 1])
    np.testing.assert_allclose(encode_state(BASE, COAST, 5)[21:27], 0)


def test_local_velocity_splits_forward_and_right():
    # driving along +x while facing +x; the kart's right is then -z (y is up)
    fwd, side = local_velocity(np.array([10.0, 5.0, -2.0]), np.array([0, 0, 0.0]), np.array([1.0, 0, 0]))
    assert fwd == pytest.approx(10.0) and side == pytest.approx(2.0)
    assert local_velocity(np.array([-3.0, 0, 0]), np.zeros(3), np.array([1.0, 0, 0]))[0] == pytest.approx(-3.0)


def test_drive_head_never_brakes_and_accelerates_together():
    assert ACTION_SPACE == (3, 3, 2, 2, 2, 2)
    brake, coast, go = (action_to_controls([d, 1, 0, 0, 0, 0]) for d in range(3))
    assert (brake["acceleration"], brake["brake"]) == (0.0, True)
    assert (coast["acceleration"], coast["brake"]) == (0.0, False)
    assert (go["acceleration"], go["brake"]) == (1.0, False)
    c = action_to_controls([2, 0, 1, 0, 1, 0])
    assert (c["steer"], c["fire"], c["drift"], c["nitro"]) == (-1.0, True, False, True)


def test_to_gray():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[0, 0] = [255, 255, 255]
    rgb[1, 1] = [255, 0, 0]
    g = to_gray(rgb)
    assert g.dtype == np.uint8 and g[0, 0] == 255 and g[1, 1] == 76 and g[0, 1] == 0


def test_picture_layers_and_averaging():
    rgb = np.zeros((192, 288, 3), np.uint8)
    rgb[:2, 0], rgb[:2, 1] = (255, 0, 0), (255, 255, 255)  # half red, half white in the first small pixel
    depth = np.ones((192, 288), np.float32)
    big, small = picture(rgb, depth, 1), picture(rgb, depth, 2)
    assert big.shape == (4, 192, 288) and small.shape == (4, 96, 144)
    assert np.array_equal(big[0], to_gray(rgb)) and np.array_equal(big[1], depth_to_byte(depth))
    assert big[2, 0, 0] > 200 and big[3, 0, 0] < 100 and (big[2:, 0, 1] == 128).all()  # white has no colour
    assert abs(int(small[0, 0, 0]) - big[0, 0, :2].mean()) <= 1 and abs(int(small[2, 0, 0]) - big[2, 0, :2].mean()) <= 1
    assert (small[2:, 5:] == 128).all()


def test_depth_to_byte_is_bright_when_near_and_black_in_the_sky():
    d = depth_to_byte(np.array([[1.0, 0.9, 0.55, 0.1]], np.float32))
    assert d.dtype == np.uint8 and d[0].tolist() == [0, 120, 255, 255]


def test_progress_term_linear_and_capped():
    assert progress_term(1.5, 880.0) == 1.5
    assert progress_term(6.0, 880.0) == 5.0  # no jump at 5
    assert progress_term(-2.0, 880.0) == 0.0


def test_progress_term_ignores_wrap_and_reset_spike():  # Review Focus 1
    assert progress_term(879.0, 880.0) == 0.0
    assert progress_term(-870.0, 880.0) == 0.0


def test_lap_progress_is_one_at_finish_and_zero_before_start():  # final review Important 1
    assert lap_progress(-879.9, 0.0, 1, 880.0) == 0.0  # behind the start line
    assert lap_progress(440.0, 0.0, 1, 880.0) == 0.5
    assert lap_progress(880.0, 53.4, 1, 880.0) == 1.0  # crossed the line: distance_down_track wraps to ~0
    assert lap_progress(660.0, 0.0, 3, 880.0) == 0.25  # multi-lap races


def ring(length=880.0, pieces=88):
    """A straight 880 m "lap" along +z whose end joins its start (only distances matter here)."""
    z = np.linspace(0, length, pieces + 1)
    nodes = np.zeros((pieces, 2, 3))
    nodes[:, 0, 2], nodes[:, 1, 2] = z[:-1], z[1:]
    return TrackGeometry(nodes, np.full((pieces, 1), 10.0)), np.stack([z[:-1], z[1:]], axis=1)


def tracker(length=880.0, **kw):
    geometry, ends = ring(length)
    return PathDistance(geometry, ends, length, **kw)


def at(*zs, length=880.0):
    return np.array([[0.0, 0.0, z % length] for z in zs])


def test_karts_on_the_grid_are_behind_the_line():
    d = tracker()
    np.testing.assert_allclose(d.update(at(-12.0, -4.0)), [-12.0, -4.0])
    np.testing.assert_allclose(d.update(at(-10.0, -1.0)), [-10.0, -1.0])
    np.testing.assert_allclose(d.update(at(-8.0, 2.0)), [-8.0, 2.0])


def test_reversing_over_the_start_line_is_not_a_lap():  # it used to give 99% progress and 1st place
    d = tracker()
    d.update(at(1.0, 4.0))
    np.testing.assert_allclose(d.update(at(-1.0, 5.0)), [-1.0, 5.0])


def test_distance_keeps_counting_over_later_laps():
    d = tracker(100.0)
    for z in range(1, 250, 2):
        out = d.update(at(z, length=100.0))
    assert out[0] == pytest.approx(249.0)


def test_a_wrong_reading_cannot_push_the_distance_far_ahead():
    """Where two pieces of track are close, the nearest piece can be the wrong one for a moment.
    One such reading used to set a "furthest point" the kart then needed ages to pass: "Stuck"."""
    d = tracker()
    for z in range(0, 101):
        d.update(at(float(z)))
    assert d.update(at(300.0))[0] <= 100 + PathDistance.MAX_STEP
    assert d.update(at(102.0))[0] == pytest.approx(102.0)


def test_a_real_shortcut_is_caught_up_with():
    d = tracker()
    d.update(at(100.0))
    for _ in range(40):
        out = d.update(at(180.0))
    assert out[0] == pytest.approx(180.0)


def test_karts_moved_to_the_middle_are_counted_from_there():
    d = tracker(me=1)
    np.testing.assert_allclose(d.update(at(870.0, 860.0, 5.0)), [870.0, 860.0, 885.0])


def test_what_the_screen_shows_is_encoded():
    info = {**BASE, "powerup_count": 3, "attachment_time": 25.0, "shield_time": 5.0, "jumping": True, "drift_time": 1.5,
            "rescuing": True, "rival_near": 0.8, "rival_side": -0.3}
    np.testing.assert_allclose(encode_state(info, COAST, 5)[27:], [1, 2.5, 0.5, 1, 0.5, 1, 0.8, -0.3], rtol=1e-6)


def test_a_carried_kart_stands_still_until_it_lands():
    nodes = np.array([[[0, 0, 100.0 * i], [0, 0, 100.0 * (i + 1)]] for i in range(4)])
    ends = np.array([[100.0 * i, 100.0 * (i + 1)] for i in range(4)])
    d = PathDistance(TrackGeometry(nodes, np.full((4, 1), 10.0)), ends, 400.0, me=0)
    at = lambda z: [np.array([0.0, 0, z])]
    d.update(at(150.0))
    assert d.update(at(50.0), held=0)[0] == pytest.approx(150)
    assert d.update(at(50.0), landed=0)[0] == pytest.approx(50)
    assert d.update(at(250.0), landed=0)[0] <= 50 + PathDistance.MAX_STEP  # no ground won by a rescue
