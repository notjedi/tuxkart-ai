"""Options of play.py."""
import play
from src.utils import STK


def test_random_picks_any_track_in_both_directions():
    picks = [play.parse_args(["--random", "--difficulty", "2"]) for _ in range(600)]
    assert {p.track for p in picks} == set(STK.TRACKS) and {p.reverse for p in picks} == {True, False}
    assert all(p.difficulty == 2 for p in picks)


def test_without_random_the_track_stays_as_asked():
    args = play.parse_args(["--track", "hacienda", "--reverse"])
    assert (args.track, args.reverse) == ("hacienda", True)
    assert (play.parse_args([]).track, play.parse_args([]).reverse) == ("lighthouse", False)
