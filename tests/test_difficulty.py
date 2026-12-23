import pytest

from src.starts import DIFFICULTY, difficulty_shares


def test_races_get_harder_as_the_training_goes_on():
    assert difficulty_shares(0) == difficulty_shares(0.249) == (0.25, 0.50, 0.25)
    assert difficulty_shares(0.25) == difficulty_shares(0.499) == (0.0, 0.50, 0.50)
    assert difficulty_shares(0.5) == difficulty_shares(1.0) == difficulty_shares(1.01) == (0.0, 0.20, 0.80)
    assert all(sum(shares) == pytest.approx(1) for _, shares in DIFFICULTY)
