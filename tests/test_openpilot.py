from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason="needs requirements-openpilot.txt")
pytest.importorskip("onnxruntime", reason="needs requirements-openpilot.txt")

from src.openpilot import Openpilot, pack, path_curvature  # noqa: E402

MODEL = Path(__file__).resolve().parents[1] / "models/openpilot.onnx"
KART = np.array([3.3, 0.0, 0.9])


def test_pack_splits_brightness_into_four_planes_and_keeps_colour():
    rgb = np.zeros((256, 512, 3), np.uint8)
    rgb[1::2, 0::2] = 255  # odd rows, even columns: the second plane
    planes = pack(rgb)
    assert planes.shape == (6, 128, 256)
    assert planes[1].min() > 200 and planes[[0, 2, 3]].max() < 20
    assert np.abs(planes[4:].astype(int) - 128).max() <= 1  # grey has no colour


def test_curvature_is_zero_on_a_straight_path_and_positive_to_the_right():
    ahead = np.linspace(0, 40, 33)
    straight = np.column_stack([ahead, np.zeros(33), np.zeros(33)])
    right = np.column_stack([ahead, 0.02 * ahead**2, np.zeros(33)])
    assert path_curvature(straight, KART, 5.0) == 0
    assert path_curvature(right, KART, 5.0) > 0
    assert path_curvature(right * [1, -1, 1], KART, 5.0) < 0


def test_curvature_matches_a_circle_through_the_kart():
    angle = np.linspace(0, 1.2, 33)
    circle = np.column_stack([20 * np.sin(angle), 20 * (1 - np.cos(angle)), np.zeros(33)])
    assert path_curvature(circle, np.zeros(3), 5.0) == pytest.approx(1 / 20, rel=0.01)


def test_wrong_model_file_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        Openpilot(tmp_path / "missing.onnx")
    (tmp_path / "other.onnx").write_bytes(b"version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError):
        Openpilot(tmp_path / "other.onnx")


def road(bend: float, travelled: float) -> np.ndarray:
    """A drawn two-lane road from 1.22 m up, bending right by `bend` (1/m)."""
    u, v = np.meshgrid(np.arange(1280), np.arange(720))
    down = (v - 360) / 600
    ground = down > 0.004
    ahead = np.where(ground, 1.22 / np.maximum(down, 1e-4), 1e4)
    side = (u - 640) / 600 * ahead - bend * ahead**2 / 2
    image = np.full((720, 1280, 3), (135, 175, 225), np.uint8)
    image[ground] = (75, 105, 55)
    image[ground & (abs(side) < 3.7)] = (92, 92, 95)
    image[ground & (abs(abs(side) - 3.5) < 0.08 + 0.0006 * ahead)] = 235
    image[ground & (abs(side) < 0.08 + 0.0006 * ahead) & ((ahead + travelled) % 12 < 4)] = 235
    return image


@pytest.mark.slow
@pytest.mark.skipif(not MODEL.exists(), reason="models/openpilot.onnx is not downloaded")
def test_reads_speed_and_bends_of_a_drawn_road():
    model = Openpilot(MODEL)
    camera = np.array([[600, 0, 640], [0, 600, 360], [0, 0, 1.0]])
    side = {}
    for bend in (-1 / 80, 0.0, 1 / 80):
        model.reset()
        for i in range(50):
            answer = model(road(bend, i * 0.5), camera, np.eye(3))
        side[bend] = np.interp(20, answer["path"][:, 0], answer["path"][:, 1])
        assert 7 < answer["speed"] < 13  # drawn at 10 m/s
    assert side[-1 / 80] < -1 and side[1 / 80] > 1 and abs(side[0.0]) < 0.5
