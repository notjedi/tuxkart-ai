import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.vae.data import FrameDataset, collect_worker, evaluate, train_epoch
from src.vae.model import SmallVAE


def _box_frames(n: int) -> np.ndarray:
    frames = np.zeros((n, 96, 144), np.uint8)  # learnable structure: one white box per frame
    for i in range(n):
        r, c = (7 * i) % 72, (11 * i) % 100
        frames[i, r : r + 24, c : c + 40] = 255
    return frames


def test_dataset_returns_uint8_frames(tmp_path):
    np.save(tmp_path / "frames.npy", _box_frames(10))
    ds = FrameDataset(tmp_path / "frames.npy", np.array([3, 7]))
    assert len(ds) == 2
    item = ds[1]
    assert item.dtype == torch.uint8 and item.shape == (96, 144)
    assert torch.equal(item, torch.from_numpy(_box_frames(10)[7]))


def test_train_epoch_reduces_loss(tmp_path):
    torch.manual_seed(0)
    np.save(tmp_path / "frames.npy", _box_frames(64))
    ds = FrameDataset(tmp_path / "frames.npy", np.arange(64))
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    model = SmallVAE(16)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    losses = [train_epoch(model, loader, opt, 1.0, torch.device("cpu")) for _ in range(5)]
    assert losses[-1] < 0.8 * losses[0]
    stats = {}
    val = evaluate(model, loader, 1.0, torch.device("cpu"), stats=stats)
    assert val > 0 and stats["recon"] > 0 and stats["kl"] >= 0


@pytest.mark.slow
def test_collect_worker_writes_uint8_frames(tmp_path):
    collect_worker(0, 12, "ld", 0.5, 0.5, 0, tmp_path / "w0.npy")
    arr = np.load(tmp_path / "w0.npy")
    assert arr.shape == (12, 96, 144) and arr.dtype == np.uint8 and arr.std() > 0
