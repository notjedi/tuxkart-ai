import pytest
import torch

from src.device import load_checkpoint, resolve_device


def test_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"


def test_auto_uses_mps_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto").type == "mps"


def test_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"


def test_explicit_name_passes_through():
    assert resolve_device("cpu") == torch.device("cpu")


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_load_checkpoint_maps_to_device(tmp_path):
    torch.save({"w": torch.ones(2), "step": 3}, tmp_path / "c.pth")
    ckpt = load_checkpoint(tmp_path / "c.pth", torch.device("cpu"))
    assert ckpt["w"].device.type == "cpu" and ckpt["step"] == 3
