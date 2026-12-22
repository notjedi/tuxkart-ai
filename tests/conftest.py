import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def save_encoder(path, inputs=4):
    """A road encoder file with random weights, as train_road.py writes it."""
    from src.road import RoadEncoder

    model = RoadEncoder(inputs)
    torch.save({"kind": "road", "inputs": inputs, "items": True, "model": model.state_dict()}, path)
    return model


@pytest.fixture(params=DEVICES)
def device(request):
    return torch.device(request.param)
