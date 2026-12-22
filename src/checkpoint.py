"""Load saved encoders and policies, and refuse pairs that do not belong together."""
import hashlib
from pathlib import Path
from typing import Union

import torch

from src.features import ACTION_SPACE, STATE_DIM
from src.model import ActorCritic
from src.road import RoadEncoder
from src.rollout import ObsEncoder

_OLD_NAMES = {"vae_path": "encoder_path", "vae_sha256": "encoder_sha256"}  # as V1.2 and V1.3 saved them


def load_checkpoint(path: Union[str, Path], device: torch.device) -> dict:
    """Load a checkpoint of tensors and plain Python values onto `device`."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if "config" in ckpt:
        ckpt["config"] = {_OLD_NAMES.get(k, k): v for k, v in ckpt["config"].items()}
    return ckpt


def fingerprint(path: Path) -> str:
    """sha256 of an encoder file, stored with every policy trained on it."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_encoder_match(ckpt: dict, encoder_path: Path):
    """Refuse to pair a policy with an encoder other than the one it was trained on."""
    expected = ckpt.get("config", {}).get("encoder_sha256")
    if expected is not None and expected != fingerprint(encoder_path):
        raise ValueError(
            f"{encoder_path} is a different encoder from the one this policy was trained with; "
            "its features would not mean what the policy expects"
        )


def check_layout(ckpt: dict):
    """Refuse checkpoints trained with other inputs or outputs (up to V1.4: 26 state values, 5 heads)."""
    config = ckpt.get("config", {})
    found = (config.get("state_dim"), tuple(config.get("action_space", ())))
    if found != (STATE_DIM, ACTION_SPACE):
        raise ValueError(
            f"this policy was trained with state/action layout {found}, the code uses "
            f"{(STATE_DIM, ACTION_SPACE)}; check out the commit it was trained with (each version is a tag)"
        )


def load_encoder(path: Path, device: torch.device) -> RoadEncoder:
    ckpt = load_checkpoint(path, device)
    if ckpt.get("kind") != "road":
        raise ValueError(f"{path} is not a road encoder; for a VAE check out tag v1.0.0 or v1.1.0")
    # encoders from before depth read grey only, those up to V1.3 only the road
    model = RoadEncoder(ckpt.get("inputs", 1), ckpt.get("items", False))
    model.load_state_dict(ckpt["model"])
    return model


def load_policy(ckpt: dict, zdim: int) -> ActorCritic:
    """Policy from a training checkpoint, on the cpu."""
    model = ActorCritic(ckpt["config"]["num_frames"] * zdim + STATE_DIM)
    model.load_state_dict(ckpt["model"])
    return model


def load_agent(model_path: Path, encoder_path: Path, device: torch.device) -> tuple:
    """(checkpoint, encoder on `device`, policy on the cpu), ready to drive.

    :param encoder_path: None = the encoder the policy was trained with
    """
    ckpt = load_checkpoint(model_path, torch.device("cpu"))
    check_layout(ckpt)
    encoder_path = encoder_path or Path(ckpt["config"]["encoder_path"])
    check_encoder_match(ckpt, encoder_path)
    encoder = ObsEncoder(load_encoder(encoder_path, device), device)
    return ckpt, encoder, load_policy(ckpt, encoder.zdim).eval()
