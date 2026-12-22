"""Device selection."""
import torch

_EXPLICIT = ("cpu", "cuda", "mps")


def resolve_device(name: str = "auto") -> torch.device:
    """Return the torch device for `name`; "auto" picks cuda, then mps, then cpu."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name not in _EXPLICIT:
        raise ValueError(f"unknown device {name!r}; use one of auto, {', '.join(_EXPLICIT)}")
    return torch.device(name)
