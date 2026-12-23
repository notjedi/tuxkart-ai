"""Score road encoders on the same recorded tracks, which none of them was trained on.

Usage: PYTHONPATH=. python tools/compare_encoders.py models/road-items-val.pth models/road-v17-val.pth --data_dir data/road-v17
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.checkpoint import load_encoder
from src.device import resolve_device
from src.road import LABELS
from train_road import load, predict, scores


def road_scores(pred, target) -> dict:
    """Errors in metres of the road points, and turns read the right way."""
    r, f = LABELS.index("right_20"), LABELS.index("forward_20")
    error = 20 * np.hypot(pred[:, r] - target[:, r], pred[:, f] - target[:, f])
    turn = np.abs(target[:, r]) > 0.4
    way = np.sign(pred[:, r]) == np.sign(target[:, r])
    return {"error_20m": error.mean(), "error_20m_turns": error[turn].mean(), "turns_right_way": way[turn].mean(), "turns": int(turn.sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--data_dir", type=Path, nargs="+", required=True)
    p.add_argument("--tracks", nargs="+", default=None, help="default: the val_tracks of the first model")
    args = p.parse_args()
    device = resolve_device("auto")
    tracks = args.tracks or torch.load(args.models[0], "cpu", weights_only=False)["val_tracks"]
    frames, labels, maps, _, trouble = load(args.data_dir, tracks)
    print(tracks, len(labels), "frames,", int(trouble.sum()), "from trouble spots")
    for path in args.models:
        trained = set(torch.load(path, "cpu", weights_only=False)["train_tracks"])
        if trained & set(tracks):
            print(f"{path} was trained on {sorted(trained & set(tracks))}: not a fair test")
        pred = predict(load_encoder(path, device).to(device), frames, device)
        print(path)
        for name, rows in (("all", np.ones(len(labels), bool)), ("trouble spots", trouble)):
            if rows.any():
                print("  ", name, {k: round(float(v), 3) for k, v in road_scores(pred[rows], labels[rows]).items()})
        print("  ", scores(pred, labels, maps))


if __name__ == "__main__":
    main()
