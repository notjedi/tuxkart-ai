"""Write data/trouble.json: where a trained driver leaves the road or calls the bird, per track and direction.

`train_road.py --collect` records extra pictures on the way to these places (missed turns, jumps, forks).
Usage: PYTHONPATH=. python tools/find_trouble.py models/driving-v1.5.pth [--laps 4]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.checkpoint import load_agent
from src.device import resolve_device
from src.evaluate import evaluate, make_eval_venv
from src.utils import STK

OFF = 8  # decisions (~0.7 s) off the road in a row before it counts


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model_path", type=Path)
    p.add_argument("--laps", type=int, default=4)
    p.add_argument("--envs", type=int, default=18)
    p.add_argument("--out", type=Path, default=Path("data/trouble.json"))
    args = p.parse_args()
    ckpt, encoder, model = load_agent(args.model_path, None, resolve_device("auto"))
    found = {}
    for reverse in (False, True):
        for difficulty in (1, 2):
            for start in range(0, len(STK.TRAIN_TRACKS), args.envs):
                tracks = STK.TRAIN_TRACKS[start : start + args.envs]
                venv = make_eval_venv(tracks, {"kart": "tux", "reverse": reverse, "num_karts": 5, "difficulty": difficulty},
                                      "ld", 4000, encoder.detail)
                last, off, rescues = np.zeros(len(tracks)), np.zeros(len(tracks), int), np.zeros(len(tracks), int)

                def watch(infos):
                    for i, info in enumerate(infos):
                        spots = found.setdefault(f"{tracks[i]}_{'rev' if reverse else 'fwd'}", [])
                        off[i] = 0 if info["on_track"] or info["rescuing"] else off[i] + 1
                        if off[i] == OFF or info["rescues"] > rescues[i] and off[i] < OFF:
                            spots.append(round(float(last[i] % info["track_length"]), 1))
                        rescues[i] = info["rescues"]
                        if info["on_track"] and not info["rescuing"]:
                            last[i] = info["overall_distance"]

                evaluate(venv, encoder, model, ckpt["config"]["num_frames"], torch.device("cpu"), args.laps, on_step=watch)
                venv.close()
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(found, indent=1) + "\n")
    print({k: len(v) for k, v in found.items()})


if __name__ == "__main__":
    main()
