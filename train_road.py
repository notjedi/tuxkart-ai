"""Collect labelled frames on the training tracks and train the road encoder.

Usage:
    python train_road.py --collect                             # data/road-items/<track>_<fwd|rev>/*.npy
    python train_road.py --val_tracks hacienda zengarden ...   # check on unseen tracks, fit the calibration
    python train_road.py --out models/road-items.pth --calibration models/road-items-val.pth  # final: all 18 tracks
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from src.device import resolve_device
from src.items import KINDS
from src.road import (
    GROUPS,
    LABELS,
    NUM_LABELS,
    NUM_ROAD,
    MixedBatches,
    RoadEncoder,
    augment,
    calibrate,
    collect_track,
    item_loss,
    road_loss,
)
from src.runlog import git_commit
from src.utils import STK

ROOT = Path(__file__).absolute().parent


def _collect_job(job):
    track, reverse, frames, seed, out_dir, trouble = job
    start = time.time()
    data = collect_track(track, reverse, frames, seed, trouble=trouble)
    folder = out_dir / f"{track}_{'rev' if reverse else 'fwd'}"
    folder.mkdir(exist_ok=True)
    for name in ("frames", "labels", "maps", "episodes", "along", "driver", "trouble"):
        np.save(folder / f"{name}.npy", data[name])
    return track, reverse, int(data["episodes"].max()) + 1, time.time() - start


def collect(out_dir: Path, tracks: list, frames_per_direction: int, workers: int, seed: int, trouble: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(t, rev, frames_per_direction, seed, out_dir, trouble.get(f"{t}_{'rev' if rev else 'fwd'}", []))
            for t in tracks for rev in (False, True)]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:  # a fresh game per job
        for i, (track, reverse, episodes, secs) in enumerate(pool.imap_unordered(_collect_job, jobs, chunksize=1)):
            print(f"{i + 1}/{len(jobs)} {track} {'reverse' if reverse else 'forward'}: {episodes} episodes, {secs:.0f}s", flush=True)


class Frames:
    """Pictures of several recordings, read from disk as they are needed (they do not fit in memory)."""

    def __init__(self, files: list):
        self.parts = [np.load(f, mmap_mode="r") for f in files]
        self.ends = np.cumsum([len(p) for p in self.parts])
        self.shape = (int(self.ends[-1]), *self.parts[0].shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index) -> np.ndarray:
        """uint8 frames at ascending indices."""
        index = np.asarray(index)
        part = np.searchsorted(self.ends, index, side="right")
        starts = self.ends - [len(p) for p in self.parts]
        return np.concatenate([np.asarray(self.parts[i][index[part == i] - starts[i]]) for i in np.unique(part)])


def load(data_dirs: list, tracks: list) -> tuple:
    """(frames, labels, item maps, track name per frame, from a trouble spot?) of both directions of `tracks`, from every recording."""
    if set(tracks) & set(STK.HELD_OUT):
        raise ValueError("held-out tracks must not be used here")
    folders = [data_dir / f"{t}_{d}" for data_dir in data_dirs for t in tracks for d in ("fwd", "rev")]
    labels = [np.load(f / "labels.npy") for f in folders]
    names = np.concatenate([[f.name[:-4]] * len(y) for f, y in zip(folders, labels)])
    maps = np.concatenate([np.load(f / "maps.npy") for f in folders])
    trouble = np.concatenate([np.load(f / "trouble.npy") if (f / "trouble.npy").exists() else np.zeros(len(y), bool)
                              for f, y in zip(folders, labels)])
    return Frames([f / "frames.npy" for f in folders]), np.concatenate(labels), maps, names, trouble


@torch.no_grad()
def predict(model, frames, device, batch: int = 512) -> np.ndarray:
    """The labels as the policy gets them."""
    model.eval()
    return np.concatenate([
        model.encode(torch.from_numpy(frames[np.arange(i, min(i + batch, len(frames)))]).to(device).float() / 255)
        [:, :NUM_LABELS].cpu().numpy()
        for i in range(0, len(frames), batch)
    ])


def scores(pred: np.ndarray, target: np.ndarray, maps: np.ndarray) -> dict:
    """How well the road and the objects on it are read.

    bends / sharp: share of bends (road 30 m ahead over 4.5 m to one side) and sharp turns seen the right way.
    Per kind of object: auc (0.5 = blind), found and false alarms at a 50% threshold, found within 15 m,
    and for the ones that are there, the share placed on the correct side. False alarms and auc only look
    at pictures without a single pixel of that kind: one that is far away or tiny is not a mistake.
    """
    of = {name: (pred[:, i], target[:, i]) for i, name in enumerate(LABELS)}
    right_way = lambda name, least: float(np.mean((np.sign(of[name][0]) == np.sign(of[name][1]))[np.abs(of[name][1]) > least]))
    out = {"bends": right_way("right_30", 0.15), "sharp": right_way("right_20", 0.4),
           "offset_error": float(np.abs(of["offset"][0] - of["offset"][1]).mean())}
    for k, kind in enumerate(KINDS):
        (p, t), (side, true_side), near = of[f"{kind}_seen"], of[f"{kind}_side"], of[f"{kind}_near"][1]
        there, empty = t > 0, ~maps[:, k].any((1, 2))
        n, m = int(there.sum()), int(empty.sum())
        rank = np.argsort(np.argsort(np.concatenate([p[there], p[empty]])))[:n]
        aside = there & (np.abs(true_side) > 0.1)
        close = there & (near > 1 - 15 / 40)
        out[kind] = {
            "auc": float((rank.sum() - n * (n - 1) / 2) / max(n * m, 1)),
            "found": float((p[there] > 0.5).mean()), "found_close": float((p[close] > 0.5).mean()),
            "false_alarms": float((p[empty] > 0.5).mean()),
            "side": float((np.sign(side[aside]) == np.sign(true_side[aside])).mean()), "n": n,
        }
    rounded = lambda v: {k: rounded(x) for k, x in v.items()} if isinstance(v, dict) else round(v, 3)
    return rounded(out)


def fit_calibration(model, predicted: np.ndarray, labels: np.ndarray, maps: np.ndarray):
    """Set the finder's `calibration` from tracks it was not trained on; `predicted` was made without one."""
    for k, kind in enumerate(KINDS):
        there, empty = labels[:, LABELS.index(f"{kind}_seen")] > 0, ~maps[:, k].any((1, 2))
        use = there | empty
        ab = calibrate(predicted[use, LABELS.index(f"{kind}_seen")], there[use])
        model.items.calibration[k] = torch.tensor(ab)


def train(args):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tracks = [t for t in args.tracks if t not in args.val_tracks]
    frames, labels, maps, names, trouble = load(args.data_dir, tracks)
    val = load(args.data_dir, args.val_tracks) if args.val_tracks else None
    model = RoadEncoder(inputs=frames.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * (len(frames) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    print(f"{len(frames)} training frames, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {device}")
    batches_of = MixedBatches(labels, names, args.batch_size, rng)
    print({g: int(n) for g, n in zip(GROUPS, np.bincount(batches_of.groups, minlength=len(GROUPS)))},
          "from trouble spots", int(trouble.sum()), flush=True)
    history = []
    for epoch in range(args.epochs):
        model.train()
        start, total = time.time(), 0.0
        batches = len(frames) // args.batch_size
        for _ in range(batches):
            idx = batches_of.draw()
            x, y, m = augment(torch.from_numpy(frames[idx]).to(device).float() / 255,
                              torch.from_numpy(labels[idx]).to(device), torch.from_numpy(maps[idx]).to(device))
            loss = road_loss(model(x), y[:, :NUM_ROAD]) + item_loss(model.items(x), m)  # they share no layers
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()
        row = {"epoch": epoch, "loss": float(total) / batches}
        if val is not None and (epoch % 3 == 2 or epoch == args.epochs - 1):
            row["val"] = scores(predict(model, val[0], device), val[1], val[2])
        history.append(row)
        print(json.dumps(row), f"{time.time() - start:.0f}s", flush=True)
    if val is not None:
        fit_calibration(model, predict(model, val[0], device), val[1], val[2])
        predicted = predict(model, val[0], device)
        print("calibrated", json.dumps(scores(predicted, val[1], val[2])))
        for t in args.val_tracks:
            m = val[3] == t
            print(t, json.dumps(scores(predicted[m], val[1][m], val[2][m])))
    elif args.calibration:
        model.items.calibration.copy_(torch.load(args.calibration, "cpu", weights_only=False)["model"]["items.calibration"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "kind": "road", "inputs": model.inputs, "items": True, "model": model.cpu().state_dict(), "history": history,
        "commit": git_commit(), "train_tracks": tracks, "val_tracks": args.val_tracks,
    }, args.out)
    print("saved", args.out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--collect", action="store_true")
    p.add_argument("--data_dir", type=Path, nargs="+", default=[ROOT / "data" / "road-items"],
                   help="recordings to train on, all together; --collect writes to the first")
    p.add_argument("--frames", type=int, default=3400, help="per track and direction")
    p.add_argument("--tracks", nargs="*", default=STK.TRAIN_TRACKS, choices=STK.TRAIN_TRACKS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--trouble", type=Path, default=ROOT / "data" / "trouble.json",
                   help="places to record more of, from tools/find_trouble.py; without the file there are none")
    p.add_argument("--val_tracks", nargs="*", default=[], choices=STK.TRAIN_TRACKS, help="left out of training")
    p.add_argument("--calibration", type=Path, help="take the item calibration from this --val_tracks run")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out", type=Path, default=ROOT / "models" / "road-val.pth")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    if a.collect:
        collect(a.data_dir[0], a.tracks, a.frames, a.workers, a.seed,
                json.loads(a.trouble.read_text()) if a.trouble.exists() else {})
    else:
        train(a)
