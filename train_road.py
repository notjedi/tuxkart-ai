"""Collect labelled frames on the training tracks and train the road encoder.

Usage:
    python train_road.py --collect                             # data/road-depth/<track>_<fwd|rev>.npz
    python train_road.py --val_tracks hacienda zengarden ...   # check: how well does it read unseen tracks?
    python train_road.py --out models/road-depth.pth                 # final: train on all 18 tracks
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from src.device import resolve_device
from src.road import LABELS, RoadEncoder, augment, collect_track, road_loss
from src.runlog import git_commit
from src.utils import STK

ROOT = Path(__file__).absolute().parent


def _collect_job(job):
    track, reverse, frames, seed, out_dir = job
    start = time.time()
    data = collect_track(track, reverse, frames, seed)
    np.savez(out_dir / f"{track}_{'rev' if reverse else 'fwd'}.npz", **data)
    return track, reverse, int(data["episodes"].max()) + 1, time.time() - start


def collect(out_dir: Path, frames_per_direction: int, workers: int, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(t, rev, frames_per_direction, seed, out_dir) for t in STK.TRAIN_TRACKS for rev in (False, True)]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:  # a fresh game per job
        for i, (track, reverse, episodes, secs) in enumerate(pool.imap_unordered(_collect_job, jobs, chunksize=1)):
            print(f"{i + 1}/{len(jobs)} {track} {'reverse' if reverse else 'forward'}: {episodes} episodes, {secs:.0f}s", flush=True)


def load(data_dir: Path, tracks: list) -> tuple:
    """(frames, labels, track name per frame) of both directions of `tracks`."""
    if set(tracks) & set(STK.HELD_OUT):
        raise ValueError("held-out tracks must not be used here")
    parts = [np.load(data_dir / f"{t}_{d}.npz") for t in tracks for d in ("fwd", "rev")]
    names = np.concatenate([[str(p["track"])] * len(p["labels"]) for p in parts])
    return np.concatenate([p["frames"] for p in parts]), np.concatenate([p["labels"] for p in parts]), names


@torch.no_grad()
def predict(model, frames: np.ndarray, device, batch: int = 512) -> np.ndarray:
    model.eval()
    return np.concatenate([
        model(torch.from_numpy(frames[i : i + batch]).to(device).float() / 255).cpu().numpy()
        for i in range(0, len(frames), batch)
    ])


def scores(pred: np.ndarray, target: np.ndarray) -> dict:
    """R2 per label (1 = perfect, 0 = no better than the average) and how often bends are read the right way."""
    r2 = 1 - ((pred - target) ** 2).sum(0) / np.maximum(((target - target.mean(0)) ** 2).sum(0), 1e-9)
    out = {name: round(float(v), 3) for name, v in zip(LABELS, r2)}
    i = LABELS.index("right_30")
    bend = np.abs(target[:, i]) > 0.15  # the road 30 m ahead is over 4.5 m to one side
    out["side_right_way"] = round(float((np.sign(pred[bend, i]) == np.sign(target[bend, i])).mean()), 3)
    return out


def train(args):
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    frames, labels, _ = load(args.data_dir, [t for t in STK.TRAIN_TRACKS if t not in args.val_tracks])
    val = load(args.data_dir, args.val_tracks) if args.val_tracks else None
    model = RoadEncoder(inputs=frames.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * (len(frames) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    print(f"{len(frames)} training frames, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {device}")
    history = []
    for epoch in range(args.epochs):
        model.train()
        start, total, order = time.time(), 0.0, rng.permutation(len(frames))
        batches = len(frames) // args.batch_size
        for k in range(batches):
            idx = np.sort(order[k * args.batch_size : (k + 1) * args.batch_size])
            x, y = augment(torch.from_numpy(frames[idx]).to(device).float() / 255,
                           torch.from_numpy(labels[idx]).to(device))
            loss = road_loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()
        row = {"epoch": epoch, "loss": float(total) / batches}
        if val is not None and (epoch % 3 == 2 or epoch == args.epochs - 1):
            row["val"] = scores(predict(model, val[0], device), val[1])
        history.append(row)
        print(json.dumps(row), f"{time.time() - start:.0f}s", flush=True)
    if val is not None:
        for t in args.val_tracks:
            m = val[2] == t
            print(t, scores(predict(model, val[0][m], device), val[1][m]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "kind": "road", "inputs": model.inputs, "model": model.cpu().state_dict(), "history": history, "commit": git_commit(),
        "train_tracks": [t for t in STK.TRAIN_TRACKS if t not in args.val_tracks], "val_tracks": args.val_tracks,
    }, args.out)
    print("saved", args.out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--collect", action="store_true")
    p.add_argument("--data_dir", type=Path, default=ROOT / "data" / "road-depth")
    p.add_argument("--frames", type=int, default=3400, help="per track and direction")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--val_tracks", nargs="*", default=[], choices=STK.TRAIN_TRACKS, help="left out of training")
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
    collect(a.data_dir, a.frames, a.workers, a.seed) if a.collect else train(a)
