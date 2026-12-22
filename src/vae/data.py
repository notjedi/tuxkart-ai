"""VAE dataset: collect grayscale frames from SuperTuxKart, then train/evaluate helpers."""
import multiprocessing as mp
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.features import ACTION_SPACE
from src.vae.model import FRAME_HEIGHT, FRAME_WIDTH, preprocess, vae_loss

EPISODE_DECISIONS = 600  # cap per episode so data spreads across many tracks
ACTION_NVEC = np.array(ACTION_SPACE)


def collect_worker(
    worker_id: int,
    num_frames: int,
    quality: str,
    random_episode_prob: float = 0.3,
    sample_prob: float = 0.25,
    seed: int = 0,
    out_path: Path = None,
) -> None:
    """Drive random tracks and save `num_frames` sampled uint8 frames to `out_path` (.npy).

    Each episode draws a random track, direction and kart. With `random_episode_prob` the
    kart is player-driven with random actions (each held 1-8 decisions), so off-track and
    wall frames are in the data; otherwise the game's AI drives.
    """
    from src.utils import make_env

    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)
    race_args = {"track": None, "kart": None, "reverse": None, "ai_controlled": False}
    env = make_env(worker_id, quality, race_args, max_steps=2 * EPISODE_DECISIONS)()
    agent = env.unwrapped_agent
    frames = np.zeros((num_frames, FRAME_HEIGHT, FRAME_WIDTH), np.uint8)
    count, start = 0, time.time()
    try:
        while count < num_frames:
            agent.race_args["ai_controlled"] = bool(rng.random() >= random_episode_prob)
            obs, done = env.reset(), False
            action, hold = None, 0
            while not done and count < num_frames:
                if not agent.ai_controlled:
                    if hold == 0:
                        action, hold = rng.integers(0, ACTION_NVEC), int(rng.integers(1, 9))
                    hold -= 1
                obs, _, done, _ = env.step(action)
                if rng.random() < sample_prob:
                    frames[count] = obs["image"][0]  # grey
                    count += 1
            print(f"worker {worker_id}: {count}/{num_frames} frames ({time.time() - start:.0f}s)", flush=True)
    finally:
        env.close()
    np.save(out_path, frames)


def collect_dataset(out_dir: Path, total_frames: int, num_workers: int, quality: str) -> Path:
    """Run `num_workers` collector processes and merge them into `out_dir / "frames.npy"`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_worker = [total_frames // num_workers] * num_workers
    per_worker[-1] += total_frames - sum(per_worker)
    parts = [out_dir / f"part_{i}.npy" for i in range(num_workers)]

    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=collect_worker,
            args=(i, per_worker[i], quality),
            kwargs={"seed": 1000 + i, "out_path": parts[i]},
        )
        for i in range(num_workers)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"collector exited with code {p.exitcode}")

    out_path = out_dir / "frames.npy"
    merged = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.uint8, shape=(total_frames, FRAME_HEIGHT, FRAME_WIDTH)
    )
    offset = 0
    for part, n in zip(parts, per_worker):
        merged[offset : offset + n] = np.load(part)
        offset += n
        part.unlink()
    merged.flush()
    return out_path


class FrameDataset(Dataset):
    """Memory-mapped uint8 frames; items are (96, 144) uint8 tensors."""

    def __init__(self, path: Path, indices: np.ndarray):
        self.frames = np.load(path, mmap_mode="r")
        self.indices = np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> torch.Tensor:
        return torch.from_numpy(np.array(self.frames[self.indices[i]]))


def _run_epoch(model, loader, optimizer, beta, device, kind, stats: Optional[dict]) -> float:
    totals = np.zeros(3)
    batches = 0
    for frames in loader:
        x = preprocess(frames.to(device, non_blocking=True))
        recon, mu, logvar = model(x)
        loss, recon_loss, kl = vae_loss(recon, x, mu, logvar, beta, kind)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        totals += (loss.item(), recon_loss.item(), kl.item())
        batches += 1
    totals /= max(batches, 1)
    if stats is not None:
        stats.update(loss=totals[0], recon=totals[1], kl=totals[2])
    return float(totals[0])


def train_epoch(model, loader, optimizer, beta: float, device, kind: str = "bce", stats: Optional[dict] = None) -> float:
    """One pass over `loader`; returns the mean total loss (fills `stats` with loss/recon/kl)."""
    model.train()
    return _run_epoch(model, loader, optimizer, beta, device, kind, stats)


@torch.no_grad()
def evaluate(model, loader, beta: float, device, kind: str = "bce", stats: Optional[dict] = None) -> float:
    model.eval()
    return _run_epoch(model, loader, None, beta, device, kind, stats)
