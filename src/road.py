"""Teach an encoder to read the road.

Track geometry is used here only to label training frames ("where does the road go from here?").
When racing, the encoder gets the picture and nothing else.
"""
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.features import ACCELERATE, BRAKE, COAST
from src.geometry import TrackGeometry
from src.utils import STK

AHEAD = (5, 10, 20, 30, 40)  # metres along the road
LABELS = (
    [f"right_{d}" for d in AHEAD] + [f"forward_{d}" for d in AHEAD]  # road point / distance, kart's view
    + ["offset", "heading_sin", "heading_cos", "half_width", "on_track"]
)
NUM_LABELS = len(LABELS)
MIRRORED = [i for i, name in enumerate(LABELS) if name.startswith("right_") or name in ("offset", "heading_sin")]


class RoadPath:
    """The track's centre line as something to walk along from any position."""

    def __init__(self, path_nodes, path_width, reverse: bool = False):
        nodes = np.asarray(path_nodes, np.float64)
        self.start, self.end = nodes[:, 0], nodes[:, 1]
        self.length = np.maximum(np.linalg.norm(self.end - self.start, axis=1), 1e-6)
        self.geometry = TrackGeometry(nodes, path_width)
        self.next = self._link(reverse)

    def _link(self, reverse: bool) -> np.ndarray:
        """Following segment: the neighbour in track order if it connects, else the closest one ahead."""
        n = len(self.start)
        gap = np.linalg.norm(self.end[:, None] - self.start[None], axis=2)
        order = (np.arange(n) + (-1 if reverse else 1)) % n
        ahead = (self.end - self.start) / self.length[:, None]
        behind = np.einsum("ijk,ik->ij", self.start[None] - self.end[:, None], ahead) < -1.0
        cost = gap + 1000.0 * behind + 1e6 * np.eye(n)
        return np.where(gap[np.arange(n), order] < 0.5, order, cost.argmin(axis=1))

    def ahead(self, segment: int, location: np.ndarray, distances) -> np.ndarray:
        """Centre-line points `distances` metres further along the road (ascending order)."""
        along = float((location - self.start[segment]) @ (self.end[segment] - self.start[segment])) / self.length[segment]
        along = float(np.clip(along, 0.0, self.length[segment]))
        points, walked = [], -along  # `walked` = distance from the kart to the start of `segment`
        for d in distances:
            while walked + self.length[segment] < d:
                walked += self.length[segment]
                segment = int(self.next[segment])
            t = (d - walked) / self.length[segment]
            points.append(self.start[segment] + t * (self.end[segment] - self.start[segment]))
        return np.array(points)

    def labels(self, location, front) -> np.ndarray:
        """What the driver should be able to tell from the picture; positive = to the right."""
        location, front = np.asarray(location, np.float64), np.asarray(front, np.float64)
        pose = self.geometry.query(location, front)
        fx, fz = front[0] - location[0], front[2] - location[2]
        norm = max(float(np.hypot(fx, fz)), 1e-8)
        fx, fz = fx / norm, fz / norm
        rel = self.ahead(pose.segment, location, AHEAD) - location
        scale = np.array(AHEAD, np.float64)
        right, forward = (rel[:, 0] * fz - rel[:, 2] * fx) / scale, (rel[:, 0] * fx + rel[:, 2] * fz) / scale
        # TrackGeometry counts offset and heading positive to the left
        rest = [-pose.offset / max(pose.half_width, 1e-6), -pose.heading_sin, pose.heading_cos,
                pose.half_width / 10.0, float(pose.on_track)]
        return np.clip(np.concatenate([right, forward, rest]), -2.0, 2.0).astype(np.float32)


class RoadDriver:
    """Drives for data: follows the road at changing offsets and speeds, with bursts of random steering,
    so the frames also show the road from bad positions and angles."""

    def __init__(self, rng, burst_prob: float = 0.012):
        self.rng, self.burst_prob = rng, burst_prob
        self.hold = self.burst = 0
        self.target_offset, self.target_speed, self.random_steer = 0.0, 15.0, 1

    def act(self, road: RoadPath, location, front, speed: float) -> np.ndarray:
        rng = self.rng
        if self.hold == 0:
            self.hold = int(rng.integers(10, 50))
            self.target_offset, self.target_speed = rng.uniform(-1.1, 1.1), rng.uniform(8, 24)
        self.hold -= 1
        if self.burst == 0 and rng.random() < self.burst_prob:
            self.burst, self.random_steer = int(rng.integers(4, 14)), int(rng.choice([0, 2]))
        location, front = np.asarray(location, np.float64), np.asarray(front, np.float64)
        pose = road.geometry.query(location, front)
        reach = np.clip(0.6 * speed, 5.0, 14.0)
        aim, beyond = road.ahead(pose.segment, location, (reach, reach + 2.0))
        along = beyond - aim
        side = np.array([along[2], 0.0, -along[0]]) / max(float(np.hypot(along[0], along[2])), 1e-6)  # right of the road
        aim = aim + side * self.target_offset * pose.half_width
        fx, fz = front[0] - location[0], front[2] - location[2]
        dx, dz = aim[0] - location[0], aim[2] - location[2]
        angle = float(np.arctan2(dx * fz - dz * fx, dx * fx + dz * fz))  # positive = to the right
        steer = 1 if abs(angle) < 0.06 else (2 if angle > 0 else 0)
        limit = self.target_speed if abs(angle) < 0.5 else 8.0
        drive = ACCELERATE if speed < limit else (BRAKE if speed > limit + 5 else COAST)
        if self.burst > 0:
            self.burst -= 1
            steer = self.random_steer
        return np.array([drive, steer, 0, 0, 0])


DRIVE = 60  # decisions (~5 s) before the next random start, so no part of a lap is out of reach


def collect_track(track: str, reverse: bool, num_frames: int, seed: int, sample_prob: float = 0.35) -> dict:
    """Labelled frames from short drives that start anywhere on the lap.

    The game's own AI drives the first half (the normal view of the road), the RoadDriver the second
    (bends, edges and bad angles, which the AI hardly ever shows).
    """
    if track in STK.HELD_OUT:
        raise ValueError(f"{track} is a held-out track: no model may see it before evaluation")
    from src.env import SkipFrame, STKAgent, STKEnv

    rng = np.random.default_rng([seed, zlib.crc32(track.encode()), int(reverse)])
    np.random.seed(int(rng.integers(2**31)))
    agent = STKAgent(STK.get_graphic_config("ld"), dict(track=track, kart="tux", reverse=reverse, num_karts=5))
    env = SkipFrame(STKEnv(agent), 2)
    frames = np.zeros((num_frames, *agent.frame_shape), np.uint8)
    along = np.zeros(num_frames, np.float32)
    labels, episodes = np.zeros((num_frames, NUM_LABELS), np.float32), np.zeros(num_frames, np.int32)
    by_game = np.arange(num_frames) < num_frames // 2
    count = episode = 0
    try:
        while count < num_frames:
            game = bool(by_game[count])
            if game or episode % 8 == 0 or not agent.fixed_race:  # else restart in place, which is faster
                agent.race_args.update(ai_controlled=game, kart=str(rng.choice(STK.KARTS)))
                agent._stop_race()
            agent.fixed_race = not game
            env.reset()
            agent.move_anywhere(rng)
            road = RoadPath(np.asarray(agent.track.path_nodes), np.asarray(agent.track.path_width), reverse)
            driver, info = RoadDriver(rng), agent.get_info()
            best, since, off = info["overall_distance"], 0, 0
            for _ in range(DRIVE):
                kart = agent.state.players[0].kart
                action = None if game else driver.act(road, kart.location, kart.front, info["speed"])
                frame, _, done, info = env.step(action)
                since = 0 if info["overall_distance"] > best + 1 else since + 1
                best = max(best, info["overall_distance"])
                off = 0 if info["on_track"] else off + 1
                lost = abs(info["offset"]) > 4 * info["half_width"] + 10
                if done or lost or max(since, off) > 40 or count == num_frames or by_game[count] != game:
                    break
                if rng.random() < sample_prob:
                    kart = agent.state.players[0].kart
                    frames[count], episodes[count] = frame, episode
                    labels[count] = road.labels(kart.location, kart.front)
                    along[count] = info["overall_distance"] / agent.track_length % 1
                    count += 1
            episode += 1
    finally:
        env.close()
    return {"frames": frames, "labels": labels, "episodes": episodes, "track": track, "reverse": reverse,
            "along": along, "driver": np.where(by_game, "game", "script")}


def mirror_labels(labels: torch.Tensor) -> torch.Tensor:
    """Labels of the left-right mirrored frame."""
    sign = torch.ones(NUM_LABELS, device=labels.device)
    sign[MIRRORED] = -1
    return labels * sign


def augment(frames: torch.Tensor, labels: torch.Tensor) -> tuple:
    """Mirror half the frames; vary brightness, contrast, gamma, noise and cover patches, so the
    encoder learns the shape of the road and not the look of 18 tracks. `frames` is (B, 1 or 2, H, W) in
    [0, 1]: grey, then depth, which is a measurement and only gets mirrored, noisy and covered."""
    b, _, h, w = frames.shape
    r = lambda lo, hi: torch.rand(b, 1, 1, 1, device=frames.device) * (hi - lo) + lo
    flip = torch.rand(b, device=frames.device) < 0.5
    frames = torch.where(flip[:, None, None, None], frames.flip(-1), frames)
    labels = torch.where(flip[:, None], mirror_labels(labels), labels)
    grey, depth = frames[:, :1], frames[:, 1:]
    x = grey.clamp(1e-3, 1) ** torch.exp(r(-0.6, 0.6))
    x = (x - 0.5) * r(0.5, 1.5) + 0.5 + r(-0.25, 0.25)
    x = torch.where(r(0, 1) < 0.15, 1 - x, x)  # dark road on light ground and the other way round
    x = x + torch.randn_like(x) * r(0, 0.06)
    x = torch.cat([x, depth + torch.randn_like(depth) * 0.01], 1)
    ys, xs = torch.arange(h, device=x.device)[None, None, :, None], torch.arange(w, device=x.device)[None, None, None]
    top, left = r(0, h), r(0, w)
    patch = (ys >= top) & (ys < top + r(5, 35)) & (xs >= left) & (xs < left + r(5, 45)) & (r(0, 1) < 0.5)
    return torch.where(patch, r(0, 1), x).clamp(0, 1), labels


class RoadEncoder(nn.Module):
    """Small CNN: grey frame (and depth) -> 64 features -> road labels. The policy gets both (`encode`).

    :param inputs: 1 = grey, 2 = grey and depth
    """

    def __init__(self, inputs: int = 1, features: int = 64, channels=(32, 64, 96, 128, 128)):
        super().__init__()
        self.inputs, self.features = inputs, features
        self.zdim = features + NUM_LABELS
        layers, c_in = [], inputs
        for i, c in enumerate(channels):
            layers += [nn.Conv2d(c_in, c, 5 if i == 0 else 3, 2 if i < 4 else 1, 2 if i == 0 else 1, bias=False),
                       nn.BatchNorm2d(c), nn.ReLU()]
            c_in = c
        self.conv = nn.Sequential(*layers, nn.Flatten())  # 6 x 9 cells keep where things are
        self.neck = nn.Sequential(nn.Dropout(0.3), nn.Linear(c_in * 6 * 9, features), nn.LayerNorm(features))
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.1), nn.Linear(features, NUM_LABELS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.neck(self.conv(x - 0.5)))

    def encode(self, x: torch.Tensor) -> tuple:
        """Same interface as SmallVAE.encode: (latent, None)."""
        z = self.neck(self.conv(x - 0.5))
        return torch.cat([self.head(z), z], dim=1), None


def road_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sharp turns count three times: they are rare in the data and where karts leave the road."""
    loss = nn.functional.smooth_l1_loss(pred, target, beta=0.2, reduction="none").mean(1)
    weight = 1 + 2 * (target[:, LABELS.index("right_20")].abs() > 0.4)
    return (loss * weight).sum() / weight.sum()
