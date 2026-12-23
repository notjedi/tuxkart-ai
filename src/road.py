"""Teach an encoder to read the road and see what is on it.

Track geometry and the game's instance map are used here only to label training frames ("where does
the road go from here?", "is there a banana?").
When racing, the encoder gets the picture and nothing else.
"""
import zlib

import numpy as np
import torch
from torch import nn

from src.features import ACCELERATE, BRAKE, COAST
from src.geometry import TrackGeometry
from src.items import CELLS, FAR, ITEM_LABELS, KINDS, item_labels, item_map, nearness, objects_of
from src.starts import bends
from src.utils import STK

AHEAD = (5, 10, 20, 30, 40)  # metres along the road
ROAD_LABELS = (
    [f"right_{d}" for d in AHEAD] + [f"forward_{d}" for d in AHEAD]  # road point / distance, kart's view
    + ["offset", "heading_sin", "heading_cos", "half_width", "on_track"]
)
LABELS = ROAD_LABELS + ITEM_LABELS
NUM_ROAD, NUM_LABELS = len(ROAD_LABELS), len(LABELS)
MIRRORED = [i for i, name in enumerate(LABELS)
            if name.startswith("right_") or name.endswith("_side") or name in ("offset", "heading_sin")]
DETAIL = 2  # the game renders this many times larger for encoders that see colour, see `picture`
GROUPS = {  # share of every training batch; fixed on purpose
    "sharp turn": 0.25, "box or nitro": 0.20, "banana": 0.20, "rival": 0.15, "lost": 0.10, "normal": 0.10,
}
# when recording; "trouble" = where a trained driver missed the road (tools/find_trouble.py)
RECORD_STARTS = {"anywhere": 0.2, "box": 0.1, "nitro": 0.1, "banana": 0.15, "bend": 0.15, "lost": 0.1, "trouble": 0.2}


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
        return np.array([drive, steer, 0, 0, 0, 0])


DRIVE = 60  # decisions (~5 s) before the next random start, so no part of a lap is out of reach


def start_somewhere(agent, rng, places: dict) -> str:
    """Move the kart to the start of a short drive, more often to where rare things are. Returns the kind."""
    kind = str(rng.choice(list(RECORD_STARTS), p=list(RECORD_STARTS.values())))
    if kind == "lost":  # beside the road, or on it but turned away
        beside = rng.random() < 0.5
        side = rng.choice([-1, 1]) * rng.uniform(1.0, 1.6) if beside else rng.uniform(-0.9, 0.9)
        agent.move_anywhere(rng, side=side, turn=rng.uniform(-1.0, 1.0) if beside else rng.uniform(1.6, 4.7))
    elif kind == "bend" and places["bend"]:
        agent.move_anywhere(rng, distance=rng.choice(places["bend"]) - rng.uniform(0, 20))
    elif kind == "trouble" and places.get("trouble"):
        agent.move_anywhere(rng, distance=rng.choice(places["trouble"]) - rng.uniform(5, 45), side=rng.uniform(-0.7, 0.7))
    elif places.get(kind):
        distance, side = places[kind][rng.integers(len(places[kind]))]
        agent.move_anywhere(rng, distance=distance - rng.uniform(8, 35), side=np.clip(side + rng.normal(0, 0.5), -0.95, 0.95))
    else:
        agent.move_anywhere(rng)
        kind = "anywhere"
    return kind


def collect_track(track: str, reverse: bool, num_frames: int, seed: int, sample_prob: float = 0.35,
                  trouble: list = ()) -> dict:
    """Labelled frames from short drives that start all over the lap, often just before something rare.

    The game's own AI drives the first half (the normal view of the road), the RoadDriver the second
    (bends, edges and bad angles, which the AI hardly ever shows).
    """
    if track in STK.HELD_OUT:
        raise ValueError(f"{track} is a held-out track: no model may see it before evaluation")
    from src.env import SkipFrame, STKAgent, STKEnv

    rng = np.random.default_rng([seed, zlib.crc32(track.encode()), int(reverse)])
    np.random.seed(int(rng.integers(2**31)))
    agent = STKAgent(STK.get_graphic_config("ld", STK.WIDTH * DETAIL, STK.HEIGHT * DETAIL),
                     dict(track=track, kart="tux", reverse=reverse, num_karts=5))
    env = SkipFrame(STKEnv(agent), 2)
    frames = np.zeros((num_frames, *agent.frame_shape), np.uint8)
    along = np.zeros(num_frames, np.float32)
    maps = np.zeros((num_frames, len(KINDS), *CELLS), np.uint8)
    labels, episodes = np.zeros((num_frames, NUM_LABELS), np.float32), np.zeros(num_frames, np.int32)
    by_game = np.arange(num_frames) < num_frames // 2
    of_trouble = np.zeros(num_frames, bool)
    count = episode = 0
    road = places = None
    try:
        while count < num_frames:
            game = bool(by_game[count])
            if game or episode % 8 == 0 or not agent.fixed_race:  # else restart in place, which is faster
                agent.race_args.update(ai_controlled=game, kart=str(rng.choice(STK.KARTS)))
                agent.stop_race()
            agent.fixed_race = not game
            env.reset()
            if road is None:
                road = RoadPath(np.asarray(agent.track.path_nodes), np.asarray(agent.track.path_width), reverse)
                places = {**agent.find_items(), "bend": bends(agent), "trouble": list(trouble)}
            kind = start_somewhere(agent, rng, places)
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
                    frames[count], episodes[count], of_trouble[count] = frame, episode, kind == "trouble"
                    instance, objects = np.asarray(agent.race.render_data[0].instance), objects_of(agent.state, kart.id)
                    if not instance.any():
                        raise RuntimeError("no instance map: pystk only draws it for the first game of a process")
                    maps[count] = item_map(objects, instance, kart.location)
                    labels[count] = np.concatenate([
                        road.labels(kart.location, kart.front),
                        item_labels(objects, instance, kart.location, kart.front),
                    ])
                    along[count] = info["overall_distance"] / agent.track_length % 1
                    count += 1
            episode += 1
    finally:
        env.close()
    return {"frames": frames, "labels": labels, "episodes": episodes, "track": track, "reverse": reverse,
            "maps": maps, "along": along, "trouble": of_trouble, "driver": np.where(by_game, "game", "script")}


def mirror_labels(labels: torch.Tensor) -> torch.Tensor:
    """Labels of the left-right mirrored frame."""
    sign = torch.ones(NUM_LABELS, device=labels.device)
    sign[MIRRORED] = -1
    return labels * sign


def augment(frames: torch.Tensor, labels: torch.Tensor, maps: torch.Tensor) -> tuple:
    """Mirror half the frames; vary brightness, contrast, gamma, noise and cover patches, so the
    encoder learns the shape of the road and not the look of 18 tracks. `frames` is (B, C, H, W) in [0, 1]:
    grey, then depth and colour, which only get mirrored, noisy and covered."""
    b, _, h, w = frames.shape
    r = lambda lo, hi: torch.rand(b, 1, 1, 1, device=frames.device) * (hi - lo) + lo
    flip = torch.rand(b, device=frames.device) < 0.5
    frames = torch.where(flip[:, None, None, None], frames.flip(-1), frames)
    labels = torch.where(flip[:, None], mirror_labels(labels), labels)
    maps = torch.where(flip[:, None, None, None], maps.flip(-1), maps)
    grey, depth = frames[:, :1], frames[:, 1:]
    x = grey.clamp(1e-3, 1) ** torch.exp(r(-0.6, 0.6))
    x = (x - 0.5) * r(0.5, 1.5) + 0.5 + r(-0.25, 0.25)
    x = torch.where(r(0, 1) < 0.15, 1 - x, x)  # dark road on light ground and the other way round
    x = x + torch.randn_like(x) * r(0, 0.06)
    x = torch.cat([x, depth + torch.randn_like(depth) * 0.01], 1)
    ys, xs = torch.arange(h, device=x.device)[None, None, :, None], torch.arange(w, device=x.device)[None, None, None]
    top, left = r(0, h), r(0, w)
    patch = (ys >= top) & (ys < top + r(5, 35)) & (xs >= left) & (xs < left + r(5, 45)) & (r(0, 1) < 0.5)
    return torch.where(patch, r(0, 1), x).clamp(0, 1), labels, maps


class ItemFinder(nn.Module):
    """Looks at every patch of the picture for boxes, nitro, bananas and rivals.

    The same small filters slide over the whole picture, so a banana learned on the left is known on the
    right, and tiny ones are not lost. (One layer that read the whole picture at once missed most items
    on new tracks.)
    """

    def __init__(self, inputs: int, channels=(24, 48, 64, 64, 64)):
        super().__init__()
        strides, dilations = (2, 2, 1, 1, 1), (1, 1, 1, 2, 4)  # down to 24 x 36 cells, then a wider view
        layers, c_in = [], inputs
        for c, stride, dilation in zip(channels, strides, dilations):
            layers += [nn.Conv2d(c_in, c, 3, stride, dilation, dilation, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            c_in = c
        self.net = nn.Sequential(*layers, nn.Dropout2d(0.1), nn.Conv2d(c_in, 2 * len(KINDS), 1))
        nn.init.constant_(self.net[-1].bias[: len(KINDS)], -4.0)  # most cells are empty
        # per kind (a, b): chance = sigmoid(a * logit + b), so that 0.5 is a coin flip (see `calibrate`)
        self.register_buffer("calibration", torch.tensor([[1.0, 0.0]] * len(KINDS)))

    def forward(self, x: torch.Tensor) -> tuple:
        """(is it there, as logits; how near), each (B, kinds, rows, columns)."""
        out = self.net(x - 0.5)
        return out[:, : len(KINDS)], out[:, len(KINDS) :]

    def summary(self, x: torch.Tensor) -> torch.Tensor:
        """The nearest one of each kind, (B, 3 per kind): chance it is there, then place in the picture
        (-1 = left edge, 1 = right edge) and nearness, both times that chance."""
        logits, near = self(x)
        chance, near = torch.sigmoid(logits).flatten(2), near.clamp(0, 1).flatten(2)
        best = (chance * (0.25 + near)).argmax(2, keepdim=True)
        seen, near = chance.gather(2, best), near.gather(2, best)
        place = (best % CELLS[1] + 0.5) / CELLS[1] * 2 - 1
        a, b = self.calibration.split(1, dim=1)
        seen = torch.sigmoid(a * torch.logit(seen, 1e-6) + b)
        return torch.cat([seen, seen * place, seen * near], dim=2).flatten(1)


class RoadEncoder(nn.Module):
    """Small CNN: grey frame (and depth) -> 64 features -> road labels, and next to it an `ItemFinder`.
    The policy gets all of them (`encode`).

    :param inputs: 1 = grey, 2 = grey and depth, 4 = these and colour, which only the ItemFinder sees
    :param items: False = the encoders up to V1.3, which only read the road
    """

    def __init__(self, inputs: int = 4, items: bool = True, features: int = 64, channels=(32, 64, 96, 128, 128)):
        super().__init__()
        self.inputs, self.features = inputs, features
        self.detail = DETAIL if inputs > 2 else 1
        self.zdim = features + (NUM_LABELS if items else NUM_ROAD)
        layers, c_in = [], min(inputs, 2)
        for i, c in enumerate(channels):
            layers += [nn.Conv2d(c_in, c, 5 if i == 0 else 3, 2 if i < len(channels) - 1 else 1, 2 if i == 0 else 1, bias=False),
                       nn.BatchNorm2d(c), nn.ReLU()]
            c_in = c
        self.conv = nn.Sequential(*layers, nn.Flatten())  # 6 x 9 cells keep where things are
        self.neck = nn.Sequential(nn.Dropout(0.3), nn.Linear(c_in * 6 * 9, features), nn.LayerNorm(features))
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.1), nn.Linear(features, NUM_ROAD))
        self.items = ItemFinder(inputs) if items else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Road labels, (B, NUM_ROAD)."""
        return self.head(self.neck(self.conv(x[:, :2] - 0.5)))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """What the policy gets, (B, zdim): road labels, the nearest item of each kind, features."""
        z = self.neck(self.conv(x[:, :2] - 0.5))
        return torch.cat([self.head(z), *([self.items.summary(x)] if self.items else []), z], dim=1)


def road_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return nn.functional.smooth_l1_loss(pred.contiguous(), target.contiguous(), beta=0.2)  # mps needs contiguous


def item_loss(found: tuple, maps: torch.Tensor) -> torch.Tensor:
    """Per cell: is it there (hard cells count most, see arxiv.org/abs/1708.02002), and if so how near.
    Cells with something too far away are left out."""
    logits, near = found
    there = (maps > FAR).float()
    loss = nn.functional.binary_cross_entropy_with_logits(logits, there, reduction="none")
    p = torch.sigmoid(logits)
    miss = there * (1 - p) + (1 - there) * p
    weight = (0.75 * there + 0.25 * (1 - there)) * miss**2 * (maps != FAR)
    count = there.sum().clamp(min=1)
    distance = nn.functional.smooth_l1_loss(near.contiguous(), nearness(maps.float()), beta=0.1, reduction="none")
    return (loss * weight).sum() / count + (distance * there).sum() / count


def calibrate(chance: np.ndarray, there: np.ndarray) -> tuple:
    """(a, b) that make sigmoid(a * logit(chance) + b) a fair guess of whether the thing is there.

    The finder reports its best cell out of 864 and training favours finding things, so its raw chance is
    too high. Pictures with and without the thing weigh the same: how often it was recorded says nothing about
    a race. Fit this on tracks the model was not trained on."""
    x = torch.logit(torch.as_tensor(chance, dtype=torch.float64), 1e-6)
    y = torch.as_tensor(there, dtype=torch.float64)
    weight = torch.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    ab = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([ab], max_iter=100, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        out = nn.functional.binary_cross_entropy_with_logits(ab[0] * x + ab[1], y, weight)
        out.backward()
        return out

    opt.step(loss)
    return tuple(ab.detach().tolist())


def group_frames(labels: np.ndarray, trouble: np.ndarray = None) -> np.ndarray:
    """Index into `GROUPS` for each frame. A frame that fits several goes to the one with the fewest frames.
    Frames from places where a driver missed the road (`trouble`) count as sharp turns."""
    of = {name: labels[:, i] for i, name in enumerate(LABELS)}
    fits = {
        "sharp turn": (np.abs(of["right_20"]) > 0.4) | (False if trouble is None else trouble),
        "box or nitro": (of["box_seen"] > 0) | (of["nitro_seen"] > 0),
        "banana": of["banana_seen"] > 0,
        "rival": (of["rival_seen"] > 0) & (of["rival_near"] > 0.5),  # within 20 m
        "lost": (of["on_track"] == 0) | (of["heading_cos"] < 0),
    }
    names = list(GROUPS)
    out = np.full(len(labels), names.index("normal"))
    for name in sorted(fits, key=lambda n: -fits[n].sum()):  # the rarest last, so that it wins
        out[fits[name]] = names.index(name)
    return out


class MixedBatches:
    """Draws batches with the fixed mix of `GROUPS`.

    Inside a group a track counts by the square root of its frames there: a track full of bananas does
    not take over, and one with ten banana frames is not shown them over and over.
    """

    def __init__(self, labels: np.ndarray, tracks: np.ndarray, batch_size: int, rng, trouble: np.ndarray = None):
        self.rng, self.groups = rng, group_frames(labels, trouble)
        share = np.array(list(GROUPS.values())) * (np.bincount(self.groups, minlength=len(GROUPS)) > 0)
        exact = batch_size * share / share.sum()
        self.counts = np.floor(exact).astype(int)
        self.counts[np.argsort(self.counts - exact)[: batch_size - self.counts.sum()]] += 1
        self.members, self.chances = [], []
        for g in range(len(GROUPS)):
            members = np.flatnonzero(self.groups == g)
            _, of_track, sizes = np.unique(tracks[members], return_inverse=True, return_counts=True)
            chance = 1 / np.sqrt(sizes[of_track]) if len(members) else np.zeros(0)
            self.members.append(members)
            self.chances.append(np.cumsum(chance / chance.sum()) if len(members) else chance)

    def draw(self) -> np.ndarray:
        """Frame indices of one batch, in ascending order."""
        picks = [m[np.minimum(np.searchsorted(c, self.rng.random(n)), len(m) - 1)]
                 for m, c, n in zip(self.members, self.chances, self.counts) if n]
        return np.sort(np.concatenate(picks))
