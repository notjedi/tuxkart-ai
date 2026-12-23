"""What else is on the road: labels that teach the encoder to see items and rivals.

The game's instance map says which pixels belong to which item or kart. It is used only to label
training frames; when racing, the encoder gets the picture and nothing else.
"""
import numpy as np
import pystk

KINDS = ("box", "nitro", "banana", "rival")  # "banana" includes bubblegum on the road: both are to be avoided
ITEM_LABELS = [f"{kind}_{what}" for kind in KINDS for what in ("seen", "side", "near")]
MAX_DISTANCE = 40.0  # metres; further away counts as not there
MIN_PIXELS = 1 / 9000  # share of the picture an object must cover to count as seen: 1.5 pixels of 96 x 144
CELLS = (24, 36)  # the picture is searched in this many rows and columns
FAR = 1  # in an item map: something is there, but further than MAX_DISTANCE
KART_CLASS = 1  # top byte of an instance id
_TYPES = {
    pystk.Item.Type.BONUS_BOX: "box", pystk.Item.Type.NITRO_BIG: "nitro", pystk.Item.Type.NITRO_SMALL: "nitro",
    pystk.Item.Type.BANANA: "banana", pystk.Item.Type.BUBBLEGUM: "banana",
}


def kind_of(item) -> str:
    """Kind of a `pystk.Item`, or None."""
    return _TYPES.get(item.type)


def item_labels(objects, instance: np.ndarray, location, front) -> np.ndarray:
    """For the nearest visible object of each kind: seen (0 or 1), side, near.

    side: metres to the right per metre ahead, so where it is in the picture (0 = straight ahead);
    near: 1 = touching, 0 = `MAX_DISTANCE` away. Both are 0 when nothing is seen.

    :param objects: (kind, instance id, location) of every item and rival
    :param instance: the game's instance map of the picture
    """
    location, front = np.asarray(location, np.float64), np.asarray(front, np.float64)
    fx, fz = front[0] - location[0], front[2] - location[2]
    norm = max(float(np.hypot(fx, fz)), 1e-8)
    fx, fz = fx / norm, fz / norm
    ids, counts = np.unique(instance, return_counts=True)
    visible = set(ids[counts >= MIN_PIXELS * instance.size].tolist())
    out, nearest = np.zeros(len(ITEM_LABELS), np.float32), {}
    for kind, instance_id, where in objects:
        if instance_id not in visible:
            continue
        dx, _, dz = np.asarray(where, np.float64) - location
        ahead, distance = dx * fx + dz * fz, float(np.hypot(dx, dz))
        if distance > MAX_DISTANCE or distance >= nearest.get(kind, np.inf):
            continue
        nearest[kind] = distance
        i = 3 * KINDS.index(kind)
        out[i : i + 3] = 1.0, np.clip((dx * fz - dz * fx) / max(ahead, 1.0), -1.5, 1.5), 1 - distance / MAX_DISTANCE
    return out


def item_map(objects, instance: np.ndarray, location) -> np.ndarray:
    """Where each kind is in the picture, uint8 (kinds, *CELLS): 0 = nothing, FAR = too far to matter,
    2 to 255 = nearness of the nearest one in that cell (see `nearness`)."""
    location, (rows, cols) = np.asarray(location, np.float64), CELLS
    ids, inverse = np.unique(instance, return_inverse=True)
    values = np.zeros((len(KINDS), len(ids)), np.uint8)
    column = {int(i): c for c, i in enumerate(ids)}
    for kind, instance_id, where in objects:
        if instance_id in column:
            dx, _, dz = np.asarray(where, np.float64) - location
            near = 1 - float(np.hypot(dx, dz)) / MAX_DISTANCE
            values[KINDS.index(kind), column[instance_id]] = FAR if near < 0 else 2 + round(near * 253)
    h, w = instance.shape
    pixels = values[:, inverse.reshape(h, w)]
    return pixels.reshape(len(KINDS), rows, h // rows, cols, w // cols).max((2, 4))


def nearness(item_map):
    """Values of an item map as 0 (`MAX_DISTANCE` away) to 1 (touching)."""
    return (item_map - 2.0) / 253


def objects_of(state, me: int) -> list:
    """(kind, instance id, location) of every item and rival in a `pystk.WorldState`."""
    items = [(kind_of(i), int(i.id), i.location) for i in state.items if kind_of(i)]
    return items + [("rival", KART_CLASS << 24 | int(k.id), k.location) for k in state.karts if k.id != me]


BANANA_GIVES = (0, 1, 2)  # pystk.Attachment.Type: parachute, anvil, bomb
BOMB, NO_ATTACHMENT, SHIELD = 2, 9, 6


class ItemEvents:
    """What happened to this kart and the things on the road. Call once per sim step.

    Items stay in the game's list when they are taken, so touching one is judged by distance, and the same
    one does not count again for `AGAIN` steps.
    """

    REACH = 1.5  # metres
    AGAIN = 90  # sim steps, ~4 s
    OWN_BOMB = 22  # sim steps we must have had a bomb, so that throwing it back and forth earns nothing

    def __init__(self):
        self.counts = {"nitro": 0, "bananas": 0, "bombs_passed": 0}
        self.cans = set()  # nitro taken in this step, by type
        self.known, self.kinds, self.places = -1, [], np.zeros((0, 3))
        self.taken = {}
        self.t = self.bomb_steps = 0
        self.attachments = None

    def update(self, items, location, me: int, attachments) -> set:
        """Names from `counts` of what just happened. `me`: index into `attachments`, one per kart."""
        self.t += 1
        if len(items) != self.known:  # karts drop gum, so the list changes
            self.known, self.kinds = len(items), [kind_of(i) for i in items]
            self.types = [getattr(i.type, "name", None) for i in items]
            self.gum = [i.type == pystk.Item.Type.BUBBLEGUM for i in items]
            self.places = np.array([i.location for i in items], np.float64).reshape(-1, 3)
        old, new, happened = self.attachments, list(attachments), set()
        self.cans = set()
        near = np.flatnonzero(np.linalg.norm(self.places - np.asarray(location, np.float64), axis=1) < 2 * self.REACH)
        gap = {i: float(np.linalg.norm(self.places[i] - location)) for i in near}
        for i, distance in gap.items():
            if distance < self.REACH and self.t - self.taken.get(i, -10**6) > self.AGAIN:
                self.taken[i] = self.t
                if self.kinds[i] == "nitro":
                    happened.add("nitro")
                    self.cans.add(self.types[i])
                elif self.gum[i] and new[me] != SHIELD:
                    happened.add("bananas")
        if old is not None:
            if old[me] == NO_ATTACHMENT and new[me] in BANANA_GIVES and any(self.kinds[i] == "banana" for i in gap):
                happened.add("bananas")
            given = any(n == BOMB and o != BOMB for k, (o, n) in enumerate(zip(old, new)) if k != me)
            if old[me] == BOMB and new[me] != BOMB and given and self.bomb_steps >= self.OWN_BOMB:
                happened.add("bombs_passed")
        self.bomb_steps = self.bomb_steps + 1 if new[me] == BOMB else 0
        self.attachments = new
        for name in happened:
            self.counts[name] += 1
        return happened


class NitroTank:
    """How much nitro the kart has, in seconds. The game does not tell; a player sees it on the screen."""

    CAN = {"NITRO_SMALL": 1.0, "NITRO_BIG": 3.0}
    MAX = 20.0

    def __init__(self, step_size: float):
        self.step_size, self.left = step_size, 0.0

    def update(self, cans, pressed: bool) -> tuple:
        """(nitro burned in this sim step, button pressed on an empty tank). `cans`: types just taken."""
        burning, empty = pressed and self.left > 0, pressed and self.left <= 0
        if burning:
            self.left = max(0.0, self.left - self.step_size)
            self.left = 0.0 if self.left < 1e-6 else self.left
        self.left = min(self.MAX, self.left + sum(self.CAN[c] for c in cans))
        return burning, empty


class BoxRows:
    """Tells when the kart drove past a row of boxes without taking one. Call `update` once per sim step.

    One box is enough: the others in its row are not missed. A row does not count when the kart already has an
    item, when it was out of reach, or when rivals had just taken every box of it.

    :param boxes: (metres along the track, location) of every box on the road
    """

    SAME_ROW = 6.0  # metres between neighbours along the track
    PAST = 2.0  # metres behind the row where it is decided
    REACH = 12.0  # metres from the kart to a box when it passes: further away is another branch of the road
    TOUCH = 2.0
    BACK = 45  # sim steps, ~2 s: a box that was taken comes back
    TAKEN = 60  # sim steps for which taking a box counts for its row

    def __init__(self, boxes: list, track_length: float):
        boxes = sorted(boxes, key=lambda b: b[0])
        self.along, self.length = np.array([b[0] for b in boxes], np.float64), track_length
        self.places = np.array([b[1] for b in boxes], np.float64).reshape(-1, 3)
        self.row = np.cumsum(np.diff(self.along, prepend=self.along[:1]) > self.SAME_ROW)
        self.ends = np.array([self.along[self.row == r].max() for r in range(self.row.max() + 1)]) if boxes else np.zeros(0)
        self.reset()

    def reset(self):
        self.t, self.last, self.took = 0, None, -10**6
        self.gone = np.full(len(self.along), -10**6)  # when somebody last touched each box

    def update(self, distance: float, karts, me: int, holding: bool, took: bool, carried: bool) -> bool:
        """`distance`: ours along the track; `karts`: location of every kart; `took`: we got an item just now."""
        self.t += 1
        last, self.last = self.last, distance
        if took:
            self.took = self.t
        if not len(self.ends):
            return False
        gaps = np.linalg.norm(np.asarray(karts, np.float64)[:, None] - self.places[None], axis=2)
        self.gone[(gaps < self.TOUCH).any(axis=0)] = self.t
        if last is None or carried or not 0 < distance - last < 10:
            return False
        passed = np.flatnonzero((distance - self.ends - self.PAST) % self.length < distance - last)
        if holding or self.t - self.took < self.TAKEN:
            return False
        free = (self.t - self.gone > self.BACK) & (gaps[me] < self.REACH)
        return any(free[self.row == r].any() for r in passed)


def rival_ahead(location, front, rivals) -> tuple:
    """(near, side) of the nearest rival in front, as a player sees it: near 1 = touching, 0 = `MAX_DISTANCE`
    away or nobody; side -1 = left, 0 = straight ahead, 1 = right. Rivals behind are not reported."""
    location, front = np.asarray(location, np.float64), np.asarray(front, np.float64)
    nose = (front - location)[[0, 2]]
    nose = nose / max(np.linalg.norm(nose), 1e-8)
    best = (0.0, 0.0)
    for rival in rivals:
        gap = (np.asarray(rival, np.float64) - location)[[0, 2]]
        ahead, right, distance = float(gap @ nose), float(gap[0] * nose[1] - gap[1] * nose[0]), float(np.linalg.norm(gap))
        near = 1 - distance / MAX_DISTANCE
        if ahead > 0 and near > best[0]:
            best = (near, right / max(distance, 1e-8))
    return best
