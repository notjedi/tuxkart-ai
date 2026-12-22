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
