"""Where training episodes start: full races, and short practice drives at the things that are hard to learn.

Runs inside the game worker processes: numpy only, no torch.
"""
import numpy as np
import pystk

STARTS = {"grid": 0.15, "bend": 0.30, "item": 0.25, "lost": 0.20, "bomb": 0.10}  # share of episodes; fixed on purpose
# share of races on difficulty 0, 1 and 2 until that part of the training is over; fixed on purpose
DIFFICULTY = ((0.25, (0.25, 0.50, 0.25)), (0.50, (0.0, 0.50, 0.50)), (1.0, (0.0, 0.20, 0.80)))
BOMB, NO_ATTACHMENT = int(pystk.Attachment.Type.BOMB), int(pystk.Attachment.Type.NOTHING)


def difficulty_shares(done: float) -> tuple:
    """Shares of `DIFFICULTY` once this share of the training is done."""
    return next((shares for until, shares in DIFFICULTY if done < until), DIFFICULTY[-1][1])


def bends(agent) -> list:
    """Metres along the track of every point where the road turns by more than 30 degrees within 25 m."""
    out = []
    for distance in np.arange(0, agent.track_length, 5.0):
        (_, a), (_, b) = agent._spot(distance, 0), agent._spot(distance + 25, 0)
        if abs(np.arctan2(a[2] * b[0] - a[0] * b[2], a[0] * b[0] + a[2] * b[2])) > np.pi / 6:
            out.append(float(distance))
    return out


def find_places(agent) -> dict:
    """What there is to practise on this track. Call with a race running."""
    found = agent.find_items()
    return {"item": [found[k] for k in ("box", "nitro", "banana") if found[k]], "bend": bends(agent),
            "bomb": [i for i in agent.state.items if i.type == pystk.Item.Type.BANANA][:1], "lost": [0.0]}


def choose(shares: dict, places: dict, rng=np.random) -> str:
    """Kind of the next start. Kinds this track has no place for are left out."""
    kinds = [k for k, share in shares.items() if share > 0 and (k == "grid" or places.get(k))]
    if not kinds:
        return "grid"
    p = np.array([shares[k] for k in kinds], np.float64)
    return str(rng.choice(kinds, p=p / p.sum()))


def go(agent, kind: str, places: dict, rng=np.random) -> str:
    """Move the karts to a start of that kind. Returns the kind: "item" if no bomb was to be had."""
    if kind == "bomb" and not _get_bomb(agent, rng):
        kind = "item" if places["item"] else "lost"
    if kind == "bend":
        # a moved kart starts at about 4 m/s and passes 10 (enough to drift) after 6 m, 16 after 25 m
        _spread(agent, rng, rng.choice(places["bend"]) - rng.uniform(20, 45), rng.uniform(-0.7, 0.7))
    elif kind == "lost":  # beside the road, or on it but turned away
        beside = rng.uniform() < 0.6
        side = rng.choice([-1, 1]) * rng.uniform(1.0, 2.2) if beside else rng.uniform(-0.9, 0.9)
        turn = rng.uniform(-1.0, 1.0) if beside else rng.uniform(1.6, 4.7)
        _spread(agent, rng, rng.uniform(0, agent.track_length), side, turn)
    elif kind == "bomb":  # a rival just ahead to pass it to
        me, rivals = _karts(agent, rng)
        at = rng.uniform(0, agent.track_length)
        agent._place(me, at, rng.uniform(-0.4, 0.4))
        for i, rival in enumerate(rivals):
            gap = rng.uniform(4, 9) if i == 0 else rng.choice([-1, 1]) * rng.uniform(8, 25)
            agent._place(rival, at + gap, rng.uniform(-0.6, 0.6))
    elif kind == "item":  # two rivals just past it, the others behind
        kinds = places["item"]
        spots = kinds[rng.randint(len(kinds))]
        pick, side = spots[rng.randint(len(spots))]
        mine = pick - rng.uniform(5, 18)
        me, rivals = _karts(agent, rng)
        agent._place(me, mine, float(np.clip(side + rng.normal(0, 0.35), -0.95, 0.95)))
        gaps = [pick + rng.uniform(3, 9), pick + rng.uniform(13, 24), mine - rng.uniform(7, 11)]
        for i, rival in enumerate(rivals):
            agent._place(rival, gaps[i] if i < 3 else mine - 8.0 * i, rng.uniform(-0.8, 0.8))
    return kind


def _karts(agent, rng) -> tuple:
    me = agent.state.players[0].kart.id
    return me, [int(i) for i in rng.permutation([k.id for k in agent.state.karts if k.id != me])]


def _spread(agent, rng, distance: float, side: float, turn: float = 0.0):
    """This kart there, the rivals around it."""
    me, rivals = _karts(agent, rng)
    agent._place(me, distance, side, turn)
    for rival in rivals:
        agent._place(rival, distance + rng.choice([-1, 1]) * rng.uniform(6, 30), rng.uniform(-0.8, 0.8))


def _get_bomb(agent, rng, races: int = 8) -> bool:
    """Drop the kart on bananas until one hands it a bomb (about every third does; a restart brings them back)."""
    race, state, me = agent.race, agent.state, agent.state.players[0].kart.id
    held = lambda: int(state.players[0].kart.attachment.type)
    for _ in range(races):
        race.restart()
        for _ in range(rng.randint(3, 25)):  # a restarted race repeats its luck: change the moment
            race.step(agent.action)
        state.update()
        bananas = [np.array(i.location, np.float64) for i in state.items if i.type == pystk.Item.Type.BANANA]
        for i in rng.permutation(len(bananas))[:10]:
            where = bananas[i] + [0, 0.3, 0]
            state.set_kart_location(me, where.tolist(), [0.0, 0.0, 0.0, 1.0], 5.0)
            for _ in range(5):
                race.step(agent.action)
                state.update()
                if held() != NO_ATTACHMENT:
                    break
            if held() == BOMB:
                return True
            if held() != NO_ATTACHMENT:
                break  # a parachute or an anvil: start over
    return False
