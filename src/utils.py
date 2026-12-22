"""The game's tracks, karts and settings, and the env factory."""
import argparse
from random import choice

import numpy as np
import pystk


class STK:

    TRACKS = [
        "abyss",
        "black_forest",
        "candela_city",
        "cocoa_temple",
        "cornfield_crossing",
        "fortmagma",
        "gran_paradiso_island",
        "hacienda",
        "lighthouse",
        "minigolf",
        "olivermath",
        "ravenbridge_mansion",
        "sandtrack",
        "scotland",
        "snowmountain",
        "snowtuxpeak",
        "stk_enterprise",
        "volcano_island",
        "xr591",
        "zengarden",
    ]

    HELD_OUT = ("xr591", "candela_city")  # hard tracks for evaluation only; train.py refuses them
    TRAIN_TRACKS = [t for t in TRACKS if t not in ("xr591", "candela_city")]

    KARTS = [
        "adiumy",
        "amanda",
        "beastie",
        "emule",
        "gavroche",
        "gnu",
        "hexley",
        "kiki",
        "konqi",
        "nolok",
        "pidgin",
        "puffy",
        "sara_the_racer",
        "sara_the_wizard",
        "suzanne",
        "tux",
        "wilber",
        "xue",
    ]

    GRAPHICS = {
        "hd": pystk.GraphicsConfig.hd,
        "sd": pystk.GraphicsConfig.sd,
        "ld": pystk.GraphicsConfig.ld,
        "none": pystk.GraphicsConfig.none,
    }

    WIDTH = 144
    HEIGHT = 96
    DEFAULT_QUALITY = "ld"  # locked by bench.py: same frames as sd, fastest (623 decisions/s, 8 envs)
    STEP_SIZE = 0.045

    @staticmethod
    def get_graphic_config(quality="hd", width=WIDTH, height=HEIGHT):
        config = STK.GRAPHICS[quality]()
        config.screen_width = width
        config.screen_height = height
        return config

    @staticmethod
    def get_race_config(
        track=None,
        kart=None,
        num_karts=5,
        laps=1,
        reverse=False,
        difficulty=1,
        ai_controlled=False,
    ):
        """Build a `pystk.RaceConfig`.

        `track` may be a list to draw from; None or "random" picks any track; `kart` None picks at random; `reverse` None picks at
        random, otherwise it is honoured.
        """
        if isinstance(track, (list, tuple)):
            track = track[0] if len(track) == 1 else choice(track)
        if track in (None, "random"):
            track = choice(STK.TRACKS)
        if kart is None:
            kart = choice(STK.KARTS)
        if reverse is None:
            reverse = bool(np.random.choice([True, False]))

        config = pystk.RaceConfig()
        config.difficulty = difficulty
        config.num_kart = num_karts
        config.reverse = bool(reverse)
        config.step_size = STK.STEP_SIZE
        config.track = track
        config.laps = laps
        config.players[0].team = 0
        config.players[0].kart = kart
        config.players[0].controller = (
            pystk.PlayerConfig.Controller.AI_CONTROL
            if ai_controlled
            else pystk.PlayerConfig.Controller.PLAYER_CONTROL
        )
        return config


def parse_reverse(value: str):
    """Command line value of --reverse: True, False, or None for random."""
    choices = {"true": True, "false": False, "random": None}
    if value.lower() not in choices:
        raise argparse.ArgumentTypeError("use true, false or random")
    return choices[value.lower()]


def make_env(env_id: int, quality: str = "hd", race_args: dict = None, max_steps: int = 4000,
             stick_episodes: int = 1, starts: dict = None, detail: int = 1):
    """Return a thunk that builds the full env stack (used by SubprocVecEnv workers).

    :param starts: share of episodes per kind of start (see `src.starts`); None = always the grid
    :param detail: render this many times larger, then average (see `picture`); use the encoder's `detail`

    Stack: STKAgent -> STKEnv -> STKReward(max_steps) -> SkipFrame(2) -> StateObservation.
    """

    def _init():
        from src.env import SkipFrame, StateObservation, STKAgent, STKEnv, STKReward

        agent = STKAgent(STK.get_graphic_config(quality, STK.WIDTH * detail, STK.HEIGHT * detail),
                         race_args or {}, env_id, stick_episodes, starts)
        env = STKReward(STKEnv(agent), max_steps=max_steps)
        env = SkipFrame(env, 2)
        return StateObservation(env)

    return _init
