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


class Logger:
    """TensorBoard scalars for PPO training."""

    def __init__(self, writer):
        self.writer = writer

    def log_episodes(self, episodes: list, step: int):
        if not episodes:
            return
        for key in ("return", "progress", "length"):
            self.writer.add_scalar(f"charts/episode_{key}", np.mean([e[key] for e in episodes]), step)
        self.writer.add_scalar("charts/finish_rate", np.mean([e["finished"] for e in episodes]), step)
        by_track = {}
        for e in episodes:
            by_track.setdefault(e.get("track", "unknown"), []).append(e)
        if len(by_track) > 1:
            for track, eps in by_track.items():
                self.writer.add_scalar(f"tracks/{track}/progress", np.mean([e["progress"] for e in eps]), step)
                self.writer.add_scalar(f"tracks/{track}/return", np.mean([e["return"] for e in eps]), step)
        reasons = {}
        for e in episodes:
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
        for reason, count in reasons.items():
            self.writer.add_scalar(f"episodes/reason_{reason.replace(' ', '_')}", count, step)

    def log_update(self, stats: dict, sps: float, step: int):
        for key, value in stats.items():
            self.writer.add_scalar(f"losses/{key}", value, step)
        self.writer.add_scalar("charts/sps", sps, step)

    def log_eval(self, episode: dict, step: int):
        self.writer.add_scalar("charts/eval_return", episode["return"], step)
        self.writer.add_scalar("charts/eval_progress", episode["progress"], step)


def make_env(env_id: int, quality: str = "hd", race_args: dict = None, max_steps: int = 4000,
             stick_episodes: int = 1):
    """Return a thunk that builds the full env stack (used by SubprocVecEnv workers).

    Stack: STKAgent -> STKEnv -> STKReward(max_steps) -> SkipFrame(2) -> StateObservation.
    """

    def _init():
        from src.env import SkipFrame, StateObservation, STKAgent, STKEnv, STKReward

        agent = STKAgent(STK.get_graphic_config(quality), race_args or {}, env_id, stick_episodes)
        env = STKReward(STKEnv(agent), max_steps=max_steps)
        env = SkipFrame(env, 2)
        return StateObservation(env)

    return _init
