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

        `track` None or "random" and `kart` None pick at random; `reverse` None picks at
        random, otherwise it is honoured.
        """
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
    def __init__(self, writer):
        self.writer = writer
        self.rollout_step = 0
        self.train_step = 0
        self.eval_step = 0
        self.vae_train_step = 0
        self.vae_eval_step = 0
        self.rollout_global_step = 0

    def log_rollout_step(self, reward, value):
        self.writer.add_scalar("rollout_step/reward", reward, self.rollout_step)
        self.writer.add_scalar("rollout_step/value", value, self.rollout_step)
        self.rollout_step += 1

    def log_rollout(
        self,
        tot_steps,
        avg_rewards,
        avg_returns,
        avg_advantage,
        avg_val,
        residual_var,
    ):
        self.writer.add_scalar("rollout/tot_steps", tot_steps, self.rollout_global_step)
        self.writer.add_scalar(
            "rollout/avg_returns", avg_returns, self.rollout_global_step
        )
        self.writer.add_scalar(
            "rollout/avg_rewards", avg_rewards, self.rollout_global_step
        )
        self.writer.add_scalar(
            "rollout/avg_advantage", avg_advantage, self.rollout_global_step
        )
        self.writer.add_scalar("rollout/avg_val", avg_val, self.rollout_global_step)
        self.writer.add_scalar(
            "train/residual_var", residual_var, self.rollout_global_step
        )
        self.rollout_global_step += 1

    def log_train(self, actor_loss, critic_loss, entropy_loss, loss, kl_div):
        self.writer.add_scalar("train/entropy_loss", entropy_loss, self.train_step)
        self.writer.add_scalar("train/policy_loss", actor_loss, self.train_step)
        self.writer.add_scalar("train/value_loss", critic_loss, self.train_step)
        self.writer.add_scalar("train/loss", loss, self.train_step)
        self.writer.add_scalar("train/kl_div", kl_div, self.train_step)
        self.train_step += 1

    def log_eval(self, reward, value, tot_reward, image):
        self.writer.add_scalar("eval/rewards", reward, self.eval_step)
        self.writer.add_scalar("eval/value", value, self.eval_step)
        self.writer.add_scalar("eval/total_rewards", tot_reward, self.eval_step)
        self.writer.add_image("eval/image", image, self.eval_step, dataformats="HWC")
        self.eval_step += 1

    def log_vae_train(self, recon_loss, kl_loss, tot_loss, beta):
        self.writer.add_scalar("train_vae/loss", recon_loss, self.vae_train_step)
        self.writer.add_scalar("train_vae/kl_loss", kl_loss, self.vae_train_step)
        self.writer.add_scalar("train_vae/tot_loss", tot_loss, self.vae_train_step)
        self.writer.add_scalar("train_vae/beta", beta, self.vae_train_step)
        self.vae_train_step += 1

    def log_vae_eval(self, recon_loss, kl_loss, tot_loss, images, recon_images, beta):
        self.writer.add_scalar("eval_vae/loss", recon_loss, self.vae_eval_step)
        self.writer.add_scalar("eval_vae/kl_loss", kl_loss, self.vae_eval_step)
        self.writer.add_scalar("eval_vae/tot_loss", tot_loss, self.vae_eval_step)
        self.writer.add_scalar("eval_vae/beta", beta, self.vae_eval_step)
        self.writer.add_images(
            "eval_vae/images", images, self.vae_eval_step, dataformats="NCHW"
        )
        self.writer.add_images(
            "eval_vae/recon_images",
            recon_images,
            self.vae_eval_step,
            dataformats="NCHW",
        )
        self.vae_eval_step += 1


def make_env(env_id: int, quality: str = "hd", race_args: dict = None, max_steps: int = 4000):
    """Return a thunk that builds the full env stack (used by SubprocVecEnv workers).

    Stack: STKAgent -> STKEnv -> STKReward(max_steps) -> SkipFrame(2) -> StateObservation.
    """

    def _init():
        from src.env import SkipFrame, StateObservation, STKAgent, STKEnv, STKReward

        agent = STKAgent(STK.get_graphic_config(quality), race_args or {}, env_id)
        env = STKReward(STKEnv(agent), max_steps=max_steps)
        env = SkipFrame(env, 2)
        return StateObservation(env)

    return _init


def get_encoder():
    # encodes for channel-last layout
    import numpy as np

    num_infos = 4

    def encode(infos):
        encoded_infos = np.zeros((len(infos), num_infos), dtype=np.float32)

        for i, info in enumerate(infos):
            if not info:
                continue
            encoded_infos[i, 0] = info["nitro"]
            encoded_infos[i, 1] = info["position"]
            encoded_infos[i, 2] = info["powerup"].value  # val of NOTHING = 0
            encoded_infos[i, 3] = info["attachment"].value  # val of NOTHING = 9
        return encoded_infos

    return encode


def action_to_dict(action):
    # {acceleration, brake, steer, fire, drift, nitro, rescue}
    # action_space = [2, 2, 3, 2, 2, 2, 2]
    action_dict = {}
    action_dict["acceleration"] = action[0]
    action_dict["brake"] = bool(action[1])
    action_dict["steer"] = action[2] - 1
    action_dict["fire "] = bool(action[3])
    action_dict["drift"] = bool(action[4])
    action_dict["nitro"] = bool(action[5])
    # action_dict["rescue"] = bool(action[6])
    return action_dict


def calc_params(model):
    import numpy as np

    return sum([np.prod(param.shape) for param in model.parameters()])
