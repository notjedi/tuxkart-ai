"""Watch a trained V1 agent race, live, in colour, at game speed.

The game renders large and in colour. The policy still gets the frame it was trained on:
shrunk to 144x96 and turned grey. Above the race: everything the model gets (its grey frame, VAE latents, race state). Below:
what it outputs (probability of each action, the one taken, and its value estimate).
Every sim step is shown, so the window runs at the game's real rate (1 / step_size ~ 22 fps).

Usage: .venv/bin/python demo.py [--model_path models/tracks16/ppo-latest.pth] [--track lighthouse]
"""
import argparse
import time
from pathlib import Path

import gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.device import load_checkpoint, resolve_device
from src.env import SkipFrame, StateObservation, STKAgent, STKEnv, STKReward
from src.features import STATE_DIM, to_gray
from src.frame_stack import FrameStack
from src.model import ActorCritic
from src.rollout import ObsEncoder
from src.utils import STK
from train import check_vae_match, load_vae

ROOT = Path(__file__).absolute().parent


class ColourAgent(STKAgent):
    """Renders `scale` times larger in colour; hands the policy the usual small grey frame."""

    def __init__(self, graphics, race_args, env_id=0, scale=4):
        super().__init__(graphics, race_args, env_id)
        self.scale = scale
        self.frame_shape = (STK.HEIGHT, STK.WIDTH)
        self.image = np.zeros(self.frame_shape, np.uint8)
        self.frames = []

    def _advance(self, action=None):
        if self.ai_controlled:
            self.race.step()
        else:
            if action is not None:
                self._set_action(action)
            self.race.step(self.action)
        self.state.update()
        rgb = np.asarray(self.race.render_data[0].image)
        s, h, w = self.scale, STK.HEIGHT, STK.WIDTH
        small = rgb.reshape(h, s, w, s, 3).mean(axis=(1, 3))
        self.image = to_gray(np.rint(small).astype(np.uint8))
        self.frames.append(rgb.copy())


class CollectFrames(gym.Wrapper):
    """Hands every colour frame rendered since the last step to the caller via info."""

    def __init__(self, env, agent):
        super().__init__(env)
        self.agent = agent

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        info["frames"], self.agent.frames = self.agent.frames, []
        return obs, reward, done, info


def make_demo_env(race_args, scale, max_steps):
    def _init():
        graphics = STK.get_graphic_config("ld", STK.WIDTH * scale, STK.HEIGHT * scale)
        agent = ColourAgent(graphics, race_args, 0, scale)
        env = StateObservation(SkipFrame(STKReward(STKEnv(agent), max_steps=max_steps), 2))
        return CollectFrames(env, agent)

    return _init


POWERUPS = ["none", "bubblegum", "cake", "bowling", "zipper", "plunger", "switch", "swatter",
            "rubberball", "parachute", "anvil"]
ATTACHMENTS = ["none", "parachute", "anvil", "bomb", "swatter", "bubblegum"]
HEADS = [("accelerate", ["off", "on"]), ("brake", ["off", "on"]), ("steer", ["left", "straight", "right"]),
         ("fire", ["off", "on"]), ("drift", ["off", "on"]), ("nitro", ["off", "on"])]
TOP, BOTTOM, PAD = 236, 168, 12


def colour(rl, r, g, b, a=255):
    return rl.ffi.new("Color *", [r, g, b, a])[0]


class Window:
    """raylib window: model inputs on top, the race in colour in the middle, model outputs below."""

    def __init__(self, race_w, race_h, fps, title):
        import raylib as rl

        self.rl, self.frame_time, self.next_time = rl, 1.0 / fps, time.perf_counter()
        self.race_w, self.race_h = race_w, race_h
        self.width, self.height = race_w, TOP + race_h + BOTTOM
        rl.SetTraceLogLevel(rl.LOG_WARNING)
        rl.InitWindow(self.width, self.height, title.encode())
        self.race_tex = self._texture(race_w, race_h, rl.PIXELFORMAT_UNCOMPRESSED_R8G8B8)
        self.view_tex = self._texture(STK.WIDTH, STK.HEIGHT, rl.PIXELFORMAT_UNCOMPRESSED_GRAYSCALE)
        self.bg, self.panel = colour(rl, 18, 18, 22), colour(rl, 30, 30, 36)
        self.text, self.dim = colour(rl, 230, 230, 235), colour(rl, 140, 140, 150)
        self.accent, self.bar = colour(rl, 90, 200, 120), colour(rl, 70, 110, 200)
        self.panel_data = None
        self.status = ""

    def _texture(self, w, h, fmt):
        rl = self.rl
        image = rl.GenImageColor(w, h, rl.BLACK)
        rl.ImageFormat(rl.ffi.addressof(image), fmt)
        texture = rl.LoadTextureFromImage(image)
        rl.UnloadImage(image)
        return texture

    def closed(self):
        return bool(self.rl.WindowShouldClose())

    def text_at(self, msg, x, y, size=14, c=None):
        self.rl.DrawText(msg.encode(), x, y, size, c or self.text)

    def hbar(self, x, y, w, h, value, lo=0.0, hi=1.0, c=None):
        """Bar for value in [lo, hi]; bars around zero grow left or right from the middle."""
        rl = self.rl
        rl.DrawRectangle(x, y, w, h, self.panel)
        v = float(np.clip(value, lo, hi))
        if lo < 0:
            mid = x + w // 2
            span = int(abs(v) / max(abs(lo), hi) * (w // 2))
            rl.DrawRectangle(mid if v >= 0 else mid - span, y, span, h, c or self.bar)
            rl.DrawRectangle(mid, y, 1, h, self.dim)
        else:
            rl.DrawRectangle(x, y, int((v - lo) / (hi - lo) * w), h, c or self.bar)

    def draw_inputs(self, d):
        rl = self.rl
        x0, y0 = PAD, PAD
        self.text_at("MODEL INPUTS", x0, y0, 16, self.dim)
        y = y0 + 24
        self.text_at("frame the model sees (144x96 grey)", x0, y, 12, self.dim)
        rl.UpdateTexture(self.view_tex, rl.ffi.from_buffer(np.ascontiguousarray(d["view"])))
        rl.DrawTextureEx(self.view_tex, rl.ffi.new("Vector2 *", [x0, y + 16])[0], 0.0, 1.5, rl.WHITE)
        # VAE latents: one row per stacked frame, oldest on top
        lx, ly = x0, y + 16 + 144 + 10
        self.text_at(f"VAE latents ({d['latents'].shape[0]} frames x {d['latents'].shape[1]})", lx, ly, 12, self.dim)
        cell = 216 // d["latents"].shape[1]
        for r, row in enumerate(d["latents"]):
            for c, v in enumerate(row):
                t = float(np.clip(v / 3.0, -1, 1))
                col = colour(rl, int(128 + 127 * max(t, 0)), int(128 - 100 * abs(t)), int(128 + 127 * max(-t, 0)))
                rl.DrawRectangle(lx + c * cell, ly + 16 + r * 5, cell, 4, col)

        st = d["state"]
        x = x0 + 216 + 2 * PAD
        col_w = (self.width - x - PAD) // 2
        rows = [
            ("speed", st[19], 0, 1.2, f"{st[19] * 30:5.1f} m/s"),
            ("progress", st[24], 0, 1, f"{st[24] * 100:5.1f} %"),
            ("place", 1 - st[1], 0, 1, f"{int(round(st[1] * (d['num_karts'] - 1))) + 1} / {d['num_karts']}"),
            ("nitro", st[0], 0, 1, f"{st[0]:.2f}"),
            ("track offset", st[22], -2, 2, f"{st[22]:+.2f}"),
            ("on track", st[23], 0, 1, "yes" if st[23] > 0.5 else "NO"),
            ("heading sin", st[20], -1, 1, f"{st[20]:+.2f}"),
            ("heading cos", st[21], -1, 1, f"{st[21]:+.2f}"),
        ]
        y = y0 + 24
        for i, (name, v, lo, hi, label) in enumerate(rows):
            cx, cy = x + (i % 2) * col_w, y + (i // 2) * 34
            self.text_at(name, cx, cy, 12, self.dim)
            self.text_at(label, cx + col_w - 84, cy, 12)
            self.hbar(cx, cy + 15, col_w - 12, 8, v, lo, hi)
        y += 4 * 34 + 4
        pu = int(np.argmax(st[2:13])) if st[2:13].max() > 0 else 0
        at = int(np.argmax(st[13:19])) if st[13:19].max() > 0 else 0
        self.text_at(f"powerup  {POWERUPS[pu]}", x, y, 12)
        self.text_at(f"attachment  {ATTACHMENTS[at]}", x + col_w, y, 12)
        prev = st[25:31] * np.array([1, 1, 2, 1, 1, 1])
        names = ["acc", "brk", "steer", "fire", "drift", "nitro"]
        steer = {0: "L", 1: "S", 2: "R"}
        parts = [f"{n} {steer[int(round(v))] if n == 'steer' else int(round(v))}" for n, v in zip(names, prev)]
        self.text_at("previous action  " + "  ".join(parts), x, y + 22, 12, self.dim)

    def draw_outputs(self, d):
        y0 = TOP + self.race_h + PAD
        self.text_at("MODEL OUTPUTS", PAD, y0, 16, self.dim)
        self.text_at(f"value V(s) {d['value']:7.1f}", self.width - 330, y0 + 2, 14)
        self.text_at(f"step reward {d['reward']:+6.2f}", self.width - 170, y0 + 2, 14)
        col_w = (self.width - 2 * PAD) // len(HEADS)
        for i, ((name, labels), probs) in enumerate(zip(HEADS, d["probs"])):
            x, y = PAD + i * col_w, y0 + 28
            chosen = int(d["action"][i])
            self.text_at(name, x, y, 14)
            for j, (label, pr) in enumerate(zip(labels, probs)):
                yy = y + 22 + j * 34
                c = self.accent if j == chosen else self.bar
                self.text_at(f"{label}", x, yy, 12, self.text if j == chosen else self.dim)
                self.text_at(f"{pr * 100:3.0f}%", x + col_w - 52, yy, 12, self.text if j == chosen else self.dim)
                self.hbar(x, yy + 15, col_w - 16, 9, pr, 0, 1, c)

    def show(self, rgb):
        rl = self.rl
        rl.UpdateTexture(self.race_tex, rl.ffi.from_buffer(np.ascontiguousarray(rgb)))
        delay = self.next_time - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self.next_time = max(self.next_time + self.frame_time, time.perf_counter() - self.frame_time)
        rl.BeginDrawing()
        rl.ClearBackground(self.bg)
        rl.DrawTexture(self.race_tex, 0, TOP, rl.WHITE)
        if self.panel_data is not None:
            self.draw_inputs(self.panel_data)
            self.draw_outputs(self.panel_data)
        if self.status:
            self.text_at(self.status, PAD, TOP + self.race_h - 26, 20)
        rl.EndDrawing()

    def close(self):
        self.rl.UnloadTexture(self.race_tex)
        self.rl.UnloadTexture(self.view_tex)
        self.rl.CloseWindow()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model_path", type=Path, default=ROOT / "models" / "tracks16" / "ppo-latest.pth")
    p.add_argument("--vae_path", type=Path, default=ROOT / "models" / "vae-best.pth")
    p.add_argument("--track", type=str, choices=STK.TRACKS, default="lighthouse")
    p.add_argument("--num_karts", type=int, default=5)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--scale", type=int, default=5, help="window size as a multiple of 144x96")
    p.add_argument("--fps", type=float, default=1 / STK.STEP_SIZE, help="default: game speed")
    return p.parse_args(argv)


def main(args):
    vae_device = resolve_device("auto")
    encoder = ObsEncoder(load_vae(args.vae_path, vae_device), vae_device)
    ckpt = load_checkpoint(args.model_path, torch.device("cpu"))
    check_vae_match(ckpt, args.vae_path)
    num_frames = ckpt["config"]["num_frames"]
    model = ActorCritic(num_frames * encoder.zdim + STATE_DIM)
    model.load_state_dict(ckpt["model"])
    model.eval()

    race_args = {"track": args.track, "kart": "tux", "reverse": False, "num_karts": args.num_karts}
    venv = SubprocVecEnv([make_demo_env(race_args, args.scale, 4000)], start_method="spawn")
    window = Window(STK.WIDTH * args.scale, STK.HEIGHT * args.scale, args.fps, f"tuxkart-ai: {args.track}")
    try:
        with torch.no_grad():
            for episode in range(args.episodes):
                obs = venv.reset()
                stack = FrameStack(1, num_frames, encoder.zdim)
                stack.reset_all(encoder.encode(obs["image"]))
                window.status = f"lap {episode + 1}/{args.episodes}"
                while not window.closed():
                    policy_obs = np.concatenate([stack.get(), obs["state"].astype(np.float32)], axis=1)
                    dist, value = model(torch.from_numpy(policy_obs))
                    actions = dist.mode().numpy()
                    panel = {
                        "view": obs["image"][0], "state": obs["state"][0],
                        "latents": stack.get().reshape(num_frames, encoder.zdim),
                        "num_karts": args.num_karts, "value": float(value[0]),
                        "probs": [h.probs[0].numpy() for h in dist.dist], "action": actions[0],
                    }
                    obs, rewards, dones, infos = venv.step(actions)
                    panel["reward"] = float(rewards[0])
                    window.panel_data = panel
                    for frame in infos[0]["frames"]:
                        window.show(frame)
                    if dones[0]:
                        info = infos[0]
                        print(f"lap {episode + 1}: finished {info['finish_time'] > 0}  "
                              f"time {info['finish_time']:.1f}s  place {info['position']}  "
                              f"end {info.get('early_end_reason') or 'finished'}", flush=True)
                        break
                    stack.push(encoder.encode(obs["image"]))
                if window.closed():
                    break
    finally:
        window.close()
        venv.close()


if __name__ == "__main__":
    main(parse_args())
