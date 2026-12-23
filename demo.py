"""Watch a trained agent race, live, in colour, at game speed.

The game renders large and in colour. The policy still gets the frame it was trained on:
shrunk to 144x96, grey, with depth if its encoder reads it. Above the race: everything the model gets
(its frame, image features, race state). Below:
what it outputs (probability of each action, the one taken, and its value estimate).
On the race: a map of every kart (the model in red) and its sector times, colours as in play.py. The model
does not get the map.
Every sim step is shown, so the window runs at the game's real rate (1 / step_size ~ 22 fps).

Usage: .venv/bin/python demo.py --model_path runs/<run>/ppo-latest.pth [--track lighthouse]
"""
import argparse
import time
from pathlib import Path

import gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.checkpoint import load_agent
from src.device import resolve_device
from src.evaluate import make_colour_env
from src.features import SPEED_CHANGE_SCALE, SPEED_SCALE
from src.frame_stack import FrameStack
from src.minimap import TIMES, MapView, SectorTimes, draw_map, load_times, race_name, save_times
from src.utils import STK

POWERUPS = ["none", "bubblegum", "cake", "bowling", "zipper", "plunger", "switch", "swatter",
            "rubberball", "parachute", "anvil"]
ATTACHMENTS = ["none", "parachute", "anvil", "bomb", "swatter", "bubblegum"]
HEADS = [("drive", ["brake", "coast", "go"]), ("steer", ["left", "straight", "right"]),
         ("fire", ["off", "on"]), ("drift", ["off", "on"]), ("nitro", ["off", "on"]), ("rescue", ["off", "on"])]
TOP, BOTTOM, PAD = 236, 168, 12
MAP_SIZE = 150


def colour(rl, r, g, b, a=255):
    return rl.ffi.new("Color *", [r, g, b, a])[0]


class WithMap(gym.Wrapper):
    """Adds what the map shows to `info["map"]`."""

    sectors = None

    def reset(self):
        self._save()
        obs, agent = self.env.reset(), self.env.agent
        self.race = race_name(agent.config.track, agent.config.reverse, agent.config.difficulty)
        self.view = MapView(agent.track.path_nodes, agent.track.path_distance, agent.track_length, MAP_SIZE)
        self.sectors = SectorTimes(agent.track_length, agent.config.laps, agent._me(), load_times(TIMES, self.race, "model"))
        self.sectors.update(agent.distances, agent.state.time)
        return obs

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        agent, distances = self.env.agent, self.env.agent.distances.copy()
        if info["finish_time"] > 0:  # the game may call the finish a little before our line, and the lap ends here
            distances[self.sectors.me] = max(distances[self.sectors.me], info["race_length"])
        self.sectors.update(distances, agent.state.time)
        info["map"] = {
            "view": self.view, "where": [(k.location[0], k.location[2]) for k in agent.state.karts],
            "me": self.sectors.me, "ratings": list(self.sectors.ratings), "sector_time": self.sectors.latest,
        }
        return obs, reward, done, info

    def _save(self):
        if self.sectors:
            save_times(TIMES, self.race, self.sectors.saved(), "model")

    def close(self):
        self._save()
        self.env.close()


class MakeWithMap:
    def __init__(self, make):
        self.make = make

    def __call__(self):  # runs in the game's own process
        return WithMap(self.make())


class Window:
    """raylib window: model inputs on top, the race in colour in the middle, model outputs below."""

    def __init__(self, race_w, race_h, fps, title):
        import raylib as rl

        self.rl, self.frame_time, self.next_time = rl, 1.0 / fps, time.perf_counter()
        self.race_w, self.race_h = race_w, race_h
        self.width, self.height = race_w, TOP + race_h + BOTTOM
        rl.SetTraceLogLevel(rl.LOG_WARNING)
        rl.SetConfigFlags(rl.FLAG_MSAA_4X_HINT)  # smooth lines on the map
        rl.InitWindow(self.width, self.height, title.encode())
        self.race_tex = self._texture(race_w, race_h, rl.PIXELFORMAT_UNCOMPRESSED_R8G8B8)
        self.view_tex = [self._texture(STK.WIDTH, STK.HEIGHT, rl.PIXELFORMAT_UNCOMPRESSED_GRAYSCALE) for _ in range(2)]  # colour is not drawn
        self.bg, self.panel = colour(rl, 18, 18, 22), colour(rl, 30, 30, 36)
        self.text, self.dim = colour(rl, 230, 230, 235), colour(rl, 140, 140, 150)
        self.accent, self.bar = colour(rl, 90, 200, 120), colour(rl, 70, 110, 200)
        self.panel_data = self.map = None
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
        # grey, and depth if the encoder reads it: side by side, or one larger picture
        layers = d["view"]
        size = 1.5 if len(layers) == 1 else 1.0
        view_w = int(len(layers) * STK.WIDTH * size)
        self.text_at(f"what the model sees ({' + '.join(['grey', 'depth'][:len(layers)])}, 144x96)", x0, y, 12, self.dim)
        for i, (texture, layer) in enumerate(zip(self.view_tex, layers)):
            rl.UpdateTexture(texture, rl.ffi.from_buffer(np.ascontiguousarray(layer)))
            at = rl.ffi.new("Vector2 *", [x0 + i * STK.WIDTH, y + 16])[0]
            rl.DrawTextureEx(texture, at, 0.0, size, rl.WHITE)
        # image features: one row per stacked frame, oldest on top
        lx, ly = x0, y + 16 + 144 + 10
        self.text_at(f"image features ({d['latents'].shape[0]} frames x {d['latents'].shape[1]})", lx, ly, 12, self.dim)
        cell = view_w // d["latents"].shape[1]
        for r, row in enumerate(d["latents"]):
            for c, v in enumerate(row):
                t = float(np.clip(v / 3.0, -1, 1))
                col = colour(rl, int(128 + 127 * max(t, 0)), int(128 - 100 * abs(t)), int(128 + 127 * max(-t, 0)))
                rl.DrawRectangle(lx + c * cell, ly + 16 + r * 5, cell, 4, col)

        st = d["state"]
        x = x0 + view_w + 2 * PAD
        col_w = (self.width - x - PAD) // 2
        rows = [
            ("forward speed", st[18], -1.2, 1.2, f"{st[18] * SPEED_SCALE:+5.1f} m/s"),
            ("sideways speed", st[19], -0.5, 0.5, f"{st[19] * SPEED_SCALE:+5.1f} m/s"),
            ("speed change", st[20], -2, 2, f"{st[20] * SPEED_CHANGE_SCALE:+5.1f} m/s"),
            ("place", 1 - st[0], 0, 1, f"{int(round(st[0] * (d['num_karts'] - 1))) + 1} / {d['num_karts']}"),
        ]
        y = y0 + 24
        for i, (name, v, lo, hi, label) in enumerate(rows):
            cx, cy = x + (i % 2) * col_w, y + (i // 2) * 34
            self.text_at(name, cx, cy, 12, self.dim)
            self.text_at(label, cx + col_w - 84, cy, 12)
            self.hbar(cx, cy + 15, col_w - 12, 8, v, lo, hi)
        y += 2 * 34 + 4
        pu = int(np.argmax(st[1:12])) if st[1:12].max() > 0 else 0
        at = int(np.argmax(st[12:18])) if st[12:18].max() > 0 else 0
        self.text_at(f"powerup  {POWERUPS[pu]}", x, y, 12)  # pystk always reports a count of 0
        self.text_at(f"attachment  {ATTACHMENTS[at]}" + (f" {st[28] * 10:.0f} s" if at else ""), x + col_w, y, 12)
        prev = np.rint(st[21:27] + np.array([1, 1, 0, 0, 0, 0])).astype(int)
        parts = [f"{name} {labels[v]}" for (name, labels), v in zip(HEADS, prev)]
        rival = f"{40 * (1 - st[33]):.0f} m, {'left' if st[34] < -0.1 else 'right' if st[34] > 0.1 else 'ahead'}" if st[33] > 0 else "-"
        self.text_at(f"rival  {rival}", x, y + 18, 12)
        self.text_at(f"drift  {st[31] * 3:.1f} s", x + col_w, y + 18, 12)
        flags = [name for name, on in (("shield", st[29] > 0), ("in the air", st[30] > 0), ("being rescued", st[32] > 0)) if on]
        self.text_at("  ".join(flags), x + col_w * 3 // 2, y + 18, 12)
        self.text_at("previous action", x, y + 40, 12, self.dim)
        self.text_at("  ".join(parts), x, y + 56, 12, self.dim)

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
        if self.map:
            draw_map(self.map["view"], self.map, self.width - PAD, TOP + PAD)
        if self.status:
            self.text_at(self.status, PAD, TOP + self.race_h - 26, 20)
        rl.EndDrawing()

    def close(self):
        self.rl.UnloadTexture(self.race_tex)
        for texture in self.view_tex:
            self.rl.UnloadTexture(texture)
        self.rl.CloseWindow()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model_path", type=Path, required=True)
    p.add_argument("--encoder_path", type=Path, default=None,
                   help="default: the encoder the policy was trained with")
    p.add_argument("--track", type=str, choices=STK.TRACKS, default="lighthouse")
    p.add_argument("--num_karts", type=int, default=5)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--scale", type=int, default=5, help="window size as a multiple of 144x96")
    p.add_argument("--fps", type=float, default=1 / STK.STEP_SIZE, help="default: game speed")
    return p.parse_args(argv)


def main(args):
    ckpt, encoder, model = load_agent(args.model_path, args.encoder_path, resolve_device("auto"))
    num_frames = ckpt["config"]["num_frames"]

    race_args = {"track": args.track, "kart": "tux", "reverse": False, "num_karts": args.num_karts}
    venv = SubprocVecEnv([MakeWithMap(make_colour_env(race_args, args.scale, 4000))], start_method="spawn")
    window = Window(STK.WIDTH * args.scale, STK.HEIGHT * args.scale, args.fps, f"tuxkart-ai: {args.track}")
    try:
        with torch.no_grad():
            for episode in range(args.episodes):
                obs = venv.reset()
                stack = FrameStack(1, num_frames, encoder.zdim)
                stack.reset_all(encoder.encode(obs["image"]))
                memory = model.initial_state(1)
                window.status = f"lap {episode + 1}/{args.episodes}"
                while not window.closed():
                    policy_obs = np.concatenate([stack.get(), obs["state"].astype(np.float32)], axis=1)
                    policy_obs = torch.from_numpy(policy_obs)
                    dist, _ = model.evaluate(policy_obs[None], memory, torch.zeros(1, 1, dtype=torch.bool))
                    actions, _, value, memory = model.act(policy_obs, memory, deterministic=True)
                    actions = actions.numpy()
                    panel = {
                        "view": obs["image"][0, :min(encoder.inputs, 2)], "state": obs["state"][0],
                        "latents": stack.get().reshape(num_frames, encoder.zdim),
                        "num_karts": args.num_karts, "value": float(value[0]),
                        "probs": [h.probs[0, 0].numpy() for h in dist.dist], "action": actions[0],
                    }
                    obs, rewards, dones, infos = venv.step(actions)
                    panel["reward"] = float(rewards[0])
                    window.panel_data, window.map = panel, infos[0]["map"]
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
