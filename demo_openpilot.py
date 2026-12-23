"""Let comma.ai's openpilot, a driving model for real cars, steer the kart.

It was never trained on this game; see "Openpilot" in the README. It only steers:
speed is held at --speed. The kart is alone on the track.

    python demo_openpilot.py --track snowtuxpeak                  # live window
    python demo_openpilot.py --track snowtuxpeak --video out.mp4  # no window, writes a video

Green: the path openpilot plans. Red: where it thinks the road ends. White: lane lines it believes in.
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
import pystk

from src.features import PathDistance
from src.geometry import TrackGeometry
from src.openpilot import CAMERA_HEIGHT, DISTANCES, Openpilot, path_curvature
from src.utils import STK

FPS = 1 / STK.STEP_SIZE  # pictures per second of game time
WIDTH, HEIGHT = 1600, 900  # rendered this large because the narrow view zooms in
CANVAS = (1024, 832)
WARMUP_STEPS = 10
OFF_ROAD_SECONDS, STUCK_SECONDS = 6.75, 9.0  # the same rules as in training, src/env.py
MAX_SECONDS = 270.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="snowtuxpeak", choices=STK.TRACKS)
    p.add_argument("--model_path", type=Path, default=Path("models/openpilot.onnx"))
    p.add_argument("--speed", type=float, default=6.0, help="m/s to hold; a normal race is about 20")
    p.add_argument("--slow", type=int, default=3,
                   help="how many times slower openpilot sees the game: sharp bends then look more like a car's")
    p.add_argument("--look_ahead", type=float, default=5.0, help="metres ahead on openpilot's path to steer for")
    p.add_argument("--video", type=Path, default=None, help="write an mp4 here instead of opening a window")
    return p.parse_args(argv)


def rotate(quaternion, vector) -> np.ndarray:
    u, w = np.array(quaternion[:3]), quaternion[3]
    return vector + 2 * np.cross(u, np.cross(u, vector) + w * vector)


class View:
    """Where the camera and the kart are, and how to get from one to the other."""

    def __init__(self, player):
        kart, view = player.kart, np.array(player.camera.view).T
        lens = np.array(player.camera.projection)
        self.camera = np.array([[lens[0, 0] * WIDTH / 2, 0, WIDTH / 2],
                                [0, lens[1, 1] * HEIGHT / 2, HEIGHT / 2], [0, 0, 1.0]])
        world_to_camera = view[:3, :3].copy()
        position = -world_to_camera.T @ view[:3, 3]
        world_to_camera[1] *= -1  # the game's up is our down
        location = np.array(kart.location)
        forward = np.array(kart.front) - location
        forward /= np.linalg.norm(forward)
        right = np.cross(rotate(kart.rotation, np.array([0, 1.0, 0])), forward)
        right /= np.linalg.norm(right)
        axes = np.stack([right, -np.cross(forward, right), forward], 1)
        self.turn = world_to_camera @ axes
        side, down, ahead = (location - position) @ axes
        self.kart = np.array([ahead, side, down])

    def pixels(self, points: np.ndarray) -> np.ndarray:
        """(forward, right, down) points -> pixels in the game frame, without those too near or behind."""
        p = points[:, [1, 2, 0]] @ self.turn.T
        p = p[p[:, 2] > 1.5] @ self.camera.T
        return np.clip(p[:, :2] / p[:, 2:], -4000, 6000).astype(int)


def draw(rgb, view, answer, views, title) -> np.ndarray:
    """The race with openpilot's answers on it, and below it the two views openpilot gets."""
    race = rgb.copy()

    def line(points, colour, width):
        cv2.polylines(race, [view.pixels(points)], False, colour, width, cv2.LINE_AA)

    near = (DISTANCES > 3) & (DISTANCES < 70)
    for lane, prob in zip(answer["lanes"], answer["lane_probs"]):
        if prob > 0.2:
            line(np.column_stack([DISTANCES, lane])[near], (255, 255, 255), 3)
    for edge in answer["edges"]:
        line(np.column_stack([DISTANCES, edge])[near], (255, 60, 60), 3)
    path = answer["path"] + [0, 0, CAMERA_HEIGHT]
    line(path[path[:, 0] > 2], (80, 230, 80), 12)

    canvas = np.vstack([cv2.resize(race, (1024, 576), interpolation=cv2.INTER_AREA), np.hstack(views)])
    for text, at, size in ((title, (12, 28), 0.65), ("what openpilot sees: narrow", (12, 820), 0.5),
                           ("wide", (524, 820), 0.5)):
        cv2.putText(canvas, text, at, 0, size, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, text, at, 0, size, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def drive(args, show) -> str:
    """Drive one lap; `show(canvas)` gets each picture and returns False to stop. Returns how it ended."""
    model = Openpilot(args.model_path)
    pystk.init(STK.get_graphic_config("sd", WIDTH, HEIGHT))
    config = STK.get_race_config(track=args.track, kart="tux", num_karts=1)
    config.step_size = STK.STEP_SIZE / args.slow
    race = pystk.Race(config)
    race.start()
    state, track, action = pystk.WorldState(), pystk.Track(), pystk.Action()
    track.update()
    length = float(track.length)
    geometry = TrackGeometry(np.asarray(track.path_nodes), np.asarray(track.path_width))
    tracker = PathDistance(geometry, track.path_distance, length)

    # the track is only used here, to say how far it got and when it has left the road
    best, best_at, off_road, result = 0.0, 0, 0, "stopped"
    action.acceleration = 1.0
    try:
        for step in range(-WARMUP_STEPS, int(MAX_SECONDS / config.step_size)):
            race.step(action)
            state.update()
            player = state.players[0]
            kart = player.kart
            metres = float(tracker.update([kart.location])[0])
            if step < 0:
                continue
            if kart.finish_time > 0:
                result = f"finished in {kart.finish_time:.1f} s"
                break
            if metres > best + 1:
                best, best_at = metres, step
            off_road = 0 if geometry.query(kart.location, kart.front).on_track else off_road + 1
            if off_road * config.step_size > OFF_ROAD_SECONDS:
                result = "left the road"
                break
            if (step - best_at) * config.step_size > STUCK_SECONDS:
                result = "stuck"
                break

            view, speed = View(player), float(np.linalg.norm(kart.velocity))
            rgb = np.asarray(race.render_data[0].image)
            answer = model(rgb, view.camera, view.turn)
            curvature = path_curvature(answer["path"], view.kart, max(args.look_ahead, 0.5 * speed))
            wheels = np.arctan(curvature * kart.wheel_base) / max(kart.max_steer_angle, 1e-3)
            action.steer = float(np.clip(wheels, -1, 1))
            action.acceleration = float(speed < args.speed)
            action.brake = speed > args.speed + 2
            if step % args.slow == 0:
                title = (f"{args.track}  steering: openpilot  {speed * 3.6:.0f} km/h  "
                         f"steer {action.steer:+.2f}  {max(metres, 0) / length:.0%} of the lap")
                if not show(draw(rgb, view, answer, model.views, title)):
                    break
        else:
            result = "out of time"
    finally:
        race.stop()
        del race
        pystk.clean()
    return f"{args.track}: {result} after {best:.0f} m, {min(best / length, 1):.0%} of the lap"


def drive_into(args, pipe):
    """Game process for the window: pystk and raylib cannot share one."""
    def show(canvas):
        pipe.send_bytes(canvas.tobytes())
        return pipe.recv()

    try:
        pipe.send_bytes(drive(args, show).encode())
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass


def watch(args) -> str:
    import raylib as rl

    context = mp.get_context("spawn")
    pipe, child_pipe = context.Pipe()
    game = context.Process(target=drive_into, args=(args, child_pipe), daemon=True)
    game.start()
    child_pipe.close()  # so a crash in the game shows up here as EOFError
    rl.SetTraceLogLevel(rl.LOG_WARNING)
    rl.InitWindow(*CANVAS, f"openpilot: {args.track}".encode())
    rl.SetTargetFPS(round(FPS))
    image = rl.GenImageColor(*CANVAS, rl.BLACK)
    rl.ImageFormat(rl.ffi.addressof(image), rl.PIXELFORMAT_UNCOMPRESSED_R8G8B8)
    texture = rl.LoadTextureFromImage(image)
    rl.UnloadImage(image)
    try:
        while True:
            data = pipe.recv_bytes()
            if len(data) != CANVAS[0] * CANVAS[1] * 3:
                return data.decode()
            pipe.send(not rl.WindowShouldClose())
            rl.UpdateTexture(texture, rl.ffi.from_buffer(data))
            rl.BeginDrawing()
            rl.DrawTexture(texture, 0, 0, rl.WHITE)
            rl.EndDrawing()
    except EOFError:
        return "The game process stopped unexpectedly."
    finally:
        rl.UnloadTexture(texture)
        rl.CloseWindow()
        game.join(timeout=5)


def record(args) -> str:
    import imageio

    args.video.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.video, fps=FPS, macro_block_size=16) as writer:
        def show(canvas):
            writer.append_data(canvas)
            return True

        return drive(args, show)


def main(args):
    if not args.model_path.exists():
        raise SystemExit(f"{args.model_path} is missing: download it first, see 'Openpilot' in the README")
    print(record(args) if args.video else watch(args), flush=True)


if __name__ == "__main__":
    main(parse_args())
