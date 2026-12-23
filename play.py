"""Drive a kart yourself with the keyboard.

    python play.py                       # lighthouse, 4 AI rivals, 1 lap
    python play.py --track hacienda --laps 3 --karts 8 --difficulty 2

WASD or arrows: drive.  Space: fire.  Shift: drift.  N: nitro.  B: rescue (put back on the track).
R: restart.  M: map on or off.  Esc: quit.

The map shows every kart (you in red, rivals in blue) and your latest time in each tenth of the track, as in F1:
purple is the fastest anyone has driven it, green your own fastest, yellow slower. Times are kept
per track, direction and difficulty in runs/play-sectors.json.

The game runs in its own process: two OpenGL windows in one process crash.
"""
import argparse
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import pystk
import raylib as rl

from src.features import PathDistance
from src.geometry import TrackGeometry
from src.minimap import BEST, RECORD, SLOWER, MapView, SectorTimes, load_times, save_times
from src.utils import STK

FPS = 40  # hd manages ~50 on an M1 Pro; a target it cannot reach plays in slow motion
MAP_SIZE = 170  # pixels, the longer side
TIMES = Path(__file__).parent / "runs" / "play-sectors.json"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="lighthouse", choices=STK.TRACKS)
    p.add_argument("--kart", default="tux", choices=STK.KARTS)
    p.add_argument("--karts", type=int, default=5, help="karts in the race, you included")
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--difficulty", type=int, default=1, choices=(0, 1, 2), help="AI skill")
    p.add_argument("--reverse", action="store_true", help="drive the track backwards")
    p.add_argument("--quality", default="hd", choices=("hd", "sd", "ld"))
    p.add_argument("--fps", type=int, default=FPS, help="lower it if the race feels like slow motion")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p.parse_args()


def read_keys() -> dict:
    def down(*keys):
        return any(rl.IsKeyDown(k) for k in keys)

    return {
        "acceleration": float(down(rl.KEY_UP, rl.KEY_W)),
        "brake": down(rl.KEY_DOWN, rl.KEY_S),  # also reverses from a standstill
        "steer": float(down(rl.KEY_RIGHT, rl.KEY_D)) - float(down(rl.KEY_LEFT, rl.KEY_A)),
        "fire": down(rl.KEY_SPACE),
        "drift": down(rl.KEY_LEFT_SHIFT, rl.KEY_RIGHT_SHIFT),
        "nitro": down(rl.KEY_N),
        "rescue": down(rl.KEY_B),
    }


def run_game(args, pipe, memory_name):
    """Game process: gets keys (or "restart", or None to stop), writes the frame, sends back the race facts."""
    memory = SharedMemory(memory_name)
    frame = np.ndarray((args.height, args.width, 3), np.uint8, memory.buf)
    pystk.init(STK.get_graphic_config(args.quality, args.width, args.height))
    config = STK.get_race_config(args.track, args.kart, args.karts, args.laps, args.reverse, args.difficulty)
    config.step_size = 1 / args.fps
    race = pystk.Race(config)
    race.start()
    state, track, action = pystk.WorldState(), pystk.Track(), pystk.Action()
    track.update()
    length = float(track.length)
    geometry = TrackGeometry(np.asarray(track.path_nodes), np.asarray(track.path_width))
    path_ends = np.asarray(track.path_distance, np.float64).reshape(-1, 2)
    tracker = PathDistance(geometry, path_ends, length)
    race_name = f"{args.track} {'reversed' if args.reverse else 'forward'} difficulty {args.difficulty}"
    sectors, clock = None, 0.0
    pipe.send(MapView(track.path_nodes, path_ends, length, MAP_SIZE))
    try:
        while (keys := pipe.recv()) is not None:
            if keys == "restart":
                race.restart()
                tracker, keys = PathDistance(geometry, path_ends, length), {}
                if sectors:
                    save_times(TIMES, race_name, sectors.saved())
                    sectors.restart()
            for name, value in keys.items():
                setattr(action, name, value)
            race.step(action)
            state.update()
            frame[:] = np.asarray(race.render_data[0].image)
            karts, me = state.karts, state.players[0].kart
            distances = tracker.update([k.location for k in karts])
            my_index = [k.id for k in karts].index(me.id)
            mine = distances[my_index]
            sectors = sectors or SectorTimes(length, args.laps, my_index, load_times(TIMES, race_name))
            clock += config.step_size
            sectors.update(distances, clock)
            pipe.send({
                "place": 1 + int((distances > mine).sum()), "karts": len(karts),
                "lap": min(max(int(mine // length), 0) + 1, args.laps),
                "speed": float(np.linalg.norm(me.velocity)), "item": me.powerup.type.name.lower(),
                "finish_time": float(me.finish_time),
                "where": [(k.location[0], k.location[2]) for k in karts], "me": my_index,
                "ratings": sectors.ratings, "sector_time": sectors.latest,
            })
    except (EOFError, KeyboardInterrupt):
        pass
    if sectors:
        save_times(TIMES, race_name, sectors.saved())
    race.stop()
    del race
    pystk.clean()
    del frame
    memory.close()


def draw_map(view, info, right: int, top: int):
    def colour(r, g, b, a=255):
        return rl.ffi.new("Color *", [r, g, b, a])[0]

    def at(point):
        return rl.ffi.new("Vector2 *", [left + point[0], top + point[1]])[0]

    width, height = (int(side) for side in view.size)
    left, dark = right - width, colour(12, 14, 20)
    paint = {RECORD: colour(186, 85, 255), BEST: colour(62, 214, 120), SLOWER: colour(255, 209, 71),
             None: colour(205, 210, 220)}
    panel = rl.ffi.new("Rectangle *", [left, top, width, height])[0]
    rl.DrawRectangleRounded(panel, 0.12, 8, colour(12, 14, 20, 110))
    for thick, pick in ((6.5, lambda s: dark), (3.5, lambda s: paint[info["ratings"][s]])):
        for (start, end), sector in zip(view.lines, view.sectors):
            rl.DrawLineEx(at(start), at(end), thick, pick(sector))
            rl.DrawCircleV(at(end), thick / 2, pick(sector))  # no gaps in the corners

    where = view.pixels(info["where"])
    for kart in sorted(range(len(where)), key=lambda k: k == info["me"]):  # you on top
        mine = kart == info["me"]
        rl.DrawCircleV(at(where[kart]), 7 if mine else 5, rl.WHITE if mine else dark)
        rl.DrawCircleV(at(where[kart]), 5 if mine else 3.5, colour(235, 50, 50) if mine else colour(70, 160, 255))

    if info["sector_time"]:
        sector, seconds, gap = info["sector_time"]
        line = f"S{sector + 1}  {seconds:.2f}" + (f"  {gap:+.2f}" if gap is not None else "")
        x, y = right - rl.MeasureText(line.encode(), 20), top + height + 8
        rl.DrawText(line.encode(), x + 1, y + 1, 20, rl.BLACK)
        rl.DrawText(line.encode(), x, y, 20, paint[info["ratings"][sector]])


def main():
    args = parse_args()
    memory = SharedMemory(create=True, size=args.width * args.height * 3)
    context = mp.get_context("spawn")
    pipe, child_pipe = context.Pipe()
    game = context.Process(target=run_game, args=(args, child_pipe, memory.name), daemon=True)
    game.start()
    child_pipe.close()  # so a crash in the game shows up here as EOFError

    rl.SetTraceLogLevel(rl.LOG_WARNING)
    rl.SetConfigFlags(rl.FLAG_MSAA_4X_HINT)  # smooth lines on the map
    rl.InitWindow(args.width, args.height, f"play: {args.track}".encode())
    rl.SetTargetFPS(args.fps)
    image = rl.GenImageColor(args.width, args.height, rl.BLACK)
    rl.ImageFormat(rl.ffi.addressof(image), rl.PIXELFORMAT_UNCOMPRESSED_R8G8B8)
    texture = rl.LoadTextureFromImage(image)
    rl.UnloadImage(image)

    def text(message, x, y, size):
        rl.DrawText(message.encode(), x + 2, y + 2, size, rl.BLACK)
        rl.DrawText(message.encode(), x, y, size, rl.WHITE)

    result, show_map = None, True
    try:
        view = pipe.recv()
        pipe.send({})
        while not rl.WindowShouldClose():
            info = pipe.recv()
            if info["finish_time"] <= 0:
                result = None
            elif result is None:
                result = f"Finished {info['place']} of {info['karts']} in {info['finish_time']:.1f} s"

            rl.UpdateTexture(texture, rl.ffi.from_buffer(memory.buf))
            pipe.send("restart" if rl.IsKeyPressed(rl.KEY_R) else read_keys())  # next frame, while this one is drawn
            rl.BeginDrawing()
            rl.DrawTexture(texture, 0, 0, rl.WHITE)
            text(f"Place {info['place']}/{info['karts']}", 20, 20, 32)
            text(f"Lap {info['lap']}/{args.laps}", 20, 60, 24)
            text(f"Item: {info['item']}", 20, 92, 24)
            text(f"{info['speed'] * 3.6:.0f} km/h", args.width - 160, 20, 32)
            text("WASD or arrows drive   space fire   shift drift   N nitro   B rescue   R restart   M map   esc quit",
                 20, args.height - 30, 20)
            show_map ^= rl.IsKeyPressed(rl.KEY_M)
            if show_map:
                draw_map(view, info, args.width - 20, 64)
            if result:
                text(result, args.width // 2 - 260, args.height // 2 - 60, 40)
                text("press R to race again", args.width // 2 - 130, args.height // 2, 24)
            rl.EndDrawing()
        pipe.send(None)
    except (EOFError, BrokenPipeError):
        print("The game process stopped unexpectedly.")
    finally:
        rl.UnloadTexture(texture)
        rl.CloseWindow()
        game.join(timeout=5)
        memory.close()
        memory.unlink()


if __name__ == "__main__":
    main()
