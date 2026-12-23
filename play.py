"""Drive a kart yourself with the keyboard.

    python play.py                       # lighthouse, 4 AI rivals, 1 lap
    python play.py --track hacienda --laps 3 --karts 8 --difficulty 2
    python play.py --random              # any track, in either direction

WASD or arrows: drive.  Space: fire.  Shift: drift.  N: nitro.  B: rescue (put back on the track).
R: restart.  M: map on or off.  V: other style.  G: gaps to the kart ahead,
to the leader or both.  H: show or hide the keys.  Esc: quit.

The map shows every kart (you in red, rivals in blue) and your latest time in each tenth of the track, as in F1:
purple is the fastest anyone has driven it (rivals and the model in demo.py too), green your own fastest, yellow slower. Times are kept
per track, direction and difficulty in runs/play-sectors.json.

The game runs in its own process: two OpenGL windows in one process crash.
"""
import argparse
import multiprocessing as mp
import random
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import pystk
import raylib as rl

from src.features import PathDistance
from src.geometry import TrackGeometry
from src.hud import EDGE, STYLES, LapTimes
from src.minimap import TIMES, MapView, SectorTimes, draw_map, load_times, race_name, save_times
from src.utils import STK

FPS = 40  # hd manages ~50 on an M1 Pro; a target it cannot reach plays in slow motion
MAP_SIZE = 170  # pixels, the longer side
KEYS_SHOWN = 5  # seconds the keys stay on screen after a race starts


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="lighthouse", choices=STK.TRACKS)
    p.add_argument("--kart", default="tux", choices=STK.KARTS)
    p.add_argument("--karts", type=int, default=5, help="karts in the race, you included")
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--difficulty", type=int, default=1, choices=(0, 1, 2), help="AI skill")
    p.add_argument("--reverse", action="store_true", help="drive the track backwards")
    p.add_argument("--random", action="store_true", help="any track in either direction, instead of --track and --reverse")
    p.add_argument("--quality", default="hd", choices=("hd", "sd", "ld"))
    p.add_argument("--style", default="tower", choices=list(STYLES), help="look of the overlay")
    p.add_argument("--fps", type=int, default=FPS, help="lower it if the race feels like slow motion")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    args = p.parse_args(argv)
    if args.random:
        args.track, args.reverse = random.choice(STK.TRACKS), random.random() < 0.5
    return args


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
    race_key = race_name(args.track, args.reverse, args.difficulty)
    sectors, clock, lap_times = None, 0.0, LapTimes(length, args.laps)
    pipe.send(MapView(track.path_nodes, path_ends, length, MAP_SIZE))
    try:
        while (keys := pipe.recv()) is not None:
            if keys == "restart":
                race.restart()
                tracker, keys = PathDistance(geometry, path_ends, length), {}
                lap_times.restart()
                if sectors:
                    save_times(TIMES, race_key, sectors.saved())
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
            sectors = sectors or SectorTimes(length, args.laps, my_index, load_times(TIMES, race_key))
            clock += config.step_size
            finish_times = [float(k.finish_time) for k in karts]
            sectors.update(distances, clock, [t > 0 for t in finish_times])
            pipe.send({
                "place": 1 + int((distances > mine).sum()), "karts": len(karts),
                "lap": min(max(int(mine // length), 0) + 1, args.laps),
                "speed": float(np.linalg.norm(me.velocity)), "item": me.powerup.type.name.lower(),
                "finish_time": float(me.finish_time), "time": float(state.time),
                "where": [(k.location[0], k.location[2]) for k in karts], "me": my_index,
                "names": [k.name for k in karts], "distances": [float(d) for d in distances],
                "race_length": args.laps * length, "finish_times": finish_times,
                "shown_times": lap_times.update(distances, float(state.time), finish_times),
                "ratings": sectors.ratings, "sector_time": sectors.latest,
            })
    except (EOFError, KeyboardInterrupt):
        pass
    if sectors:
        save_times(TIMES, race_key, sectors.saved())
    race.stop()
    del race
    pystk.clean()
    del frame
    memory.close()


def main():
    args = parse_args()
    race = args.track + (" reversed" if args.reverse else "")
    print("Track:", race)
    memory = SharedMemory(create=True, size=args.width * args.height * 3)
    context = mp.get_context("spawn")
    pipe, child_pipe = context.Pipe()
    game = context.Process(target=run_game, args=(args, child_pipe, memory.name), daemon=True)
    game.start()
    child_pipe.close()  # so a crash in the game shows up here as EOFError

    rl.SetTraceLogLevel(rl.LOG_WARNING)
    rl.SetConfigFlags(rl.FLAG_MSAA_4X_HINT)  # smooth lines on the map
    rl.InitWindow(args.width, args.height, f"play: {race}".encode())
    rl.SetTargetFPS(args.fps)
    image = rl.GenImageColor(args.width, args.height, rl.BLACK)
    rl.ImageFormat(rl.ffi.addressof(image), rl.PIXELFORMAT_UNCOMPRESSED_R8G8B8)
    texture = rl.LoadTextureFromImage(image)
    rl.UnloadImage(image)

    huds = {name: style(args.width, args.height) for name, style in STYLES.items()}
    style, result, show_map = args.style, None, True
    keys_until = None  # set by the first picture: loading the track takes a while
    try:
        view = pipe.recv()
        pipe.send({})
        while not rl.WindowShouldClose():
            info = pipe.recv()
            if info["finish_time"] <= 0:
                result = None
            elif result is None:
                result = info  # as it was at the line: the place can change after it

            rl.UpdateTexture(texture, rl.ffi.from_buffer(memory.buf))
            restart = rl.IsKeyPressed(rl.KEY_R)
            if keys_until is None or restart:
                keys_until = max(keys_until or 0.0, rl.GetTime() + KEYS_SHOWN)
            pipe.send("restart" if restart else read_keys())  # next frame, while this one is drawn
            rl.BeginDrawing()
            rl.DrawTexture(texture, 0, 0, rl.WHITE)
            show_map ^= rl.IsKeyPressed(rl.KEY_M)
            if rl.IsKeyPressed(rl.KEY_H):
                keys_until = 0.0 if rl.GetTime() < keys_until else float("inf")
            if rl.IsKeyPressed(rl.KEY_V):
                style = next(name for name in STYLES if name != style)
            hud = huds[style]
            if rl.IsKeyPressed(rl.KEY_G):
                hud.next_gaps()
            hud.race(info, args.laps)
            if show_map:
                draw_map(view, info, args.width - EDGE, EDGE, hud)
            hud.keys(keys_until - rl.GetTime())  # fades in the last second
            if result:
                hud.result(result)
            rl.EndDrawing()
        pipe.send(None)
    except (EOFError, BrokenPipeError):
        print("The game process stopped unexpectedly.")
    finally:
        for hud in huds.values():
            hud.close()
        rl.UnloadTexture(texture)
        rl.CloseWindow()
        game.join(timeout=5)
        memory.close()
        memory.unlink()


if __name__ == "__main__":
    main()
