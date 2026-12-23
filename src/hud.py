"""What play.py shows on top of the race, in two styles: `Cards` and `Tower` (a TV-style list of every kart)."""
from pathlib import Path

import raylib as rl

FONTS = ("/System/Library/Fonts/SFNSMono.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")  # the first one found, else raylib's own
KEYS = (("WASD", "drive"), ("SPACE", "fire"), ("SHIFT", "drift"), ("N", "nitro"), ("B", "rescue"),
        ("R", "restart"), ("M", "map"), ("V", "style"), ("H", "keys"), ("ESC", "quit"))
LEGEND = (("record", "record"), ("best", "best"), ("slower", "slower"))
TOP_SPEED = 120  # km/h, a full speed bar
EDGE = 20


def colour(r, g, b, a=255):
    return rl.ffi.new("Color *", [r, g, b, a])[0]


WHITE, DIM, PANEL = colour(245, 246, 250), colour(170, 176, 190), colour(12, 14, 20, 150)
LINE, RED, BLUE = colour(255, 255, 255, 40), colour(235, 50, 50), colour(70, 160, 255)
MEDALS = {1: colour(255, 205, 70), 2: colour(205, 212, 224), 3: colour(222, 150, 95)}


def ordinal(n: int) -> str:
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def clock(seconds: float) -> str:
    tenths = int(max(seconds, 0) * 10 + 1e-6)
    return f"{tenths // 600}:{tenths // 10 % 60:02d}.{tenths % 10}"


class LapTimes:
    """Which time to show for each kart instead of its gap: how long its race took once it has finished, and
    before that every lap it completes, for `SECONDS`."""

    SECONDS = 5.0

    def __init__(self, track_length: float, laps: int):
        self.length, self.laps = track_length, laps
        self.restart()

    def restart(self):
        self.done = None  # laps each kart has completed
        self.since, self.latest = {}, {}  # by kart: when its current lap began, and its last lap (end, seconds)

    def update(self, distances, time: float, finish_times) -> list:
        """Seconds to show for each kart, None = its gap. `distances`: metres past the start line."""
        done = [min(max(int(d // self.length), 0), self.laps) for d in distances]
        self.done = self.done or done
        for kart, laps in enumerate(done):
            if laps > self.done[kart]:  # never counted twice, also when a kart rolls back over the line
                self.latest[kart] = (time, time - self.since.get(kart, 0.0))
                self.since[kart], self.done[kart] = time, laps
        shown = []
        for kart, finish in enumerate(finish_times):
            end, seconds = self.latest.get(kart, (-self.SECONDS, None))
            shown.append(finish if finish > 0 else seconds if time - end < self.SECONDS else None)
        return shown


class Cards:
    """Rounded cards in the corners. Needs an open raylib window."""

    MAP_WIDTH, MAP_TEXT = 216, 58  # the map's card: at least this wide, with this much room for text below
    KEYS = KEYS

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        path = next((p for p in FONTS if Path(p).exists()), None)
        self.font = rl.LoadFontEx(path.encode(), 96, rl.ffi.NULL, 0) if path else rl.GetFontDefault()
        if path:
            rl.GenTextureMipmaps(rl.ffi.addressof(self.font, "texture"))
            rl.SetTextureFilter(self.font.texture, rl.TEXTURE_FILTER_TRILINEAR)

    def measure(self, message: str, size: float) -> float:
        return rl.MeasureTextEx(self.font, message.encode(), size, 0).x

    def text(self, message: str, x: float, y: float, size: float, tint=WHITE, align: str = "left") -> float:
        """Returns the width. `x` is the left edge, the middle or the right edge, as `align` says."""
        width = self.measure(message, size)
        x -= {"left": 0, "middle": width / 2, "right": width}[align]
        for shift in (0, size * 0.035):  # drawn twice for a bolder look: the font file only has a thin one
            rl.DrawTextEx(self.font, message.encode(), rl.ffi.new("Vector2 *", [x + shift, y])[0], size, 0, tint)
        return width

    def panel(self, x, y, width, height, tint=PANEL, radius: float = 12):
        box = rl.ffi.new("Rectangle *", [x, y, width, height])[0]
        rl.DrawRectangleRounded(box, min(2 * radius / min(width, height), 1.0), 8, tint)

    def next_gaps(self):
        """Only the tower has gaps to choose from."""

    def race(self, info: dict, laps: int):
        """Top left: place, lap, time. Bottom left: item. Bottom right: speed."""
        place = info["place"]
        self.panel(EDGE, EDGE, 262, 84)
        x = EDGE + 16
        x += self.text(str(place), x, EDGE + 8, 72, MEDALS.get(place, WHITE)) + 3
        self.text(ordinal(place), x, EDGE + 16, 22, MEDALS.get(place, WHITE))
        self.text(f"of {info['karts']}", x, EDGE + 46, 20, DIM)
        rl.DrawRectangle(EDGE + 112, EDGE + 16, 1, 52, LINE)
        self.text("LAP", EDGE + 126, EDGE + 18, 16, DIM)
        self.text(f"{info['lap']}/{laps}", EDGE + 174, EDGE + 15, 22)
        self.text("TIME", EDGE + 126, EDGE + 48, 16, DIM)
        self.text(clock(info["finish_time"] if info["finish_time"] > 0 else info["time"]), EDGE + 174, EDGE + 45, 22)

        self.item(info["item"], EDGE + 94)
        self.speed(info["speed"] * 3.6)

    def item(self, item: str, y: float):
        if item != "nothing":
            name = item.replace("_", " ").capitalize()
            width = 16 + self.measure("ITEM", 16) + 12 + self.measure(name, 22) + 16
            self.panel(EDGE, y, width, 38)
            self.text(name, EDGE + 28 + self.text("ITEM", EDGE + 16, y + 11, 16, DIM), y + 8, 22, MEDALS[1])

    def speed(self, speed: float):
        right, y = self.width - EDGE, self.height - EDGE - 84
        self.panel(right - 170, y, 170, 84)
        self.text("km/h", right - 16, y + 34, 18, DIM, "right")
        self.text(f"{speed:.0f}", right - 62, y + 8, 54, WHITE, "right")
        self.panel(right - 154, y + 66, 138, 6, LINE, 3)
        self.panel(right - 154, y + 66, max(138 * min(speed / TOP_SPEED, 1), 6), 6, BLUE, 3)

    def legend(self, paint: dict, right: float, y: float):
        """What the sector colours on the map mean."""
        right -= 12
        for name, meaning in reversed(LEGEND):
            right -= self.text(meaning, right, y, 14, WHITE, "right") + 9
            rl.DrawCircle(int(right), int(y + 7), 4, paint[name])
            right -= 13

    def keys(self, seen: float):
        """A row of key caps in the bottom left. `seen`: 1 = fully there, 0 = faded out."""
        if seen <= 0:
            return

        def faded(r, g, b, a=255):
            return colour(r, g, b, int(a * min(seen, 1)))

        size, y = 14, self.height - EDGE - 40
        widths = [(max(self.measure(key, size) + 14, 26), self.measure(does, size)) for key, does in self.KEYS]
        self.panel(EDGE, y, sum(cap + 6 + does + 16 for cap, does in widths) + 8, 40, faded(12, 14, 20, 150))
        x = EDGE + 12
        for (key, does), (cap, width) in zip(self.KEYS, widths):
            self.panel(x, y + 9, cap, 24, faded(150, 156, 170), 5)  # the lower edge of the cap
            self.panel(x, y + 7, cap, 23, faded(240, 242, 247), 5)
            self.text(key, x + cap / 2, y + 12, size, faded(25, 28, 36), "middle")
            self.text(does, x + cap + 6, y + 13, size, faded(225, 228, 236))
            x += cap + 6 + width + 16

    def result(self, info: dict):
        """A card in the middle once you have finished."""
        place, middle, y = info["place"], self.width / 2, self.height / 2 - 130
        self.panel(middle - 170, y, 340, 210, colour(12, 14, 20, 205), 18)
        self.text("FINISHED", middle, y + 20, 20, DIM, "middle")
        self.text(f"{place}{ordinal(place)}", middle, y + 44, 84, MEDALS.get(place, WHITE), "middle")
        self.text(f"{info['finish_time']:.2f} s", middle, y + 130, 30, WHITE, "middle")
        self.text("press R to race again", middle, y + 172, 18, DIM, "middle")

    def close(self):
        rl.UnloadFont(self.font)


class Tower(Cards):
    """Square and flat, like the timing tower of a race on TV: every kart in order, with its gap in metres
    to the kart ahead (interval), to the leader, or both. The leader's row says which. A time takes the place of
    the gap when a kart finishes, and for a few seconds after each lap (see `LapTimes`)."""

    ROW = 27
    GAPS = (("INTERVAL",), ("LEADER",), ("INTERVAL", "LEADER"))
    KEYS = KEYS[:-2] + (("G", "gaps"),) + KEYS[-2:]

    def __init__(self, *args):
        super().__init__(*args)
        self.shown = 0  # which of GAPS

    def next_gaps(self):
        self.shown = (self.shown + 1) % len(self.GAPS)

    def panel(self, x, y, width, height, tint=PANEL, radius: float = 0):
        rl.DrawRectangle(int(x), int(y), int(width), int(height), tint)

    def race(self, info: dict, laps: int):
        x, y, columns = EDGE, EDGE, self.GAPS[self.shown]
        wide = 160 + 82 * len(columns)
        self.panel(x, y, wide, 32, RED)
        self.text(f"LAP {info['lap']}/{laps}", x + 10, y + 7, 18)
        self.text(clock(info["finish_time"] if info["finish_time"] > 0 else info["time"]), x + wide - 10, y + 7, 18,
                  WHITE, "right")
        y += 32
        finish, times = info["finish_times"], info["shown_times"]
        # karts roll on after the line: there the time decides, and gaps are to the line
        distances = [min(d, info["race_length"]) if finish[k] > 0 else d for k, d in enumerate(info["distances"])]
        order = sorted(range(info["karts"]), key=lambda k: (finish[k] <= 0, finish[k], -distances[k]))
        for place, kart in enumerate(order, 1):
            mine = kart == info["me"]
            ink = colour(16, 18, 24) if mine else WHITE
            self.panel(x, y, wide, self.ROW, WHITE if mine else colour(12, 14, 20, 185 if place % 2 else 160))
            self.panel(x, y, 4, self.ROW, RED if mine else BLUE)
            self.text(str(place), x + 30, y + 5, 17, ink, "right")
            self.text("YOU" if mine else info["names"][kart].split()[0][:10].upper(), x + 44, y + 5, 17, ink)
            if times[kart] is not None:
                self.text(clock(times[kart]), x + wide - 10, y + 5, 16, ink, "right")
                y += self.ROW
                continue
            for i, column in enumerate(reversed(columns)):
                right = x + wide - 10 - 82 * i
                if place == 1:
                    self.text(column, right, y + 7, 13, ink if mine else DIM, "right")
                    continue
                other = order[0] if column == "LEADER" else order[place - 2]
                gap = distances[other] - distances[kart]
                self.text(f"+{gap:.0f} m", right, y + 5, 16, ink, "right")
            y += self.ROW
        self.item(info["item"], y + 8)
        self.speed(info["speed"] * 3.6)

    def speed(self, speed: float):
        right, bottom, bars = self.width - EDGE - 12, self.height - EDGE - 12, 24
        self.panel(right - 202, bottom - 82, 214, 94)
        self.text("KM/H", right, bottom - 40, 16, DIM, "right")
        self.text(f"{speed:.0f}", right - 50, bottom - 74, 58, WHITE, "right")
        for i in range(bars):
            lit = speed / TOP_SPEED * bars > i
            tint = colour(62, 214, 120) if i < bars * 0.6 else MEDALS[1] if i < bars * 0.85 else RED
            self.panel(right - (bars - i) * 8 + 2, bottom - 14, 6, 14, tint if lit else LINE)


STYLES = {"cards": Cards, "tower": Tower}
