"""Buttons that do something over time: a drift that is held long enough, and the rescue bird."""

DRIFT_STEPS = 24  # sim steps, 1.08 s: a drift let go earlier earns no speed boost
LONG_DRIFT_STEPS = 68  # 3.06 s: from here on the boost is stronger and lasts longer
DRIFT_SPEED = 10.0  # m/s; the game starts no drift below this
RESCUE_STEPS = 28  # sim steps from the press until the kart is back on the road
RESCUE_WAIT = 70  # sim steps after a press in which the button does nothing


class Buttons:
    """Turns the policy's drift and rescue choices into button presses. Call `press` once per sim step.

    - Drift: choosing it in a turn above `DRIFT_SPEED` holds the button for `DRIFT_STEPS`. Still chosen then, it
      is held until `LONG_DRIFT_STEPS`, then for as long as it stays chosen. Without a turn or the speed it does
      nothing, as in the game.
    - Rescue: one press, then a pause. Held down, the game would start over and over.
    """

    def __init__(self):
        self.hold = DRIFT_STEPS  # the current drift lasts at least this long
        self.boost = 0  # a drift ended in this step with a boost: 1 = short, 2 = long
        self.drift_steps = 0  # how long the current drift has lasted
        self.since_rescue = 10**6
        self.drifts = self.long_drifts = 0  # drifts long enough for a boost, and for the stronger one
        self.rescues = 0  # presses of the rescue button

    @property
    def rescuing(self) -> bool:
        return self.since_rescue < RESCUE_STEPS

    def press(self, drift: bool, turning: bool, rescue: bool, speed: float) -> tuple:
        """(drift button, rescue button) for this sim step."""
        self.since_rescue += 1
        self.boost = 0
        call = rescue and self.since_rescue >= RESCUE_WAIT
        if call:
            self.since_rescue = 0
            self.rescues += 1
        if self.drift_steps:
            crashed = speed < DRIFT_SPEED / 2 or self.rescuing
            if self.drift_steps == DRIFT_STEPS and drift:
                self.hold = LONG_DRIFT_STEPS
            if crashed or (self.drift_steps >= self.hold and not drift):
                self.boost = 0 if crashed else 2 if self.drift_steps >= LONG_DRIFT_STEPS else 1
                self.drifts += self.boost > 0
                self.long_drifts += self.boost == 2
                self.drift_steps = 0
            else:
                self.drift_steps += 1
        elif drift and turning and speed > DRIFT_SPEED and not self.rescuing:
            self.drift_steps, self.hold = 1, DRIFT_STEPS
        return self.drift_steps > 0, call
