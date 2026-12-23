"""마이크가 살아 있는지. 음량이 작은 것은 고장이 아니고, 프레임이 끊기거나 계속 0이면 고장이다."""
import numpy as np


class MicHealth:
    def __init__(self, stale_s: float, zero_s: float):
        self.stale_s, self.zero_s = stale_s, zero_s
        self.last = self.last_sound = None

    def feed(self, chunk: np.ndarray, now: float) -> None:
        self.last = now
        if np.any(chunk):
            self.last_sound = now

    def ok(self, now: float) -> bool:
        return (self.last_sound is not None and now - self.last <= self.stale_s
                and now - self.last_sound <= self.zero_s)
