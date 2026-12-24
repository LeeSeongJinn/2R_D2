"""마이크가 살아 있는지. 음량이 작은 것은 고장이 아니고, 프레임이 끊기거나 값이 계속 그대로면 고장이다.
음소거한 마이크는 0만 보내거나, 아주 조금 치우친 일정한 값·맨 끝 자리만 흔들리는 값을 보낸다. 켜진 마이크에는 조용해도 이보다 큰 잡음이 있다."""
import numpy as np


class MicHealth:
    def __init__(self, stale_s: float, zero_s: float, floor: float = 0.0):
        """floor: 한 조각 안의 가장 큰 값과 작은 값의 차이가 이하면 소리가 없는 것."""
        self.stale_s, self.zero_s, self.floor = stale_s, zero_s, floor
        self.last = self.last_sound = None

    def feed(self, chunk: np.ndarray, now: float) -> None:
        self.last = now
        if np.ptp(chunk) > self.floor:             # NaN이면 거짓
            self.last_sound = now

    def ok(self, now: float) -> bool:
        return (self.last_sound is not None and now - self.last <= self.stale_s
                and now - self.last_sound <= self.zero_s)
