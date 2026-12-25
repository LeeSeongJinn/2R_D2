"""가짜 팔. 두산 드라이버를 import하지 않는다. 한 단계를 phase_s 동안 목표 점들을 따라 움직인다."""
import math
import threading
import time


class MockArm:
    can_deliver, fault = True, ""

    def __init__(self, phase_s: float, start=(0.3, 0.0, 0.4)):
        self.phase_s = phase_s
        self._lock = threading.Lock()
        self._position, self._stamp = tuple(start), time.monotonic()
        self._remaining: list = []

    def position(self):
        """(지금 손끝 위치, 읽은 시각). 모르는 팔은 None."""
        with self._lock:
            if not self._remaining:
                self._stamp = time.monotonic()      # 서 있으면 지금도 그 자리다
            return self._position, self._stamp

    def remaining(self) -> list:
        with self._lock:
            return list(self._remaining)

    def can_look(self, place: str) -> bool:
        return True

    def can_look_at(self, point) -> bool:
        return True

    def look_at(self, point, stop: threading.Event) -> bool:
        self.looked_at = tuple(point)
        return self.run_phase("바라보기", stop, [])

    def stop(self) -> None:
        pass                        # 정지는 stop 이벤트로 끝난다

    def look(self, place: str, stop: threading.Event) -> bool:
        return self.run_phase("바라보기", stop, [])

    def run_phase(self, name: str, stop: threading.Event, targets: list) -> bool:
        with self._lock:
            points = [self._position, *targets]
            self._remaining = list(targets)
        lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
        total, begin = sum(lengths), time.monotonic()
        while True:
            if stop.wait(0.02):
                break
            done = min(1.0, (time.monotonic() - begin) / self.phase_s)
            with self._lock:
                left = done * total
                for i, length in enumerate(lengths):
                    if left <= length or i == len(lengths) - 1:
                        t = 1.0 if length == 0 else min(1.0, left / length)
                        self._position = tuple(a + t * (b - a) for a, b in zip(points[i], points[i + 1]))
                        self._remaining = list(points[i + 1:])
                        break
                    left -= length
                self._stamp = time.monotonic()
            if done >= 1.0:
                break
        with self._lock:
            self._remaining = []
        return not stop.is_set()
