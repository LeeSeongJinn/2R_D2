"""가짜 팔. 두산 드라이버를 import하지 않는다."""
import threading
import time


class MockArm:
    def __init__(self, phase_s: float):
        self.phase_s = phase_s

    def run_phase(self, name: str, stop: threading.Event) -> bool:
        end = time.monotonic() + self.phase_s
        while time.monotonic() < end:
            if stop.wait(0.02):
                return False
        return not stop.is_set()
