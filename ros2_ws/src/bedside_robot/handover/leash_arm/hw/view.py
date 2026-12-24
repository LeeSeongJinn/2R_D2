"""카메라 하나를 여럿이 나눠 쓰고, 화면 창에도 보내기. 로봇은 움직이지 않는다.
창은 따로 도는 프로그램(tools/view.py)이라 창이 꺼지거나 멈춰도 로봇 쪽에는 영향이 없다."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

VIEW = Path("/dev/shm") / f"leash_view_{os.getuid()}.jpg"


LIVE = VIEW.with_suffix(".pid")                            # 카메라만 띄운 창 (view.py --live)


def stop_live(wait_s: float = 6.0) -> None:
    """카메라만 띄운 창이 카메라를 쥐고 있으면 닫는다."""
    import signal
    try:
        pid = int(LIVE.read_text())
        if b"view.py" not in Path(f"/proc/{pid}/cmdline").read_bytes():
            return
        os.kill(pid, signal.SIGTERM)
    except (OSError, ValueError):
        return
    t0 = time.monotonic()
    while LIVE.exists() and time.monotonic() - t0 < wait_s:
        time.sleep(0.1)


class SharedCamera:
    """계속 읽어서 최신 그림을 들고 있는다. read()는 부른 뒤에 새로 들어온 (컬러, 깊이)를 돌려준다."""

    def __init__(self, cam, view_hz: float = 10.0, timeout_s: float = 3.0):
        self.cam, self.K, self.dt, self.timeout = cam, cam.K, 1.0 / view_hz, timeout_s
        self.clock = "capture" if getattr(cam, "stamp", None) else "arrival"   # 그림 시각이 찍힌 순간인지, 받은 순간인지
        self._cv, self._new, self._n, self._err, self._stop = threading.Condition(), None, 0, None, False
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self) -> None:
        import cv2
        shown = 0.0
        while not self._stop:
            try:
                f = self.cam.read()
                f = (f[0], f[1], getattr(self.cam, "stamp", None) or time.monotonic())
            except Exception as e:
                with self._cv:
                    self._err = e
                    self._cv.notify_all()
                return
            with self._cv:
                self._new, self._n = f, self._n + 1
                self._cv.notify_all()
            if time.monotonic() - shown >= self.dt:
                shown = time.monotonic()
                try:
                    ok, buf = cv2.imencode(".jpg", f[0])
                    tmp = VIEW.with_suffix(".tmp")
                    tmp.write_bytes(buf.tobytes())
                    os.replace(tmp, VIEW)
                except OSError:
                    pass                                   # 창에 못 보내도 잡기는 계속한다

    def read(self) -> tuple:
        return self.read_t()[:2]

    def read_t(self) -> tuple:
        """(컬러, 깊이, 찍힌 시각). 시각은 time.monotonic() 기준 초."""
        with self._cv:
            n = self._n
            if not self._cv.wait_for(lambda: self._n > n or self._err, self.timeout) or self._err:
                raise RuntimeError(f"카메라 영상이 오지 않습니다 ({self._err or '시간 초과'})")
            c, d, t = self._new
            return c.copy(), d.copy(), t

    def close(self) -> None:
        self._stop = True
        self._th.join(3.0)
        self.cam.close()
        VIEW.unlink(missing_ok=True)
