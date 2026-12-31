"""입 쪽으로 가는 동안 서지 않고 입을 계속 잰다. 로봇에 명령하지 않는다. 사진은 저장하지 않는다.

사진이 찍힌 시각의 관절값(초당 100번 받는 토픽)으로 카메라 자리를 구하므로 팔이 움직여도 잴 수 있다.
가는 동안 잰 값은 팔을 세우는 데만 쓴다. 과자를 들고 올라오는 동안에는 settled()로 처음 입 자리도 여기서 얻는다 (2026-12-31 사용자: 올라오며 얼굴을 바로 보게). 물러날지 이어 갈지는 run.py가 선 뒤에 다시 재서 정한다 (2026-12-28 사용자: 중간중간 멈추지 않게)."""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

LATE = 0.03              # 사진 시각이 관절값의 마지막 시각보다 이만큼 넘게 새것이면 기다린다 [s]


def joints_when(heard, t: float):
    """heard [(시각, 관절값)]에서 t의 관절값. 그 시각을 모르면 None."""
    h = list(heard)
    if len(h) < 2 or not h[0][0] <= t <= h[-1][0] + LATE:
        return None
    at, q = np.array([x[0] for x in h]), np.array([x[1] for x in h])
    return np.array([np.interp(t, at, q[:, k]) for k in range(q.shape[1])])


class Follow:
    def __init__(self, cam, heard, camera_at, faces, c_mouth: dict, every: float = 0.08):
        """cam: TopicCamera (peek, k), heard: ActArm.heard, camera_at(q): 로봇 기준 카메라 자세, faces: 이 스레드만 쓰는 mouth.Faces."""
        self.cam, self.heard, self.camera_at, self.faces, self.c, self.every = cam, heard, camera_at, faces, c_mouth, every
        self.row = deque(maxlen=c_mouth["frames"])            # 끊기지 않고 이어서 잰 것 [(시각, Mouth)]. 한 장이라도 못 재면 비운다
        self.lock, self.good, self.run, self.thread, self.frames = threading.Lock(), deque(maxlen=3), False, None, 0

    def recent(self) -> list:
        """마지막으로 잰 입들 [(시각, 자리)]. 오래된 것부터 3개까지."""
        with self.lock:
            return list(self.good)

    def settled(self, fresh_s: float):
        """움직이며 이어서 잰 것이 서서 잴 때의 조건(perception.yaml mouth frames장이 still_m 안)을 채웠으면 그 입 (Mouth). 아니면 None: 서서 잰다."""
        from bedside_perception import mouth as mo
        with self.lock:
            row = list(self.row)
        if len(row) < self.c["frames"] or time.monotonic() - row[-1][0] > fresh_s:
            return None
        try:
            return mo.settled([m for _, m in row], self.c)
        except mo.NotSeen:
            return None

    def once(self, seen_t: float) -> float:
        from bedside_perception import mouth as mo
        img, mm, t = self.cam.peek()
        if t <= seen_t:
            return seen_t
        q = joints_when(self.heard, t)
        if q is None:
            return seen_t
        fx, fy, cx, cy = self.cam.k
        self.frames += 1
        try:
            m = mo.measure(self.faces(img), mm * 0.001, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), self.camera_at(q), self.c)
        except mo.NotSeen:
            with self.lock:
                self.row.clear()
            return t
        with self.lock:
            self.row.append((t, m))
            self.good.append((t, np.asarray(m.point, float)))
        return t

    def _loop(self) -> None:
        seen = time.monotonic()                              # 시작한 뒤에 찍은 사진만
        while self.run:
            start = time.monotonic()
            try:
                seen = self.once(seen)
            except Exception:                                # 못 재면 run.py가 6cm 안에 세우고 다시 잰다
                pass
            time.sleep(max(0.005, self.every - (time.monotonic() - start)))

    def start(self) -> None:
        self.stop()
        with self.lock:
            self.good.clear()
            self.row.clear()
        self.run = True
        self.thread = threading.Thread(target=self._loop, name="feed-follow", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.run = False
        if self.thread:
            self.thread.join(timeout=2.0)
            self.thread = None
