"""책상 카메라(위에서 보는 카메라, 다른 PC의 backend/cam_stream.py)로 물건이 있는지만 본다. 자리는 재지 않는다.

ROS를 import하지 않는다. 영상은 최신 한 장만 메모리에 두고 저장하지 않는다.
"""
from __future__ import annotations

import threading
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

from .measure import touches_edge


def fetch(url: str, token: str, timeout_s: float = 1.0) -> bytes:
    """사진 한 장. 못 받으면 OSError (토큰이 다르면 401)."""
    with urllib.request.urlopen(urllib.request.Request(url, headers={"X-Cam-Token": token} if token else {}), timeout=timeout_s) as r:
        return r.read()


class Grabber(threading.Thread):
    """사진을 계속 받는다. 받기가 늦어도 부르는 쪽(노드)은 기다리지 않는다."""

    def __init__(self, get, every_s: float):
        super().__init__(daemon=True)
        self.get, self.every_s, self.why, self.jpg, self.alive = get, every_s, "", None, True

    def run(self) -> None:
        while self.alive:
            try:
                self.jpg, self.why = self.get(), ""
            except Exception as e:               # 끊기면 다음에 다시 받는다
                self.why = f"{type(e).__name__}: {e}"
            time.sleep(self.every_s)

    def take(self):
        jpg, self.jpg = self.jpg, None
        return jpg


class Seen:
    """최근 window_s 동안의 장 중 물건마다 본 비율."""

    def __init__(self, window_s: float, min_frames: int):
        self.window_s, self.min_frames, self.shots = window_s, min_frames, deque()

    def add(self, labels: set, now: float) -> None:
        self.shots.append((now, frozenset(labels)))

    def ratios(self, now: float):
        """{label: 0~1}. 본 것이 없으면 {}, 장이 모자라 모르면 None."""
        while self.shots and now - self.shots[0][0] > self.window_s:
            self.shots.popleft()
        n = len(self.shots)
        if n < self.min_frames:
            return None
        return {x: sum(x in s for _, s in self.shots) / n for x in {x for _, s in self.shots for x in s}}


class DeskEye:
    def __init__(self, take, detector, labels: dict, seen: Seen):
        """take: 새 사진(JPEG) 또는 None. labels: 모델의 이름 → 물건 label."""
        self.take, self.detector, self.labels, self.seen = take, detector, labels, seen
        self.last, self.why = None, ""

    def step(self, now: float):
        jpg = self.take()
        if jpg is not None and jpg != self.last:         # 똑같은 사진이면 카메라가 멈춘 것이다. 센 것으로 치지 않는다
            self.last = jpg
            bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            self.why = "영상을 풀지 못함" if bgr is None else ""
            if bgr is not None:
                self.seen.add({self.labels[n] for n, _, mask in self.detector.detect(bgr) if n in self.labels and not touches_edge(mask)}, now)
        return self.seen.ratios(now)
