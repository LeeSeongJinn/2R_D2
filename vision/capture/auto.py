"""자동 연속 촬영: 물건을 옮기고 손을 빼면 한 장씩 저장한다. 로봇을 움직이지 않는다.

책상 영역이 still_s 동안 그대로이고, 마지막으로 저장한 장면과 달라졌을 때만 찍는다.
시간 간격으로 찍지 않는 이유: 손이 찍히거나 같은 배치가 여러 장 쌓이는 것을 줄인다.
"""
from __future__ import annotations

import shutil

import cv2
import numpy as np

from vision.capture.shoot import take_shot
from vision.dataset.scene_io import shot_dirs

FILL = 114   # 가린 곳의 회색. YOLO가 빈 곳을 채우는 값과 같다


def poly_mask(shape, poly) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.int32)], 255)
    return m


class MaskedSource:
    """컬러에서 keep 다각형 밖(옆 사람, 옆 책상)을 회색으로 가린다. 깊이는 그대로 둔다."""

    def __init__(self, src, keep):
        self.src, self.keep, self.kind = src, [list(map(int, p)) for p in keep], src.kind
        self._m, self.color = None, None

    def read(self):
        return self._cover(*self.src.read())

    def burst(self, discard: int, n: int) -> list:
        """저장할 프레임 n장. 컬러와 깊이를 같이 못 받는 카메라(NetSource)는 스스로 나눠 받는다."""
        if hasattr(self.src, "burst"):
            return [self._cover(c, d) for c, d in self.src.burst(discard, n)]
        for _ in range(discard):
            self.read()
        return [self.read() for _ in range(n)]

    def _cover(self, color, depth):
        if self._m is None or self._m.shape != color.shape[:2]:
            self._m = poly_mask(color.shape, self.keep)
        color = color.copy()
        color[self._m == 0] = FILL
        self.color = color
        return color, depth

    def camera(self) -> dict:
        return {**self.src.camera(), "color_keep_px": self.keep}

    def close(self):
        self.src.close()


class Trigger:
    """moving → settling → ready. 저장한 배치 그대로면 same."""

    def __init__(self, cfg: dict):
        self.c = cfg
        self._m = self._anchor = None
        self._saved, self._forced = [], False   # 저장한 장면. same_as_any가 아니면 마지막 것만
        self._since = 0.0
        self.diff = 0.0          # 화면 표시용: 저장한 장면과 다른 비율

    def _small(self, color):
        h, w = color.shape[:2]
        if self._m is None:
            m = poly_mask(color.shape, self.c["watch_px"])
            self._m = cv2.resize(m, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST) > 0
        s = cv2.resize(color, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(s, (5, 5), 0)[self._m].astype(np.int16)

    def _changed(self, a, b) -> float:
        d = a - b
        d = d - np.median(d, axis=0)      # 자동 노출로 전체가 밝아지거나 어두워진 만큼은 뺀다
        return float(np.mean(np.abs(d).max(axis=1) > self.c["pixel_diff"]))

    def update(self, color, t: float) -> str:
        s = self._small(color)
        self.diff = 1.0 if self._forced or not self._saved else min(self._changed(s, o) for o in self._saved)
        # 바로 앞 프레임이 아니라 멈추기 시작한 장면과 비교한다 (천천히 움직이는 손도 잡힘)
        if self._anchor is None or self._changed(s, self._anchor) > self.c["move_ratio"]:
            self._anchor, self._since = s, t
            return "moving"
        if self.diff <= self.c["new_ratio"]:
            return "same"
        return "ready" if t - self._since >= self.c["still_s"] else "settling"

    def still(self, color) -> bool:
        """찍는 동안에도 멈춘 장면 그대로였는지."""
        return self._anchor is not None and self._changed(self._small(color), self._anchor) <= self.c["move_ratio"]

    def saved(self, color):
        s = self._small(color)
        self._saved = [*self._saved, s] if self.c.get("same_as_any") else [s]
        self._forced = False

    def force(self):
        """같은 배치라도 멈춰 있으면 한 장 더 찍게 한다 (빈 책상, 조명만 바꿀 때)."""
        self._forced = True
        self.reset()

    def reset(self):
        """멈춘 시간을 처음부터 다시 잰다."""
        self._anchor = None


class AutoSession:
    """tick()을 반복해서 부른다. 촬영은 기존 take_shot이 한다."""

    def __init__(self, src: MaskedSource, cap: dict, spec: dict, root, session: str, **shot):
        a = cap["auto"]
        self.src, self.spec, self.root, self.session, self.shot = src, spec, root, session, shot
        self.cap = {**cap, "frames": a["frames"], "discard": a["discard"]}
        self.trigger = Trigger({**a, **spec.get("trigger", {})})
        if self.trigger.c.get("same_as_any"):      # 이어서 찍을 때 앞에서 찍은 장면도 다시 찍지 않는다
            for d in shot_dirs(root, session, spec["id"]):
                self.trigger.saved(cv2.imread(str(d / "color.png")))
        self.paused = True
        self.taken = []          # 이번 실행에서 저장한 폴더. undo는 이것만 지운다

    def toggle(self):
        self.paused = not self.paused
        self.trigger.reset()

    def tick(self, t: float) -> tuple:
        """(상태, 저장 폴더 또는 None, 경고 목록)"""
        color, _ = self.src.read()
        if self.paused:
            return "paused", None, []
        state = self.trigger.update(color, t)
        if state != "ready":
            return state, None, []
        out, warns = take_shot(self.src, self.cap, self.spec, self.root, self.session, **self.shot)
        if not self.trigger.still(self.src.color):
            shutil.rmtree(out)   # 방금 만든 폴더. 찍는 사이 손이 들어옴
            self.trigger.reset()
            return "disturbed", None, []
        self.trigger.saved(self.src.color)
        self.taken.append(out)
        return "saved", out, warns

    def undo(self):
        """이번 실행의 마지막 한 장을 지운다. 같은 배치는 물건을 옮길 때까지 다시 찍지 않는다."""
        if not self.taken:
            return None
        out = self.taken.pop()
        shutil.rmtree(out)
        return out
