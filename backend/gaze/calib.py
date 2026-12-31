"""웹에서 하는 보정: 책상 점 4개 찍기 확인과 9점 시선 보정의 진행. 로봇을 움직이지 않는다. 얼굴 영상은 받지 않고 특징 숫자만 메모리에 모은다.

계산은 gaze_real.Gaze.calibrate와 같다 (점마다 모은 특징 → 점 하나씩 빼고 맞혀 보는 점검 → 전체로 학습).
다른 점: 창과 키 대신 화면 버튼, 안내 음성은 voice 노드가 읽으므로 끝날 때를 기다리지 않고 정한 시간만큼 기다린다.
점검 평균이 GOOD_DEG보다 크면 저절로 저장하지 않고 사람이 고른다.
"""
from __future__ import annotations

import copy
import math
import threading
import time

import cv2
import numpy as np

ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)          # 보는 순서 (gaze_real과 같음)
PLACE = ("먼 왼쪽", "먼 가운데", "먼 오른쪽", "가운데 왼쪽", "한가운데", "가운데 오른쪽", "앞 왼쪽", "앞 가운데", "앞 오른쪽")
INTRO = "고개는 그대로 두고 눈만 움직여, 말하는 점을 봐 주세요"
INTRO_S, WAIT_S, AGAIN_S = 6.0, 3.0, 5.0     # 안내를 듣고 눈을 옮기는 시간 (초). 임시값
STARE_S = 2.0                                # 한 점에서 모으는 시간 (gaze_real의 엔진 값과 같음)
MIN_FEATS, TRIES = 10, 3
GOOD_DEG = 6.0                               # 점검 평균 오차가 이보다 크면 저절로 저장하지 않는다 (gaze_real의 경고 기준)
RANGE = {"grid": (10, 200), "eye": (10, 200)}


def check_points(corners, grid, eye, size) -> tuple:
    """화면에서 찍은 1, 3, 9, 7번 점과 잰 거리. (정리한 값, 오류, 주의)."""
    try:
        c = [[float(u), float(v)] for u, v in corners]
        grid, eye = [float(v) for v in grid], [float(v) for v in eye]
    except (TypeError, ValueError):
        return None, "점 4개와 거리를 숫자로 보내 주세요", ""
    if len(c) != 4 or len(grid) != 2 or len(eye) != 2 or not all(math.isfinite(v) for v in [*sum(c, []), *grid, *eye]):
        return None, "점 4개와 거리 4개가 필요해요", ""
    for key, vals in (("grid", grid), ("eye", eye)):
        lo, hi = RANGE[key]
        if any(not lo <= v <= hi for v in vals):
            return None, f"거리는 {lo}~{hi}cm로 적어 주세요", ""
    w, h = size
    if any(not (0 <= u < w and 0 <= v < h) for u, v in c):
        return None, "점이 화면 밖이에요", ""
    p = np.float32(c)
    if not cv2.isContourConvex(p) or cv2.contourArea(p) < 0.01 * w * h:
        return None, "점 순서가 엇갈렸거나 너무 붙어 있어요. 1, 3, 9, 7번 순서로 다시 찍어 주세요", ""
    # 위에서 본 1→3→9→7은 시계 방향. 반대면 왼쪽·오른쪽을 바꿔 찍었거나 뒤집힌 영상
    warn = "" if cv2.contourArea(p, oriented=True) > 0 else "왼쪽과 오른쪽이 바뀐 것 같아요. 환자가 앉은 자리에서 본 왼쪽·오른쪽인지 확인해 주세요"
    return {"corners": c, "grid": grid, "eye": eye}, "", warn


class Calib:
    """step()은 화면 서버의 흐름 스레드가, feed()는 얼굴 스레드가 부른다."""

    def __init__(self, apart, say, apply, clock=time.monotonic):
        """apart(a, b): 두 각도 사이(도). apply(table, est): 보정을 저장하고 쓰기 시작한다 (est는 새로 학습한 복사본)."""
        self.apart, self.say, self.apply, self.clock = apart, say, apply, clock
        self.lock = threading.RLock()
        self.active, self.message, self.result = False, "", None
        self.table = self.est = self.made = None
        self.k = self.tries = 0
        self.begin, self.feats, self.X, self.g = 0.0, [], [], []

    def start(self, table, est) -> None:
        with self.lock:
            self.table, self.est, self.made, self.result = table, copy.copy(est), None, None    # 쓰고 있는 보정은 끝날 때까지 그대로
            self.est.table = table
            self.k, self.tries, self.X, self.g = 0, 0, [], []
            self.active = True
            self._ask(INTRO + f". 먼저 {self._name()}", INTRO_S)

    def _name(self) -> str:
        i = ORDER[self.k]
        return f"{i + 1}번, {PLACE[i]} 점"

    def _ask(self, text, wait) -> None:
        self.message, self.feats, self.begin = text, [], self.clock() + wait
        self.say(text)

    def cancel(self, why="보정을 그만뒀어요. 전 보정은 그대로예요") -> bool:
        with self.lock:
            was, self.active = self.active, False
            if was:
                self.message, self.X, self.g, self.feats = why, [], [], []
            return was

    def feed(self, feat, blink) -> None:
        with self.lock:
            if self.active and feat is not None and not blink and self.clock() >= self.begin:
                self.feats.append(np.asarray(feat, float))

    def step(self) -> None:
        with self.lock:
            if not self.active or self.clock() < self.begin + STARE_S:
                return
            if len(self.feats) < MIN_FEATS:
                self.tries += 1
                if self.tries >= TRIES:
                    self.cancel(f"{self._name()}에서 눈을 찾지 못했어요. 얼굴 카메라를 낮추고 얼굴을 밝게 한 뒤 다시 해 주세요")
                    self.say(self.message)
                else:
                    self._ask(f"눈이 잘 안 보여요. {self._name()}을 다시 봐 주세요", AGAIN_S)
                return
            self.X += self.feats
            self.g += [ORDER[self.k]] * len(self.feats)
            self.k, self.tries = self.k + 1, 0
            if self.k < len(ORDER):
                self._ask(self._name(), WAIT_S)
            else:
                self._finish()

    def _finish(self) -> None:
        X, g = np.array(self.X), np.array(self.g)
        self.X, self.g = [], []
        Y = np.array([self.table.angle(*self.table.points[i]) for i in g])
        try:
            errs = []
            for i in range(9):                       # 점 하나씩 빼고 학습해 그 점을 맞혀 본다
                self.est.train(X[g != i], Y[g != i])
                errs.append(float(self.apart(np.median(self.est.predict(X[g == i]), axis=0), Y[g == i][0])))
            self.est.train(X, Y)
            mean = float(np.mean(errs))
            if not math.isfinite(mean):
                raise ValueError("값이 이상함")
        except (ValueError, np.linalg.LinAlgError) as e:
            self.cancel(f"보정을 계산하지 못했어요 ({e}). 다시 해 주세요")
            return self.say(self.message)
        print("보정 점검(도):", " ".join(f"{i + 1}번 {e:.1f}" for i, e in enumerate(errs)), f"/ 평균 {mean:.1f}", flush=True)
        self.made, self.active = (self.table, self.est), False
        self.result = {"errors": [round(e, 1) for e in errs], "mean": round(mean, 1), "good": mean <= GOOD_DEG, "saved": False}
        if self.result["good"]:
            self.keep()
        else:
            worst = sorted(range(9), key=lambda i: -errs[i])[:2]
            self.message = (f"평균 {mean:.1f}도 어긋나서 저장하지 않았어요 ({GOOD_DEG:.0f}도 안이어야 해요). 많이 틀린 점: "
                            + ", ".join(f"{i + 1}번 {PLACE[i]} {errs[i]:.0f}도" for i in worst) + ". 자로 잰 거리를 확인하고 다시 해 주세요")
            self.say("오차가 커요. 직원이 확인해 주세요")

    def keep(self) -> tuple:
        """만든 보정을 저장하고 쓴다. (됐는지, 이유)."""
        with self.lock:
            if self.active or self.made is None:
                return False, "저장할 보정이 없어요"
            try:
                self.apply(*self.made)
            except OSError as e:
                self.message = f"보정을 저장하지 못했어요 ({e})"
                return False, self.message
            self.made, self.result["saved"] = None, True
            self.message = f"보정이 끝났어요. 평균 {self.result['mean']}도"
            self.say("보정이 끝났어요")
            return True, ""

    def snapshot(self) -> dict:
        with self.lock:
            now, on = self.clock(), self.active
            return {"active": on, "message": self.message, "result": self.result, "can_keep": not on and self.made is not None,
                    "dot": self.table.px(*self.table.points[ORDER[self.k]]) if on else None,
                    "number": ORDER[self.k] + 1 if on else None, "done": self.k if on else 0, "total": len(ORDER),
                    "progress": round(float(np.clip((now - self.begin) / STARE_S, 0, 1)), 3) if on else 0.0}


CENTER = "책상 가운데 점을 봐 주세요"
OFF_DEG, SHAKE_DEG = 8.0, 3.0                # 이보다 많이 어긋났거나 눈이 돌아다녔으면 쓰지 않는다 (OFF_DEG는 gaze_real ALIGN_MAX와 같음. SHAKE_DEG는 임시값)


class Center:
    """눈으로 고르기를 켤 때마다 가운데 5번 점을 한 번 보게 해, 저장된 9점 보정에서 어긋난 만큼 시선을 옮긴다 (2026-12-31 사용자. gaze_real.Gaze.recenter와 같은 방법).
    done이 되기 전에는 고르지 못한다. 옮긴 값은 저장하지 않는다."""

    def __init__(self, apart, clock=time.monotonic):
        self.apart, self.clock, self.n = apart, clock, 0      # n: 안내를 할 때마다 1씩. 화면이 새 안내인지 안다
        self.restart()

    def restart(self) -> None:
        self.shift, self.state, self.text, self.tries, self.got, self.begin = np.zeros(2), "wait", CENTER, 0, {}, 0.0

    def skip(self) -> None:
        """9점 보정을 막 끝냈다. 더 볼 것이 없다."""
        self.restart()
        self.state = "done"

    def _ask(self, text, wait) -> None:
        self.state, self.text, self.got, self.begin, self.n = "look", text, {}, self.clock() + wait, self.n + 1

    def step(self, angle, t, target) -> None:
        """angle: 옮기기 전 시선 (도). 얼굴이 없거나 눈을 감았으면 None. t: 그 시선을 잰 시각. target: 5번 점의 각도."""
        if self.state in ("done", "failed"):
            return
        if self.state == "wait":                              # 얼굴이 보이면 시작한다
            if angle is not None:
                self._ask(CENTER, WAIT_S)
            return
        now = self.clock()
        if angle is not None and now >= self.begin:
            self.got[t] = np.asarray(angle, float)
        if now < self.begin + STARE_S:
            return
        why = "눈이 잘 안 보여요"
        if len(self.got) >= MIN_FEATS:
            all_ = np.array(list(self.got.values()))
            mid = np.median(all_, axis=0)
            off, shake = self.apart(target, mid), float(np.percentile([self.apart(a, mid) for a in all_], 80))
            print(f"가운데 점: {off:.1f}도 어긋남, 흔들림 {shake:.1f}도", flush=True)
            if off <= OFF_DEG and shake <= SHAKE_DEG:
                self.shift, self.state = np.asarray(target, float) - mid, "done"
                return
            why = "눈이 움직였어요" if shake > SHAKE_DEG else "시선이 많이 어긋났어요"
        self.tries += 1
        if self.tries < TRIES:
            return self._ask(f"{why}. {CENTER}", AGAIN_S)
        self._ask(f"{why}. 시선 맞추기를 다시 해 주세요", 0)
        self.state = "failed"
