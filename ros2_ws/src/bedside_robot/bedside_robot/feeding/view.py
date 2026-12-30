"""먹여주기 동안 손목 카메라 사진에 얼굴 인식과 과자→입 거리를 그려 보여 준다. 로봇에 명령하지 않는다.
사진은 저장하지 않는다: 가장 새 한 장(jpg)만 메모리에 두고, 로봇 서버의 /camera.jpg(시선 화면의 로봇 카메라 칸)가 그것을 준다.
얼굴 찾기는 입 재기(bedside_perception/mouth.py)와 같은 코드를 따로 돌린다. 여기서 본 값은 그림에만 쓰고 팔을 멈추거나 움직이는 데 쓰지 않는다 (그것은 run.py의 guard).
그림의 글은 OpenCV 글꼴에 한글이 없어 영어로 쓴다.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

PHASES = [("얼굴을 볼게요", "measuring the face"), ("과자를 가지러", "picking up the snack"), ("과자를 드릴게요", "bringing the snack"),
          ("물고", "waiting for a bite"), ("물러날게요", "backing off"), ("도로 둘게요", "putting it back"), ("도로 두었어요", "put back"),
          ("홈으로", "going home"), ("드리고", "done")]
OLD_S = 0.6              # 이보다 오래된 얼굴은 그리지 않는다 [s]
HELD_FROM, HELD_UNTIL = "과자를 드릴게요", ("홈으로", "도로 두었어요")


def project(point, T, K):
    """로봇 기준 점 → 화면 (u, v). 카메라 뒤면 None."""
    p = (np.asarray(point, float) - T[:3, 3]) @ T[:3, :3]
    return None if p[2] <= 0.05 else (K @ (p / p[2]))[:2]


def draw(img, faces: list, mouth, why: str, tip, T, K, phase: str, guard, gap: float):
    """그림 한 장. faces: Faces의 결과, mouth: 이 장에서 잰 Mouth 또는 None(why: 못 잰 이유), tip: 과자 끝(들고 있을 때) 또는 None,
    guard: 마지막으로 run.py가 잰 Mouth(다가가며 다시 잰 값) 또는 None, gap: 서는 거리."""
    from bedside_perception import mouth as mo
    out, ok = img.copy(), mouth is not None
    color = (0, 200, 0) if ok else (0, 0, 255)
    for f in faces:
        for i in (*mo.OUTER, *mo.EYES, mo.CHIN):
            cv2.circle(out, tuple(int(v) for v in f[i]), 2, color, -1)
    target = mouth or guard
    lines = [f"FEEDING  {phase}", ("face: found" if ok else "face: not found") + ("" if ok or not faces else f" ({len(faces)} face{'s' if len(faces) > 1 else ''})")]
    if target is not None:
        at = project(target.point, T, K)
        if at is not None:
            cv2.drawMarker(out, (int(at[0]), int(at[1])), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
        lines.append("mouth from camera {:.0f} cm".format(np.linalg.norm(np.asarray(target.point) - T[:3, 3]) * 100))
        if tip is not None:
            d = float(np.linalg.norm(np.asarray(target.point) - tip))
            lines.append(f"snack to mouth {d * 100:.0f} cm (stops at {gap * 100:.0f})")
            st = project(tip, T, K)
            if st is not None and at is not None:
                cv2.line(out, (int(st[0]), int(st[1])), (int(at[0]), int(at[1])), (0, 255, 255), 1)
    if guard is not None:
        lines.append("last check while approaching: {:.0f} {:.0f} {:.0f} cm".format(*(np.asarray(guard.point) * 100)))
    for n, text in enumerate(lines):
        y = 26 + 24 * n
        cv2.putText(out, text, (12, y), 0, 0.6, (0, 0, 0), 4)
        cv2.putText(out, text, (12, y), 0, 0.6, (255, 255, 255) if n else color, 2)
    return out


class FeedView:
    """먹여주기 동안 카메라 사진이 올 때마다(every초까지) 새로 그린다. start() / stop(), jpg()로 가장 새 그림, say(text)로 지금 하는 일, checked(m)로 다가가며 잰 입.
    얼굴 찾기는 느려서 따로 돌리고(look_every초마다) 그림에는 가장 새 결과를 얹는다 (2026-12-30 사용자: 화면이 끊긴다. 전에는 둘을 이어 해서 초당 5장)."""

    def __init__(self, cam, joints, camera_at, links, faces, c_mouth: dict, stick: float, gap: float, every: float = 1 / 30, look_every: float = 0.15):
        self.cam, self.joints, self.camera_at, self.links, self.faces, self.c = cam, joints, camera_at, links, faces, c_mouth
        self.stick, self.gap, self.every, self.look_every = stick, gap, every, look_every
        self.lock, self.last, self.phase, self.held, self.guard = threading.Lock(), None, "starting", False, None
        self.seen, self.drawn = None, None                   # seen: 마지막 얼굴 찾기 (시각, 얼굴들, Mouth 또는 None, 이유). drawn: 마지막에 그린 사진의 시각
        self.run, self.threads = False, []

    def say(self, text: str) -> None:
        self.phase = next((en for ko, en in PHASES if ko in text), self.phase)
        if HELD_FROM in text:
            self.held = True
        elif any(k in text for k in HELD_UNTIL):
            self.held = False

    def checked(self, m) -> None:
        self.guard = m

    def jpg(self):
        with self.lock:
            return self.last

    def _shot(self) -> tuple:
        """(사진, 깊이, 찍힌 시각, 관절, 카메라 자세, K)"""
        img, mm, t = self.cam.peek()
        q = np.asarray(self.joints(), float)
        fx, fy, cx, cy = self.cam.k
        return img, mm, t, q, self.camera_at(q), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])

    def look(self) -> None:
        """얼굴을 찾아 둔다 (느림)."""
        from bedside_perception import mouth as mo
        img, mm, t, _, T, K = self._shot()
        faces = self.faces(img)
        try:
            m, why = mo.measure(faces, mm * 0.001, K, T, self.c), ""
        except mo.NotSeen as e:
            m, why = None, str(e)
        self.seen = (t, faces, m, why)

    def paint(self) -> None:
        """가장 새 사진에 마지막으로 찾은 얼굴을 얹어 그린다 (빠름). 새 사진이 없으면 그대로 둔다."""
        from bedside_core.safety import joint_path
        img, _, t, q, T, K = self._shot()
        if t == self.drawn:
            return
        at, faces, m, why = self.seen or (t, [], None, "")
        if t - at > OLD_S:                                   # 얼굴 찾기가 멈췄으면 옛 얼굴을 찾은 것처럼 보이지 않는다
            faces, m, why = [], None, ""
        tip = None
        if self.held:
            p, r = joint_path.frame(q, self.links)
            tip = p + r[:, 2] * self.stick
        pic = draw(img, faces, m, why, tip, T, K, self.phase, self.guard, self.gap)
        jpg = cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        with self.lock:
            self.last, self.drawn = jpg, t

    def once(self) -> None:
        self.look()
        self.paint()

    def _loop(self, work, every) -> None:
        while self.run:
            start = time.monotonic()
            try:
                work()
            except Exception:                    # 그림이 안 돼도 먹여주기는 그대로. 다음 장에서 다시
                pass
            time.sleep(max(0.002, every() - (time.monotonic() - start)))

    def start(self) -> None:
        self.run = True
        self.threads = [threading.Thread(target=self._loop, args=a, name=n, daemon=True) for n, a in
                        (("feed-view", (self.paint, lambda: self.every)), ("feed-view-face", (self.look, lambda: self.look_every)))]
        for t in self.threads:
            t.start()

    def stop(self) -> None:
        self.run = False
        for t in self.threads:
            t.join(timeout=2.0)
        with self.lock:
            self.last = None
