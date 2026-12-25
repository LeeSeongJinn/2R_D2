"""표정이 평소와 크게 달라지면 간호사 화면에 "확인 요청"을 띄운다 (backend/app/nurse_main.py의 /alerts).

아픈지 판단하지 않는다. "평소 얼굴과 다르다"만 알린다. 로봇을 멈추지도 움직이지도 않는다. "아파"라는 말은 음성이 따로 듣는다.
켜고 처음 BASE_S초 동안 본 얼굴이 '평소'다. 환자가 편안할 때 켜고, 자리를 옮기거나 조명이 바뀌면 다시 켠다.
영상과 표정 값은 저장하지 않고 보내지도 않는다. 간호사 화면에는 "표정이 평소와 달라요"만 간다.

시선 프로그램과 함께 (카메라를 같이 쓴다):
  ./run_real.sh --engine gazetorch_vit --publish http://127.0.0.1:8766 --expression http://127.0.0.1:8775
  ./run_fetch.sh --expression http://127.0.0.1:8775
따로:
  python gaze/expression.py --cam 0 --url http://127.0.0.1:8775        # --url을 빼면 값만 보여 준다
간호사 화면 서버가 다른 PC면 ALERT_TOKEN(그 서버의 .env와 같은 값)을 환경변수로 준다.

값은 MediaPipe Face Landmarker의 표정 값(0~1). 볼 올림(cheekSquint)과 코 찡그림(noseSneer)은 이 모델에서 늘 0이라 쓰지 않는다 (2026-12-25 사진 2장).
기준값은 모두 임시값이다. 실제 얼굴로 재지 않았다.
"""
import json
import math
import os
import queue
import statistics
import threading
import time
import urllib.request
from collections import deque

BASE_S = 20.0          # 평소 얼굴을 모으는 시간
BASE_N = 40            # 그동안 이만큼은 보여야 한다
FPS = 5.0              # 1초에 이만큼만 본다 (시선 계산을 방해하지 않게)
LIMIT = 0.6            # 평소보다 늘어난 값의 합 (찡그린 눈썹 + 가늘게 뜬 눈 + 올라간 윗입술 + 당긴 입꼬리, 하나에 0~1)
NOISE = 3.0            # 평소에도 흔들리는 폭의 이 배수까지는 달라진 것으로 치지 않는다
HOLD_S = 3.0           # 이만큼 이어져야 알린다
SHARE = 0.8            # 그동안의 장면 가운데 이만큼이 넘어야 한다
AGAIN_S = 60.0         # 알린 뒤 이만큼은 다시 알리지 않는다
TURN = 30.0            # 고개를 이보다 돌리면 (도) 표정 값을 믿지 않는다
CLOSED = 0.5           # 눈을 감았으면 (자거나 깜빡임) 세지 않는다
SMILE = 0.3            # 평소보다 이만큼 웃으면 눈썹만 본다 (웃어도 눈이 가늘어지고 윗입술이 올라간다)
PARTS = {"눈썹": ("browDownLeft", "browDownRight"), "눈": ("eyeSquintLeft", "eyeSquintRight"), "윗입술": ("mouthUpperUpLeft", "mouthUpperUpRight"),
         "입꼬리": ("mouthStretchLeft", "mouthStretchRight"), "웃음": ("mouthSmileLeft", "mouthSmileRight")}
REASON = "표정이 평소와 달라요. 환자를 살펴봐 주세요"


class Watch:
    """표정 값과 시각을 받아 알릴 때 True. 카메라와 모델을 모른다."""

    def __init__(self):
        self.first, self.samples, self.base, self.wide = None, {k: [] for k in PARTS}, None, None
        self.recent, self.last, self.score = deque(), -math.inf, 0.0

    def __call__(self, shapes, turn: float, t: float) -> bool:
        """shapes: 표정 이름 → 0~1. 얼굴이 없으면 None. turn: 고개를 돌린 각도(도)."""
        if shapes is None or turn > TURN or (shapes["eyeBlinkLeft"] + shapes["eyeBlinkRight"]) / 2 > CLOSED:
            return False
        v = {k: (shapes[a] + shapes[b]) / 2 for k, (a, b) in PARTS.items()}
        if self.base is None:
            self.first = t if self.first is None else self.first
            for k in v:
                self.samples[k].append(v[k])
            if t - self.first >= BASE_S and len(self.samples["눈썹"]) >= BASE_N:
                self.base = {k: statistics.median(x) for k, x in self.samples.items()}
                self.wide = {k: NOISE * 1.48 * statistics.median(abs(i - self.base[k]) for i in x) for k, x in self.samples.items()}
                self.samples = None
            return False
        more = {k: v[k] - self.base[k] for k in v}
        parts = ("눈썹",) if more["웃음"] > SMILE else ("눈썹", "눈", "윗입술", "입꼬리")
        self.score = sum(more[k] for k in parts if more[k] > self.wide[k])
        self.recent.append((t, self.score >= LIMIT))
        while t - self.recent[0][0] > HOLD_S:
            self.recent.popleft()
        if len(self.recent) < HOLD_S * FPS / 2 or t - self.recent[0][0] < HOLD_S * 0.8 or t - self.last < AGAIN_S:
            return False                                 # 얼굴이 잠깐만 보인 것으로는 알리지 않는다
        if sum(on for _, on in self.recent) < SHARE * len(self.recent):
            return False
        self.last = t
        return True


class Faces:
    """사진 → (표정 값 또는 None, 고개를 돌린 각도)."""

    def __init__(self, model: str = ""):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not model:
            from eyetrax.gaze import _ensure_face_landmarker_task      # 시선 엔진이 받아 둔 파일을 같이 쓴다
            model = str(_ensure_face_landmarker_task(None))
        self.mp, self.ts = mp, 0
        self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))

    def __call__(self, bgr) -> tuple:
        self.ts = max(int(time.time() * 1000), self.ts + 1)
        r = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=bgr[:, :, ::-1].copy()), self.ts)
        if not r.face_blendshapes:
            return None, 0.0
        z = r.facial_transformation_matrixes[0][2][2]                   # 얼굴 앞쪽이 카메라 쪽과 이루는 각
        return {c.category_name: c.score for c in r.face_blendshapes[0]}, math.degrees(math.acos(max(-1.0, min(1.0, float(z)))))

    def close(self):
        self.lm.close()


def tell(url: str, reason: str = REASON, timeout: float = 1.0) -> bool:
    try:
        req = urllib.request.Request(url.rstrip("/") + "/alerts", json.dumps({"kind": "확인 요청", "reason": reason}).encode(),
                                     {"Content-Type": "application/json", "X-Alert-Token": os.environ.get("ALERT_TOKEN", "")})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except (OSError, ValueError):
        return False


class Runner(threading.Thread):
    """카메라를 읽는 쪽이 feed(사진)만 부르면 된다. 늦으면 사진을 건너뛰고 기다리지 않는다."""

    def __init__(self, url: str, faces=None, send=tell, clock=time.monotonic):
        super().__init__(daemon=True)
        self.url, self.make, self.send, self.clock = url, faces or Faces, send, clock
        self.frames, self.next, self.watch, self.owed = queue.Queue(maxsize=1), 0.0, Watch(), 0.0
        self.start()

    def feed(self, frame) -> None:
        now = self.clock()
        if now < self.next:
            return
        self.next = now + 1.0 / FPS
        try:
            self.frames.put_nowait((frame.copy(), now))
        except queue.Full:
            pass

    def run(self) -> None:
        try:
            faces = self.make()
        except Exception as e:                           # 표정 알림이 안 되어도 시선은 계속되어야 한다
            print(f"⚠ 표정 알림을 켜지 못했어요: {e!r}", flush=True)
            return
        print(f"표정: 처음 {BASE_S:.0f}초 동안 평소 얼굴을 봅니다", flush=True)
        ready = False
        while True:
            frame, t = self.frames.get()
            if frame is None:
                break
            try:
                hit = self.watch(*faces(frame), t)
            except Exception as e:
                print("표정 계산 오류:", repr(e), flush=True)
                continue
            if self.watch.base and not ready:
                ready = True
                print("표정: 평소 얼굴을 기억했어요", flush=True)
            if hit:
                self.owed = t
            if self.owed and t >= self.owed:             # 못 보냈으면 5초마다 다시 보낸다
                self.owed = 0.0 if self.send(self.url) else t + 5.0
                print("표정: 간호사 화면에 알렸어요" if not self.owed else "⚠ 표정: 간호사 화면에 못 보냄. 5초 뒤 다시", flush=True)

    def close(self) -> None:
        self.frames.put((None, 0.0))


def main() -> None:
    import argparse

    import cv2

    from common import FACE, capture
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cam", type=lambda v: int(v) if v.isdigit() else v, default=FACE, help="얼굴 카메라")
    p.add_argument("--url", default="", help="간호사 화면 서버. 없으면 값만 보여 준다")
    a = p.parse_args()
    cap, run, shown = capture(a.cam), Runner(a.url, send=tell if a.url else lambda url: True), 0.0
    if not cap.isOpened():
        raise SystemExit(f"얼굴 카메라를 열지 못했어요 ({a.cam})")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("얼굴 카메라 영상이 끊겼어요")
            run.feed(frame)
            if time.monotonic() - shown > 1.0:
                shown = time.monotonic()
                print(f"\r달라진 정도 {run.watch.score:.2f} (기준 {LIMIT})   " if run.watch.base else "\r평소 얼굴을 보는 중…   ", end="", flush=True)
            cv2.waitKey(1)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


if __name__ == "__main__":
    main()
