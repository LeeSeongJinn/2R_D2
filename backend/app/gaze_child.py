"""시선 계산 자식 프로그램. backend가 venvs/gaze의 파이썬으로 띄운다. 인자: 시선 엔진 이름 (없으면 eyetrax)

  표준출력(한 줄에 JSON 하나): {"type":"gaze",face,blink,x,y,t} 또는 {"type":"reply",id,...}
  표준입력: {"id", "cmd": "start"|"collect"|"finish"|"reset"|"status"|"frame", "x", "y", "ms"}
  표준입력이 닫히면 끝난다. 영상은 저장하지 않는다. "frame"을 받았을 때만 지금 화면 한 장을 준다 (맞추기 화면의 미리보기). 사람 감시 신호(Heartbeat)와 상관없다.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BLINK_HOLD = 0.25        # 눈을 막 뜬 직후에는 시선이 튄다. 잠깐 깜빡임으로 본다
FRAME_FRESH_S = 1.0      # 이보다 오래된 카메라 화면은 주지 않는다
PREVIEW_WIDTH = 480
FOCAL = 0.8              # 얼굴 카메라 초점거리 / 영상 가로. gaze_ui 기본값과 같다


class Worker:
    """프레임과 명령을 받아 내보낼 줄을 만든다. 카메라를 모른다."""

    def __init__(self, calib, encode=None):
        self.calib, self.encode = calib, encode
        self.image = None               # (프레임, 읽은 시각). 메모리에만 둔다
        self.blink_until = 0.0
        self.collecting = None          # (id, (x, y), 마감 시각, 특징들)

    def frame(self, obs, now: float) -> dict:
        blink = bool(obs.blink)
        if blink:
            self.blink_until = now + BLINK_HOLD
        elif now < self.blink_until:
            blink = True
        out = {"type": "gaze", "face": bool(obs.face), "blink": blink, "x": None, "y": None, "t": now}
        if obs.face and not blink and obs.feat is not None:
            if self.collecting:
                self.collecting[3].append(obs.feat)
            point = self.calib.predict(obs.feat)
            if point:
                out["x"], out["y"] = point
        return out

    def command(self, c: dict, now: float):
        """바로 답할 것이 있으면 그 줄, 모으는 중이면 None (답은 due가 준다)."""
        reply = {"type": "reply", "id": c.get("id"), "ok": True}
        cmd = c.get("cmd")
        if cmd == "collect":
            self.collecting = (c.get("id"), (float(c["x"]), float(c["y"])), now + min(3000, int(c["ms"])) / 1000, [])
            return None
        if cmd == "start":
            self.calib.start()
        elif cmd == "finish":
            reply.update(self.calib.finish())
        elif cmd == "reset":
            self.calib.reset()
        elif cmd == "frame":
            if self.image and now - self.image[1] <= FRAME_FRESH_S:
                reply["jpeg"] = self.encode(self.image[0])
            else:
                reply.update(ok=False, msg="카메라 화면이 없어요")
        elif cmd == "status":
            reply["at"] = self.calib.at
        else:
            reply.update(ok=False, msg="모르는 명령")
        return reply

    def due(self, now: float):
        if not self.collecting or now < self.collecting[2]:
            return None
        rid, xy, _, feats = self.collecting
        self.collecting = None
        return {"type": "reply", "id": rid, "ok": True, "n": self.calib.add(xy, feats)}


def main() -> None:
    out = os.fdopen(os.dup(1), "w", buffering=1)      # 규약용. 라이브러리(네이티브 포함) 출력은 stderr로 보낸다
    os.dup2(2, 1)

    import cv2

    sys.path.insert(0, str(ROOT / "gaze_ui" / "web"))
    import engines                                     # gaze_ui/gaze 경로도 여기서 잡힌다
    from common import FACE, MODELS, capture

    from backend.app.gaze_calib import Calibration

    def encode(frame) -> str:                          # 거울처럼 좌우를 뒤집어 보여 준다
        h, w = frame.shape[:2]
        small = cv2.flip(cv2.resize(frame, (PREVIEW_WIDTH, h * PREVIEW_WIDTH // w)), 1)
        return base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])[1]).decode()

    name = sys.argv[1] if len(sys.argv) > 1 else "eyetrax"
    engine = engines.ENGINES[name](SimpleNamespace(focal=FOCAL))
    # 특징이 엔진마다 달라 맞춘 값도 따로 둔다
    worker = Worker(Calibration(Path(MODELS) / "screen" / f"calib_{name}.npz", engine.version, engine.weights), encode)
    inbox: queue.Queue = queue.Queue()

    def read() -> None:
        for line in sys.stdin:
            inbox.put(line)
        inbox.put(None)

    threading.Thread(target=read, daemon=True).start()

    def send(msg) -> None:
        if msg:
            out.write(json.dumps(msg, ensure_ascii=False) + "\n")

    cap, retry_at = None, 0.0
    while True:
        while not inbox.empty():
            line = inbox.get()
            if line is None:
                return
            try:
                c = json.loads(line)
                send(worker.command(c, time.time()))
            except Exception as e:
                print("명령 오류:", repr(e), file=sys.stderr, flush=True)
        send(worker.due(time.time()))
        if cap is None:
            if time.time() < retry_at:
                time.sleep(0.05)
                continue
            cap = capture(FACE)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, engine.cam_size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, engine.cam_size[1])
        ok, frame = cap.read()
        if not ok:                                     # 카메라가 없으면 gaze 줄을 내지 않는다 (화면은 "끊김")
            cap.release()
            cap, retry_at = None, time.time() + 1.0
            continue
        worker.image = (frame, time.time())
        try:
            obs = engine.step(frame)
        except Exception as e:                         # 한 프레임 실패로 멈추지 않는다
            print("시선 계산 오류:", repr(e), file=sys.stderr, flush=True)
            obs = engines.Obs()
        send(worker.frame(obs, time.time()))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:          # 터미널 Ctrl+C는 자식에도 온다
        pass
