"""이 PC의 카메라 영상을 다른 PC(GPU 노트북)로 보낸다. 시선 계산·추적은 받는 쪽에서 한다.

    CAM_TOKEN=<정한값> python cam_stream.py --host 0.0.0.0      # 책상 카메라(C270) → http://<이PC>:8770/desk.mjpg
    python cam_stream.py --cams desk,face                         # 얼굴 카메라도 보낼 때 (/face.mjpg)
받는 PC(GPU 노트북)에서:
    GAZE_DESK_CAM=http://<이PC>:8770/desk.mjpg GAZE_CAM_TOKEN=<같은값> ./run_gpu.sh --engine gaze3d
gaze_ui/README.md "GPU 노트북에서 시선 계산"

- 영상은 메모리에서 최신 한 장만 들고 보낸다. 파일로 저장하지 않는다 (얼굴 영상 저장 금지 규칙).
- 기본은 이 PC 안(127.0.0.1)에서만 받는다. 네트워크로 열려면(--host 0.0.0.0) CAM_TOKEN을 정해야 하고,
  받는 쪽에도 같은 값을 GAZE_CAM_TOKEN으로 준다. 같은 와이파이의 누구나 얼굴 영상을 보지 못하게 하기 위해서다.
"""
import argparse, hmac, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gaze_ui", "gaze"))     # 카메라 고르기는 시선 프로그램의 것을 쓴다
from common import FACE, desk_cam, desk_flip, fix_desk  # noqa: E402

LOOPBACK = ("127.0.0.1", "localhost", "::1")
BOUNDARY = "frame"


class Grabber(threading.Thread):
    """카메라 최신 프레임을 JPEG로 들고 있는다. seq는 새 프레임마다 1씩 오른다."""

    def __init__(self, cam, size, quality, flip=""):
        super().__init__(daemon=True)
        self.cam, self.size, self.quality, self.flip = cam, size, quality, flip
        self.jpg, self.seq, self.fps = None, 0, 0.0
        self.cond = threading.Condition()

    def run(self):
        cap = cv2.VideoCapture(self.cam, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        if not cap.isOpened():
            print(f"카메라 {self.cam}번이 안 열려요", flush=True)
            return
        n, t0 = 0, time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            frame = fix_desk(frame, self.flip)
            jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes()
            with self.cond:
                self.jpg, self.seq = jpg, self.seq + 1
                self.cond.notify_all()
            n += 1
            if time.time() - t0 >= 2:
                self.fps, n, t0 = n / (time.time() - t0), 0, time.time()

    def wait_new(self, seq, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq, timeout)
            return self.seq, self.jpg


def make_handler(cams, token):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):                     # 요청마다 찍지 않는다
            pass

        def _ok(self):
            if not token:
                return True
            got = self.headers.get("X-Cam-Token") or parse_qs(urlparse(self.path).query).get("token", [""])[0]
            return hmac.compare_digest(got.encode(), token.encode())

        def do_GET(self):
            path = urlparse(self.path).path.strip("/")
            if not self._ok():
                self.send_error(401, "token")
                return
            if path == "state":
                body = ("{" + ",".join(f'"{k}": {{"fps": {g.fps:.1f}, "seq": {g.seq}}}' for k, g in cams.items()) + "}").encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            name = path.split(".")[0]
            if name not in cams:
                self.send_error(404)
                return
            g = cams[name]
            if path.endswith(".jpg"):                  # 한 장
                _, jpg = g.wait_new(-1)
                if jpg is None:
                    self.send_error(503, "no frame")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return
            self.send_response(200)                    # 계속 (multipart MJPEG). 느린 쪽은 중간 프레임을 건너뛴다
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = -1
            try:
                while True:
                    seq, jpg = g.wait_new(seq)
                    if jpg is None:
                        continue
                    self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode())
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
    return H


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--cams", default="desk", help="보낼 카메라: desk(기본, C270) / face / desk,face")
    p.add_argument("--face", default=None, help="얼굴 카메라 번호 (기본: 이름으로 찾은 LG Camera)")
    p.add_argument("--size", default="1280x720", help="얼굴 영상 크기 (GPU 엔진은 1280x720을 씀). 책상은 640x480 고정")
    p.add_argument("--quality", type=int, default=85, help="JPEG 품질")
    a = p.parse_args()
    token = os.environ.get("CAM_TOKEN", "")
    if a.host not in LOOPBACK and not token:
        print("네트워크로 열려면 CAM_TOKEN을 정하세요 (받는 쪽에는 같은 값을 GAZE_CAM_TOKEN으로)")
        return 2
    w, h = (int(v) for v in a.size.lower().split("x"))
    want = {c.strip() for c in a.cams.split(",") if c.strip()}
    if not want <= {"desk", "face"}:
        print("--cams 는 desk, face 중에서 고르세요")
        return 2
    cams = {}
    if "desk" in want:
        n = desk_cam()
        if n is None:
            print("책상 카메라(C270)를 못 찾았어요. USB를 확인하세요 (v4l2-ctl --list-devices)")
            return 1
        cams["desk"] = Grabber(n, (640, 480), a.quality, desk_flip())   # 웹 물건 상자가 640x480 기준. 뒤집기는 보내기 전에
    if "face" in want:
        cams["face"] = Grabber(int(a.face) if a.face is not None else FACE, (w, h), a.quality)
    for g in cams.values():
        g.start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(cams, token))
    print(f"영상 보내는 중: " + ", ".join(f"http://{a.host}:{a.port}/{k}.mjpg" for k in cams)
          + ("  (토큰 필요)" if token else "") + "\n영상은 저장하지 않습니다. 끝내기: Ctrl+C", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
