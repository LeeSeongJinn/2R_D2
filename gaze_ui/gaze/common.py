"""gaze_select.py와 desk_select.py가 같이 쓰는 부분."""
import os
import time
import cv2
import numpy as np
from eyetrax import GazeEstimator, run_9_point_calibration
from eyetrax.constants import LEFT_EYE_INDICES, RIGHT_EYE_INDICES, MUTUAL_INDICES

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
DESK_CFG = os.path.join(MODELS, "desk_cam.json")      # 이 PC의 책상 카메라 설정 (PC마다 다름, git에 안 올라감)


def desk_flip():
    """책상 카메라 뒤집기: "v" 상하, "h" 좌우, "180" 둘 다(거꾸로 단 카메라), "" 그대로.
    GAZE_DESK_FLIP이 있으면 그것, 없으면 models/desk_cam.json의 "flip"."""
    v = os.environ.get("GAZE_DESK_FLIP")
    if v is None:
        try:
            import json
            with open(DESK_CFG, encoding="utf-8") as f:
                v = json.load(f).get("flip", "")
        except (OSError, ValueError):
            v = ""
    v = str(v).strip().lower()
    return {"상하": "v", "좌우": "h", "vh": "180", "hv": "180"}.get(v, v)


def fix_desk(frame, mode):
    """책상 영상을 설정대로 뒤집는다. 물건 상자·책상 점은 모두 뒤집은 영상 기준."""
    if frame is None or not mode:
        return frame
    if mode == "v":
        return cv2.flip(frame, 0)
    if mode == "h":
        return cv2.flip(frame, 1)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    return frame
MODEL = os.path.join(MODELS, "gaze_model_flip.pkl")   # 좌우반전 영상으로 보정한 모델


def is_url(i):
    return isinstance(i, str) and i.startswith(("http://", "https://"))


def find_cam(name, fallback):
    """카메라 이름으로 /dev/videoN 번호를 찾는다. 재부팅하면 번호가 바뀌기 때문.
    못 찾으면 fallback 번호를 쓴다."""
    base = "/sys/class/video4linux"
    try:
        devs = sorted(int(d[5:]) for d in os.listdir(base) if d.startswith("video"))
    except OSError:
        return fallback
    for n in devs:
        try:
            with open(f"{base}/video{n}/name") as f:
                dev_name = f.read()
            with open(f"{base}/video{n}/index") as f:
                first = f.read().strip() == "0"      # 같은 카메라의 첫 장치만 영상
        except OSError:
            continue
        if name.lower() in dev_name.lower() and first:
            return n
    return fallback


def cam_from_env(var, name, fallback):
    """환경변수로 카메라를 바꿀 수 있다. 숫자면 /dev/videoN 번호, 글자면 카메라 이름 일부.
    예) GAZE_FACE_CAM=0   GAZE_FACE_CAM="C920"   (PC를 옮기면 카메라 이름이 달라질 수 있음)"""
    v = os.environ.get(var, "").strip()
    if v.isdigit():
        return int(v)
    if is_url(v):                                      # 다른 PC가 보내는 영상 (cam_stream.py)
        return v
    return find_cam(v or name, fallback)


FACE = cam_from_env("GAZE_FACE_CAM", "LG Camera", 0)   # 얼굴 (노트북에서는 내장 카메라)
DESK = cam_from_env("GAZE_DESK_CAM", "C270", 2)        # 책상


def desk_cam():
    """지금 꽂힌 책상 카메라 번호. 못 찾았거나 얼굴 카메라와 같으면 None.
    DESK는 못 찾으면 2번으로 바뀌는데, 노트북에서는 2번이 얼굴 카메라라 둘이 한 카메라를 서로 차지하게 된다."""
    n = cam_from_env("GAZE_DESK_CAM", "C270", None)
    return None if n is None or n == FACE else n


class MirroredEstimator(GazeEstimator):
    """얼굴 영상을 좌우반전한 뒤 눈 특징을 뽑는다.
    보정(run_9_point_calibration)도 이 함수를 거치므로 보정과 사용이 항상 같은 영상을 본다."""
    def extract_features(self, image):
        return super().extract_features(cv2.flip(image, 1))


class _Tap:
    """얼굴 인식기를 감싸서 마지막 인식 결과(얼굴 점 478개)를 남겨 둔다."""
    def __init__(self, lm):
        self.lm, self.last = lm, None

    def detect_for_video(self, *a, **k):
        self.last = self.lm.detect_for_video(*a, **k)
        return self.last

    def close(self):
        self.lm.close()


HEAD_NAMES = ["yaw", "pitch", "roll", "cx", "cy", "scale"]   # 특징 벡터 끝 6칸

# 입을 벌리거나 입술·볼이 움직이면 같이 움직이는 얼굴 점. 시선과 상관없어서 뺀다.
#   152 턱 끝, 58/288 턱선, 111·117~121·128 / 340·346~350·357 눈 밑 광대(웃거나 말할 때 움직임)
MOUTH_MOVES = {152, 58, 288, 111, 117, 118, 119, 120, 121, 128, 340, 346, 347, 348, 349, 350, 357}
_SUBSET = LEFT_EYE_INDICES + RIGHT_EYE_INDICES + MUTUAL_INDICES   # eyetrax 특징 순서 (점마다 x,y,z 3칸)
KEEP_COLS = np.array([k * 3 + j for k, i in enumerate(_SUBSET) if i not in MOUTH_MOVES for j in range(3)]
                     + [len(_SUBSET) * 3 + j for j in range(3)])            # 끝의 머리 각도 3칸은 유지
FEATURE_VERSION = 2      # 특징 구성이 바뀌면 올림 → 예전 보정은 쓰지 않고 다시 보정


class HeadPoseEstimator(MirroredEstimator):
    """눈 특징 + 머리 자세(방향, 위치, 거리).

    eyetrax 특징은 눈 중심 기준으로 맞춘 값이라 몸을 옆으로 옮기거나 앞뒤로 움직여도
    거의 같아 보인다. 그래서 머리 위치(cx, cy)와 거리(scale: 두 눈 사이 길이, 클수록 가까움)를
    더해 준다. 끝 6칸 = [yaw, pitch, roll, cx, cy, scale]."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self._face_landmarker = _Tap(self._face_landmarker)

    def extract_features(self, image):
        feat, blink = super().extract_features(image)            # 좌우반전 포함
        if feat is None:
            return None, blink
        feat = feat.copy()
        # eyetrax의 roll(실제로는 끄덕임)은 정면일 때 약 ±π라 조금만 움직여도 +π↔-π로 뒤집힌다.
        # 정면이 0이 되도록 옮겨서 값이 연속되게 한다.
        feat[-1] = (feat[-1] + 2 * np.pi) % (2 * np.pi) - np.pi
        feat = feat[KEEP_COLS]                                    # 입·턱·볼 점 빼기
        lm = self._face_landmarker.last.face_landmarks[0]
        l, r = lm[33], lm[263]                                    # 두 눈 바깥 끝
        cx, cy = (l.x + r.x) / 2, (l.y + r.y) / 2
        scale = ((r.x - l.x) ** 2 + (r.y - l.y) ** 2) ** 0.5
        return np.concatenate([feat, [cx, cy, scale]]), blink


def load_estimator(calib=False):
    """저장된 보정을 읽고, 없거나 calib=True면 9점 보정을 새로 한다."""
    est = MirroredEstimator()
    if os.path.exists(MODEL) and not calib:
        est.load_model(MODEL)
        return est
    run_9_point_calibration(est, camera_index=FACE)
    if not hasattr(est.model.scaler, "mean_"):        # 보정이 중간에 끊김
        raise SystemExit("보정이 끝나지 않았어요. 다시 실행하세요")
    est.save_model(MODEL)
    return est


class NetCam:
    """다른 PC가 cam_stream.py로 보내는 영상(multipart MJPEG)을 cv2.VideoCapture처럼 읽는다.
    받는 스레드가 최신 한 장만 들고 있어서, 시선 계산이 느려도 옛 장면이 쌓이지 않는다 (지연이 늘지 않음).
    read()는 새 장면이 올 때까지 최대 2초 기다린다. 영상은 메모리에만 둔다."""

    def __init__(self, url, token=None):
        import threading
        self.url, self.token = url, os.environ.get("GAZE_CAM_TOKEN", "") if token is None else token
        self.frame, self.seq, self.got, self.size = None, 0, 0, (0, 0)
        self.cond, self.alive, self.error = threading.Condition(), True, None
        threading.Thread(target=self._run, daemon=True).start()
        with self.cond:                                # 첫 장면을 잠깐 기다려 isOpened()가 맞게
            self.cond.wait_for(lambda: self.seq or self.error, 5)

    def _run(self):
        import urllib.request
        while self.alive:
            try:
                req = urllib.request.Request(self.url, headers={"X-Cam-Token": self.token} if self.token else {})
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.error = None
                    while self.alive:
                        line = r.readline()
                        if not line:
                            break
                        if not line.startswith(b"--"):
                            continue
                        n = 0
                        while (h := r.readline().strip()):
                            if h.lower().startswith(b"content-length:"):
                                n = int(h.split(b":", 1)[1])
                        if n <= 0:
                            continue
                        img = cv2.imdecode(np.frombuffer(r.read(n), np.uint8), cv2.IMREAD_COLOR)
                        if img is None:
                            continue
                        with self.cond:
                            self.frame, self.seq = img, self.seq + 1
                            self.size = (img.shape[1], img.shape[0])
                            self.cond.notify_all()
            except Exception as e:                     # noqa: BLE001 — 끊기면 1초 뒤 다시 붙는다
                with self.cond:
                    self.error = f"{type(e).__name__}: {e}"
                    self.cond.notify_all()
                time.sleep(1)

    def isOpened(self):
        return self.alive and self.seq > 0

    def read(self):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != self.got or not self.alive, 2.0)
            if self.seq == self.got:
                return False, None
            self.got = self.seq
            return True, self.frame.copy()

    def set(self, *_):                                 # 크기·형식은 보내는 쪽(cam_stream.py --size)에서 정한다
        return False

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: self.size[0], cv2.CAP_PROP_FRAME_HEIGHT: self.size[1]}.get(prop, 0)

    def release(self):
        self.alive = False


def capture(i):
    """번호면 이 PC의 카메라, http 주소면 다른 PC가 보내는 영상."""
    return NetCam(i) if is_url(i) else cv2.VideoCapture(i)


def open_cam(i):
    if is_url(i):
        c = NetCam(i)
        if not c.isOpened():
            raise SystemExit(f"영상 주소 {i} 에서 받지 못했어요 ({c.error or '시간 초과'}). 보내는 PC에서 cam_stream.py가 켜져 있는지 확인하세요")
        return c
    c = cv2.VideoCapture(i, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not c.isOpened():
        raise SystemExit(f"카메라 {i}번이 안 열려요. two_cams.py로 번호를 확인하세요")
    return c
