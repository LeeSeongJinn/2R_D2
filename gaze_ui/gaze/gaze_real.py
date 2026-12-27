"""화면이 아니라 책상 위 실제 물건을 3초 바라봐서 고르고, 예/아니오 카드를 봐서 답한다.
gaze_desk.py와 같은 폴더에 두고 실행한다. 물건은 웹 화면에서 등록한 것(예: 휴지)을 쓴다.

python gaze_real.py --setup --calib --test   처음: 책상 점 클릭, 시선 보정, 정확도 재기
python gaze_real.py --calib --test           C270은 그대로, 사람만 다시 앉았을 때
python gaze_real.py                          실제 선택 (로봇 없이 고른 결과만 출력)
GAZE_ROBOT_URL=http://로봇PC:8765 GAZE_ROBOT_TOKEN=... python gaze_real.py
                                             "예"면 로봇 서버(bedside_robot/handover/tools/serve_robot.py --pick-only)에 보냄

책상에 붙일 점 9개 (환자가 앉은 자리에서 본 모습, 기본 가로 45cm x 세로 45cm, 눈 55cm 앞·60cm 위. 2026-12-24 실측)
    1(예 카드)   2   3(아니오 카드)    <- 먼 쪽
    4            5   6
    7            8   9                 <- 환자 쪽
좌표는 7번 점이 (0, 0), 오른쪽이 x, 먼 쪽이 y, 단위 cm.

키: SPACE 시작, C 5번 점으로 어긋남 바로잡기, Y/N 보호자가 대신 답하기, ESC 종료
로봇이 움직이는 동안: S 또는 SPACE 바로 멈춤, ESC 멈추고 끝냄. 이 멈춤은 물리 비상정지를 대신하지 않는다.
"""
import argparse, json, os, pickle, random, shutil, subprocess, sys, time
from collections import deque

import cv2
import numpy as np

from common import DESK, FACE, MODELS
from gaze_desk import GREEN, ITEMS, WHITE, YELLOW, Desk, open_cam, write

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web"))   # robot_link, engines
from robot_link import RobotLink  # noqa: E402
import publish  # noqa: E402

# 물건 가운데의 높이(cm). 키 큰 물건은 시선이 물건 뒤쪽 책상에 닿으므로 꼭 필요하다
HEIGHT = {"cup": 5, "bottle": 10, "eyeglasses": 2, "tissue box": 5,
          "cell phone": 0.5, "remote control": 1,
          "휴지": 5, "티슈": 5, "곽티슈": 5, "화장지": 5, "컵": 5, "물통": 10, "안경": 2}   # 웹에서 등록한 이름
CARD_HEIGHT = 7      # 세워 둔 예/아니오 카드 가운데 높이(cm)
ALIGN_MAX = 8.0      # 가운데 점으로 바로잡을 때 이보다 크게 어긋나면 고치지 않는다 (임시값, 실제 얼굴로 확인 전. web/flow.py 맞추기와 같은 값)
SETUP = os.path.join(MODELS, "gaze_real_setup.json")
# 실제 물건 보기에 쓸 수 있는 시선 엔진. 화면 좌표를 직접 기억하는 kkrausse는 뺀다.
# mobilegaze·gaze3d는 사람이 주변 사물을 보는 영상(Gaze360 등)으로 학습해서 아래·옆을 크게 보는 책상 보기에 맞다
REAL_ENGINES = ("mobilegaze_resnet34", "gazetorch_mobilenet", "mobilegaze", "eyetrax", "gaze3d", "gazetorch_vit", "unigaze")
# 같은 엔진의 다른 크기: 이름 → (웹 엔진, 옵션). 보정 파일도 이름별로 따로
ENGINE_ALIAS = {"mobilegaze_resnet34": ("mobilegaze", {"mg_model": "resnet34"})}   # Gaze360 오차 11.33° (mobilenetv2 13.07°), CPU 84ms


def model_path(engine):
    """엔진마다 보정 파일을 따로 둔다 (eyetrax는 예전 이름 그대로)."""
    return os.path.join(MODELS, "gaze_real_model.pkl" if engine == "eyetrax" else f"gaze_real_model_{engine}.pkl")
WIN = "real desk"
LIMIT = 8.0          # 시선이 물건에서 이 각도(도) 안이면 그 물건으로 인정
APART = 7.0          # 물건끼리, 물건과 카드가 이 각도보다 가까우면 헷갈린다
RED = (0, 0, 255)
ROBOT_NAME = {"idle": "기다리는 중", "working": "가져오는 중", "handover": "건네주는 중", "stopping": "멈추는 중",
              "stopped": "멈춤", "error": "멈춤(오류)"}


ZOOM = [1.8]          # 보여 주기만 키우는 배율 (--zoom). 카메라와 좌표는 640x480 그대로


FACE_PANEL = [None]   # 얼굴 카메라 옆 화면을 만드는 함수 (높이 → 영상). None이면 책상만
LAST = [None]         # 마지막으로 보여 준 책상 화면 (얼굴만 새로 그릴 때)


def show(img):
    """책상 화면(왼쪽)과 얼굴 카메라(오른쪽)를 붙여 ZOOM배로 키워 보여 준다.
    얼굴은 오른쪽에 붙으므로 책상 화면의 클릭 좌표는 그대로다. 창 설정(Wayland·Qt)에 상관없이 직접 키운다."""
    LAST[0] = img
    if FACE_PANEL[0] is not None:
        img = np.hstack([img, FACE_PANEL[0](img.shape[0])])
    z = ZOOM[0]
    cv2.imshow(WIN, img if z == 1 else cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_LINEAR))


def refresh():
    """책상 화면은 그대로 두고 얼굴 카메라만 새로 그린다 (보정 중 한 점을 보는 동안)."""
    if FACE_PANEL[0] is not None and LAST[0] is not None:
        show(LAST[0])


def say(text, wait=True):
    """환자는 화면을 안 보므로 소리로 안내한다. wait면 말이 끝날 때까지 기다린다.
    로봇이 움직이는 동안에는 wait=False로 불러 멈춤 키를 막지 않는다."""
    print("[안내]", text, flush=True)
    if shutil.which("spd-say"):
        if not wait:
            subprocess.Popen(["spd-say", "-l", "ko", text])
            return
        try:
            subprocess.run(["spd-say", "-w", "-l", "ko", text], timeout=10)
        except subprocess.TimeoutExpired:
            pass


class Table:
    """책상 cm 좌표, C270 화면 좌표, 눈에서 본 각도를 서로 바꾼다."""

    def __init__(self, grid, eye, corners):
        self.grid, self.eye_arg, self.corners = grid, eye, corners
        w, d = grid
        self.points = [(x, y) for y in (d, d / 2, 0) for x in (0, w / 2, w)]
        self.cards = [self.points[0], self.points[2]]          # 예, 아니오
        self.eye = np.array([w / 2, -eye[0], eye[1]], float)   # 눈은 책상 가운데 앞
        if corners:
            cm = np.float32([self.points[i] for i in (0, 2, 8, 6)])
            self.to_cm = cv2.getPerspectiveTransform(np.float32(corners), cm)
            self.to_px = np.linalg.inv(self.to_cm)

    def cm(self, u, v):
        return cv2.perspectiveTransform(np.float32([[[u, v]]]), self.to_cm)[0, 0].tolist()

    def px(self, x, y):
        u, v = cv2.perspectiveTransform(np.float32([[[x, y]]]), self.to_px)[0, 0]
        return int(np.clip(u, -9999, 9999)), int(np.clip(v, -9999, 9999))

    def angle(self, x, y, z=0.0):
        """눈에서 (x, y, z)를 보는 (좌우, 위아래) 각도."""
        dx, dy, dz = np.array([x, y, z]) - self.eye
        return np.degrees([np.arctan2(dx, dy), np.arctan2(dz, np.hypot(dx, dy))])

    def hit(self, ang):
        """그 각도로 볼 때 시선이 닿는 책상 위치(cm)."""
        yaw, pitch = np.radians([ang[0], min(ang[1], -5)])
        r = self.eye[2] / np.tan(-pitch)
        return self.eye[0] + r * np.sin(yaw), self.eye[1] + r * np.cos(yaw)


def apart(a, b):
    """두 시선 방향 사이의 각도."""
    (y1, p1), (y2, p2) = np.radians(a), np.radians(b)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(y1 - y2)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def kabsch(A, B, w=None):
    """A의 단위 벡터들을 B에 가장 잘 맞추는 회전 R (R @ a ≈ b)."""
    w = np.ones(len(A)) if w is None else w
    U, _, Vt = np.linalg.svd((A * w[:, None]).T @ B)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def vec_angles(D):
    """책상 좌표 방향 (x 오른쪽, y 먼 쪽, z 위) → (좌우, 위아래) 도. Table.angle과 같은 정의."""
    D = np.atleast_2d(D)
    return np.degrees(np.c_[np.arctan2(D[:, 0], D[:, 1]), np.arctan2(D[:, 2], np.hypot(D[:, 0], D[:, 1]))])


def angles_vec(a):
    y, p = np.radians(a[:, 0]), np.radians(a[:, 1])
    return np.c_[np.cos(p) * np.sin(y), np.cos(p) * np.cos(y), np.sin(p)]


class EngineEstimator:
    """웹 시선 엔진(web/engines.py)을 eyetrax GazeEstimator와 같은 모양으로 감싼다.

    3D로 맞춘다 (고개를 움직여도 맞도록):
      엔진은 얼굴 카메라 기준의 시선 방향 g와 눈 위치 e(mm)를 낸다.
      1) 회전 R: 보정 점 9개에서 'R @ g'가 '눈 → 점' 방향과 가장 잘 맞도록 (Kabsch). 카메라가 어떻게 놓였는지가 여기 들어간다
      2) 각도 보정: 모델이 큰 각도를 덜 내는 경향(사람마다 다름)을 (좌우, 위아래) 1차식으로 바로잡는다 (단위행렬 쪽으로 당김)
      3) 쓸 때: 지금 눈 위치 = 보정 때 눈 위치 + R @ (e - 보정 때 평균 e). 그 자리에서 시선 직선이 책상(z=0)에 닿는 점을
         보정 때 눈 위치에서 본 각도로 바꿔 돌려준다 → 나머지 코드(물건 각도 비교)는 그대로 쓴다
    고개를 옆으로 옮기거나 돌려도 2)의 각도 보정만 사람에 맞춘 것이고, 위치·회전은 직접 계산하므로 덜 틀어진다."""
    VERSION = 2
    PULL = 0.3                                         # 2)를 단위행렬 쪽으로 당기는 세기 (점이 적어 과하게 맞추지 않게)

    def __init__(self, name):
        import argparse as _ap
        import engines
        p = _ap.ArgumentParser()
        engines.add_args(p)
        base, opts = ENGINE_ALIAS.get(name, (name, {}))
        ea = p.parse_args([])
        for k, v in opts.items():
            setattr(ea, k, v)
        self.name, self.eng = name, engines.ENGINES[base](ea)
        if hasattr(self.eng, "blink"):                 # 책상을 내려다보면 눈이 가늘어진다 → eyetrax처럼 깜빡임 기준 0.85 → 0.6
            self.eng.blink = engines.Blink(0.6)
        self.cam_size = getattr(self.eng, "cam_size", None)
        self.table, self.geo = None, None
        self.head = None                               # 지금 고개 [좌우, 위아래] 도. 얼굴이 없거나 엔진이 주지 않으면 None

    def extract_features(self, frame):
        """(특징, 깜빡임). 얼굴이 없으면 (None, False). 특징 [2:5] 시선 방향, [5:8] 눈 위치(m) — engines.dir_feat"""
        self.head = None
        o = self.eng.step(frame)
        if not o.face:
            return None, False
        pose = getattr(o, "pose", None)
        self.head = None if pose is None else np.degrees(pose[:2]).tolist()
        if o.blink or o.feat is None:
            return np.zeros(1), True
        return np.asarray(o.feat, float), False

    @staticmethod
    def split(X):
        X = np.atleast_2d(X)
        g = X[:, 2:5] / np.linalg.norm(X[:, 2:5], axis=1, keepdims=True)
        return g, X[:, 5:8] * 100                       # 눈 위치 m → cm

    FLIPS = ((1, 1), (-1, 1), (-1, -1), (1, -1))      # (시선 x 부호, 눈 위치 x 부호)

    def train(self, X, Y):
        """Y는 보정 때 눈 위치(table.eye)에서 본 책상 점 각도. 책상 위(z=0) 점이므로 점 위치로 되돌릴 수 있다.
        카메라가 좌우를 뒤집어 보내거나 모델의 좌우 부호가 반대면 회전으로는 못 맞추므로, 좌우를 뒤집은 경우도 맞춰 보고 잘 맞는 쪽을 쓴다."""
        g, e = self.split(X)
        T = np.array([[*self.table.hit(y), 0.0] for y in Y])
        best = None
        for f in self.FLIPS:
            geo = self._fit(g * [f[0], 1, 1], e * [f[1], 1, 1], T)
            self.geo = {**geo, "flip": np.array(f, float)}
            res = float(np.mean([apart(a, b) for a, b in zip(self.predict(X), Y)]))
            if best is None or res < best[0]:
                best = (res, self.geo)
        self.geo = best[1]

    def _fit(self, g, e, T):
        E, e0 = self.table.eye, e.mean(axis=0)
        R = np.eye(3)
        for _ in range(3):                             # 눈 위치가 R에 따라 조금 바뀌므로 몇 번 되풀이
            Ei = E + (e - e0) @ R.T
            U = T - Ei
            U /= np.linalg.norm(U, axis=1, keepdims=True)
            R = kabsch(g, U)
        a, b = vec_angles(g @ R.T), vec_angles(U)
        # b ≈ A a + c 를 단위행렬 쪽으로 당겨서 푼다
        n, lam = len(a), self.PULL * len(a)
        M = np.c_[a, np.ones(n)]
        lhs = M.T @ M + lam * np.diag([1, 1, 0])
        rhs = M.T @ b + lam * np.vstack([np.eye(2), np.zeros((1, 2))])
        W = np.linalg.solve(lhs, rhs)                  # 3x2: [A^T; c]
        return {"R": R, "e0": e0, "W": W, "E": E.copy()}

    def predict(self, X):
        g, e = self.split(X)
        G = self.geo
        g, e = g * [G["flip"][0], 1, 1], e * [G["flip"][1], 1, 1]
        Ei = G["E"] + (e - G["e0"]) @ G["R"].T           # 지금 눈 위치 (책상 cm)
        a = np.c_[vec_angles(g @ G["R"].T), np.ones(len(g))] @ G["W"]
        a[:, 1] = np.minimum(a[:, 1], -5)              # 책상 위에 닿도록 (Table.hit과 같음)
        D = angles_vec(a)
        t = -Ei[:, 2] / D[:, 2]
        hit = Ei + t[:, None] * D                      # 시선이 책상에 닿는 점
        return vec_angles(np.c_[hit[:, :2], np.zeros(len(hit))] - G["E"])   # 보정 때 눈 위치에서 본 각도

    def save_model(self, path):
        with open(path, "wb") as f:
            pickle.dump({"version": self.VERSION, "engine": self.name,
                         "geo": {k: np.asarray(v).tolist() for k, v in self.geo.items()}}, f)

    def load_model(self, path):
        with open(path, "rb") as f:                    # 이 프로그램이 저장한 보정 파일만 읽는다 (숫자 목록만 들어 있음)
            d = pickle.load(f)
        if d.get("engine") != self.name or d.get("version") != self.VERSION:
            raise ValueError("다른 엔진이나 예전 판의 보정 파일이에요. --calib로 다시 보정하세요")
        self.geo = {k: np.array(v) for k, v in d["geo"].items()}


class Gaze:
    """얼굴 웹캠에서 시선 각도를 얻는다. read()는 (상태, 각도)."""

    expression = None                                  # 표정 알림 (--expression)

    def __init__(self, cam, engine="eyetrax"):
        self.engine = engine
        if engine == "eyetrax":
            from eyetrax import GazeEstimator
            # 내려다보면 눈이 가늘어져 깜빡임으로 오해하므로 기준을 0.8에서 0.6으로 낮춘다
            self.est = GazeEstimator(blink_threshold_ratio=0.6)
            self.sec, self.window = 1.5, 0.3
        else:
            self.est = EngineEstimator(engine)
            self.sec, self.window = 2.0, 0.5           # 모델이 느려서(CPU 약 9장/초) 모으는 시간·중앙값 창을 늘린다
        self.cap = open_cam(cam)
        size = getattr(self.est, "cam_size", None)
        if size:                                       # 얼굴이 작게 찍히지 않도록 엔진이 쓰는 크기로
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.model = model_path(engine)
        self.shift = np.zeros(2)
        self.recent = deque()

    def feature(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("얼굴 웹캠 영상을 읽지 못했어요")
        self.last = frame                              # 화면에 같이 띄우기만 한다 (저장 안 함)
        if self.expression:
            self.expression.feed(frame)
        feat, blink = self.est.extract_features(frame)
        self.state = "noface" if feat is None else "blink" if blink else "ok"
        return feat, blink

    def panel(self, h):
        """얼굴 카메라 화면 (거울처럼 좌우 반전, 4:3으로 가운데 자름). 테두리: 초록 시선 잡힘, 노랑 눈 감음, 빨강 얼굴 없음."""
        w = h * 4 // 3
        f = getattr(self, "last", None)
        if f is None:
            img = np.zeros((h, w, 3), np.uint8)
        else:
            fh, fw = f.shape[:2]
            cw = min(fw, fh * 4 // 3)
            img = cv2.resize(cv2.flip(f[:, (fw - cw) // 2:(fw + cw) // 2], 1), (w, h))
        st = getattr(self, "state", "noface")
        color = {"ok": GREEN, "blink": YELLOW}.get(st, RED)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, 8)
        word = {"ok": "시선 잡힘", "blink": "눈 감음", "noface": "얼굴이 안 보여요"}[st]
        return write(img, [(f"얼굴 카메라 · {word}", w // 2, 30, 22), ("화면에만 보이고 저장 안 함", w // 2, h - 22, 16)])

    def flush(self):
        """안내 말이 나오는 동안 쌓인 옛날 장면을 버린다."""
        for _ in range(5):
            self.cap.read()
        self.recent.clear()

    def read(self):
        feat, blink = self.feature()
        if feat is None:
            self.recent.clear()
            return "noface", None
        if blink:
            return "blink", None
        now = time.time()
        self.recent.append((now, self.est.predict(np.array([feat]))[0]))
        while now - self.recent[0][0] > self.window:  # 중앙값으로 떨림 줄이기 (eyetrax 0.3초, 엔진 0.5초)
            self.recent.popleft()
        return "ok", np.median([a for _, a in self.recent], axis=0) + self.shift

    def stare(self, sec=None):
        """한 점을 보는 동안의 눈 모양을 모은다. 처음 0.7초는 눈이 옮겨 가는 시간."""
        sec = sec or self.sec
        self.flush()
        start, feats = time.time(), []
        while time.time() - start < 0.7 + sec:
            feat, blink = self.feature()
            if feat is not None and not blink and time.time() - start > 0.7:
                feats.append(feat)
            refresh()
            if cv2.waitKey(1) & 0xFF == 27:
                raise KeyboardInterrupt
        return feats

    def calibrate(self, table, show):
        X, Y, group = [], [], []
        if hasattr(self.est, "table"):                 # 3D 보정에는 표를 넘긴다
            self.est.table = table
        say("고개는 그대로 두고 눈만 움직여, 말하는 번호의 점을 봐 주세요")
        for i in (4, 0, 2, 6, 8, 1, 3, 5, 7):
            for _ in range(3):
                show(i)
                say(f"{i + 1}번")
                feats = self.stare()
                if len(feats) >= 10:
                    break
                say("눈이 잘 안 보여요. 다시 할게요")
            else:
                sys.exit(f"{i + 1}번 점에서 눈을 찾지 못했어요. 웹캠을 더 낮추고 얼굴을 밝게 해 주세요")
            X += feats
            Y += [table.angle(*table.points[i])] * len(feats)
            group += [i] * len(feats)
        X, Y, group = np.array(X), np.array(Y), np.array(group)
        # 점 하나씩 빼고 학습해서 그 점을 맞혀 보는 자체 점검
        errs = []
        for i in range(9):
            self.est.train(X[group != i], Y[group != i])
            guess = np.median(self.est.predict(X[group == i]), axis=0)
            errs.append(apart(guess, Y[group == i][0]))
        print("보정 점검(도):", " ".join(f"{i + 1}번 {e:.1f}" for i, e in enumerate(errs)),
              f"/ 평균 {np.mean(errs):.1f}")
        if np.mean(errs) > 6:
            print("오차가 커요. 고개를 고정하고 조명을 밝게 한 뒤 다시 보정하는 게 좋아요")
        self.est.train(X, Y)
        self.est.save_model(self.model)
        self.shift[:] = 0
        say("보정이 끝났어요")

    def recenter(self, table):
        """고개가 조금 움직였을 때 5번 점만 보고 어긋난 만큼 옮긴다."""
        say("가운데 5번 점을 봐 주세요")
        feats = self.stare()
        if len(feats) < 10:
            return say("눈이 잘 안 보여요")
        now = np.median(self.est.predict(np.array(feats)), axis=0)
        center = table.angle(*table.points[4])
        if apart(center, now) > ALIGN_MAX:              # 딴 곳을 봤거나 웹캠·책상이 움직인 것. 고치지 않는다
            print(f"바로잡지 않음: 가운데 점에서 {apart(center, now):.1f}도 (한도 {ALIGN_MAX}도)", flush=True)
            say("웹캠이나 책상이 움직였는지 직원이 확인해 주세요")
            return False
        self.shift = center - now
        print(f"시선 맞추기: 좌우 {self.shift[0]:+.1f}도, 위아래 {self.shift[1]:+.1f}도", flush=True)
        say("맞췄어요")
        return True


def click_corners(desk, grid, eye):
    """C270 화면에서 1, 3, 9, 7번 점을 차례로 클릭해 책상 좌표를 맞춘다."""
    clicks = []
    cv2.setMouseCallback(WIN, lambda e, x, y, *_: e == cv2.EVENT_LBUTTONDOWN   # 키운 화면 좌표 → 영상 좌표
                         and len(clicks) < 4 and x / ZOOM[0] < 640           # 오른쪽 얼굴 화면 클릭은 무시
                         and clicks.append((round(x / ZOOM[0]), round(y / ZOOM[0]))))
    names = ["1번(먼 왼쪽)", "3번(먼 오른쪽)", "9번(환자 쪽 오른쪽)", "7번(환자 쪽 왼쪽)"]
    table = None
    while True:                                          # 실시간 C270 화면 위에 클릭한 점을 그린다
        base = desk.live()
        n = len(clicks)
        title = ([f"{names[n]} 점을 클릭하세요", "왼쪽/오른쪽은 환자 기준"] if n < 4 else
                 ["번호가 실제 점 위에 있으면 ENTER", "아니면 R (다시 클릭)"])
        texts = [(t, base.shape[1] // 2, 28 + 32 * k, 24) for k, t in enumerate(title)]
        if n == 4:
            if table is None:
                table = Table(grid, eye, list(clicks))
            texts += [(str(i + 1), *table.px(*p), 30) for i, p in enumerate(table.points)]
        img = write(base, texts)
        for i, c in enumerate(clicks):
            cv2.circle(img, c, 5, GREEN, -1)
            if i:
                cv2.line(img, clicks[i - 1], c, GREEN, 1)
        if n == 4:
            cv2.line(img, clicks[3], clicks[0], GREEN, 1)
        show(img)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            raise KeyboardInterrupt
        if key in (ord("r"), ord("R")):
            clicks.clear()
            table = None
        if key in (10, 13) and n == 4:
            cv2.setMouseCallback(WIN, lambda *_: None)
            return table


def look(desk, table):
    """책상을 찍어 물건마다 책상 위치와 시선 각도를 붙인다. 환자 기준 왼쪽부터."""
    frame = desk.shoot()
    items, skipped = [], []
    cards = [table.angle(*c, CARD_HEIGHT) for c in table.cards]
    w, d = table.grid
    for name, (a, b, c, e) in desk.find(frame):
        # 상자 맨 아래에서 조금 올라간 곳이 물건이 책상에 닿은 자리의 가운데
        x, y = table.cm((a + c) / 2, e - min((c - a) / 4, (e - b) / 2))
        ang = table.angle(x, y, HEIGHT.get(name, 4))
        ok = -10 < x < w + 10 and -10 < y < d + 10 and min(apart(ang, k) for k in cards) > APART
        (items if ok else skipped).append(
            {"name": name, "box": (a, b, c, e), "xy": (x, y), "angle": ang})
    return frame, sorted(items, key=lambda i: i["xy"][0]), skipped


def draw(frame, table, items, skipped, title, target=None):
    """보호자가 보는 화면. 환자는 볼 필요가 없다."""
    texts = [(title, frame.shape[1] // 2, 30, 26)]
    img = frame.copy()
    for n, it in enumerate(items):
        a, b, c, d = it["box"]
        cv2.rectangle(img, (a, b), (c, d), GREEN if n == target else WHITE, 3)
        texts.append((f"{n + 1} {ITEMS[it['name']]}", (a + c) // 2, max(b - 20, 75), 26))
    for it in skipped:
        a, b, c, d = it["box"]
        cv2.rectangle(img, (a, b), (c, d), RED, 2)
        texts.append(("제외(범위 밖/카드 옆)", (a + c) // 2, max(b - 20, 75), 22))
    for word, card in zip(("예", "아니오"), table.cards):
        texts.append((word, *table.px(*card), 26))
    close = [f"{i + 1}번과 {j + 1}번" for i in range(len(items)) for j in range(i)
             if apart(items[i]["angle"], items[j]["angle"]) < APART]
    if close:
        texts.append((", ".join(close) + "이 너무 가까워요. 좌우로 더 띄워 주세요",
                      frame.shape[1] // 2, frame.shape[0] - 30, 26))
    return write(img, texts)


def dwell(gaze, table, base, targets, hold, limit, timeout, keys=""):
    """hold초 바라본 대상의 (번호, 시선 각도). 시간 초과는 (None, None), 키는 (글자, None)."""
    gaze.flush()
    score, seen = np.zeros(len(targets)), deque()        # seen: (시각, 각도)
    start = last = time.time()
    blink_from = None
    while True:
        state, ang = gaze.read()
        now = time.time()
        dt, last = min(now - last, 0.2), now
        blink_from = (blink_from or now) if state == "blink" else None
        cur = None
        if state == "ok":
            seen.append((now, ang))
            while now - seen[0][0] > hold:                   # 고르는 데 쓴 마지막 hold초만 (눈이 옮겨 오는 동안은 뺌)
                seen.popleft()
            far = [apart(ang, t) for t in targets]
            if far and min(far) < limit:
                cur = int(np.argmin(far))
        if blink_from is None or now - blink_from > 0.5:     # 짧은 깜빡임은 봐준다
            for i in range(len(targets)):                    # 보면 차오르고, 딴 데 보면 줄어든다
                score[i] = max(0, score[i] + (dt if i == cur else -dt))
        img = base.copy()
        if state == "ok":
            cv2.circle(img, table.px(*table.hit(ang)), 14, (255, 0, 255), 3)
        if state == "noface":
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), RED, 12)
        full = score.max(initial=0) / hold
        cv2.rectangle(img, (0, 58), (int(img.shape[1] * min(full, 1)), 66), YELLOW, -1)
        show(img)
        key = chr(cv2.waitKey(1) & 0xFF).lower()
        if key == "\x1b":
            raise KeyboardInterrupt
        if key in keys:
            return key, None
        if full >= 1:
            return int(score.argmax()), (np.median([a for _, a in seen], axis=0) if seen else None)
        late = now - start                                   # 차오르는 중이면 최대 2배까지
        if late > timeout * 2 or late > timeout and full < 0.3:
            return None, None


def confirm(gaze, table, base, item, hold=2.0):
    """예 카드를 봤을 때만 True. 물건을 계속 보고 있거나 15초 답이 없으면 False."""
    say(f"{ITEMS[item['name']]}, 이걸 가져다드릴까요? 예 카드나 아니오 카드를 봐 주세요")
    # 고른 물건도 후보에 넣어, 물건을 계속 보는 것이 '예'로 잡히지 않게 한다
    targets = [table.angle(*c, CARD_HEIGHT) for c in table.cards] + [item["angle"]]
    end = time.time() + 15
    while time.time() < end:
        got, _ = dwell(gaze, table, base, targets, hold, LIMIT, max(end - time.time(), 0.1), "yn")
        if got != 2:
            return got in (0, "y")
    return False


def wait_start(desk, gaze, table):
    """SPACE를 누를 때까지 책상을 보여 준다. 얼굴 카메라도 같이 보여서 시작 전에 자세를 맞출 수 있다."""
    while True:
        if FACE_PANEL[0] is not None:
            gaze.feature()                                # 얼굴 화면을 새로 (저장 안 함)
        frame = desk.live()
        base = write(frame, [("SPACE 시작   C 어긋남 바로잡기   ESC 종료", frame.shape[1] // 2, 30, 22)])
        show(base)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            raise KeyboardInterrupt
        if key in (ord("c"), ord("C")):
            gaze.recenter(table)
        if key == 32:
            return


# ───────── 로봇 (웹 화면의 "예"와 같은 경로: RobotLink → serve_robot.py) ─────────

def robot_stop(robot, by):
    """멈춤은 못 보내면 다시 보낸다. 그래도 안 되면 비상정지를 누르라고 한다."""
    for _ in range(3):
        d = robot.stop()
        if d.get("ok", True) and "error" not in d:
            print(f"⛔ 로봇 멈춤 ({by})", flush=True)
            return True
        time.sleep(0.2)
    print("⛔ 멈춤을 보내지 못했어요. 비상정지 버튼을 누르세요", flush=True)
    say("멈춤을 보내지 못했어요. 비상정지 버튼을 누르세요", wait=False)
    return False


def follow_robot(robot, desk, label):
    """로봇이 끝날 때까지 상태를 보여 준다. S나 SPACE는 바로 멈춤, ESC는 멈추고 끝냄.
    멈춤·오류로 끝나면 직원이 로봇 터미널에서 확인해 기다림 상태로 돌아올 때까지 기다린다."""
    last, said, t_lost = None, set(), None
    while True:
        d = robot.state()
        if not d.get("connected"):
            t_lost = t_lost or time.time()
            if time.time() - t_lost > 3:
                say("로봇 서버와 연결이 끊겼어요. 직원을 불러 주세요", wait=False)
                print("로봇 서버 연결 끊김:", d.get("error"), flush=True)
                return
        else:
            t_lost = None
        st = d.get("state")
        if st != last:
            last = st
            print("로봇:", ROBOT_NAME.get(st, st), "·", d.get("message", ""), flush=True)
            if st == "handover" and "handover" not in said:
                said.add("handover")
                say("살짝 위로 밀면 놓아요", wait=False)
            if st in ("stopped", "error") and "halt" not in said:
                said.add("halt")
                say("놓았어요. 직원이 확인할 때까지 기다려 주세요" if d.get("result") == "released" else "멈췄어요. 직원이 확인할 때까지 기다려 주세요",
                    wait=False)
        if st == "idle":
            res = d.get("result")
            msg = {"picked": f"{label}를 뽑았어요", "handed": "건네드렸어요", "released": "다 됐어요", "recovered": "다시 고를 수 있어요",
                   "missed": "잘 못 잡았어요. 다시 골라 주세요", "refused": "가져올 수 없어요", "cancelled": "취소했어요"}.get(res)
            if msg:
                say(msg, wait=False)
            return
        img = write(desk.shoot(), [(f"로봇 {ROBOT_NAME.get(st, st)} · {d.get('message', '')}", 320, 35, 24),
                                   ("S / SPACE 멈춤   ESC 멈추고 끝냄", 320, 450, 22)])
        show(img)
        key = cv2.waitKey(100) & 0xFF
        if key in (ord("s"), ord("S"), 32) and st in ("working", "handover"):
            robot_stop(robot, "키")
        if key == 27:
            if st in ("working", "handover", "stopping"):
                robot_stop(robot, "ESC")
            raise KeyboardInterrupt


def robot_send(robot, desk, it):
    """'예'로 고른 물건을 로봇에 보낸다. 로봇 주소가 없으면 출력만."""
    label = ITEMS[it["name"]]
    if not robot.enabled:
        print("선택(로봇 연결 안 함):", label, flush=True)
        return
    d = robot.fetch(label)
    if not d.get("accepted"):
        print("로봇이 받지 않았어요:", d.get("error") or d, flush=True)
        say(d.get("error") or "로봇이 지금 받을 수 없어요")
        return
    say(f"{label}, 가져올게요", wait=False)
    follow_robot(robot, desk, label)


def check_robot(robot, desk):
    """시작할 때 로봇 서버와 이름 맞는지 확인 (웹 대시보드의 로봇 표시와 같은 검사)."""
    if not robot.enabled:
        print("로봇: 연결 안 함 (고른 결과만 출력). 연결하려면 GAZE_ROBOT_URL", flush=True)
        return
    d = robot.state()
    if not d.get("connected"):
        print("로봇 서버에 연결이 안 돼요:", d.get("error"), "— 고르면 보낼 때 다시 시도해요", flush=True)
        return
    have = [n.replace(" ", "") for n in d.get("items", [])]
    mine = [name for name, _ in desk.find(desk.shoot())]
    missing = [n for n in mine if not any(k in n.replace(" ", "") for k in have)]
    print("로봇:", ROBOT_NAME.get(d.get("state"), d.get("state")), "· 로봇이 아는 물건:", ", ".join(d.get("items", [])), flush=True)
    if missing:
        print("로봇에 없는 물건(고르면 거부됨):", ", ".join(missing), flush=True)


def run(desk, gaze, table, hold=3.0, send=print):
    """물건을 고르고 '예'를 받으면 send(물건, 내용)로 보낸다. 로봇 연결은 send만 바꾸면 된다."""
    wait_start(desk, gaze, table)
    while True:
        frame, items, skipped = look(desk, table)
        if not items:
            say("물건을 찾지 못했어요")
            wait_start(desk, gaze, table)
            continue
        base = draw(frame, table, items, skipped, "환자가 물건을 고르는 중")
        say("필요한 물건을 바라봐 주세요")
        pick, ang = dwell(gaze, table, base, [i["angle"] for i in items], hold, LIMIT, 20)
        if pick is None:
            continue                                         # 새로 찍어서 다시
        it = items[pick]
        base = draw(frame, table, items, skipped, f"{ITEMS[it['name']]}: 예/아니오 기다리는 중", pick)
        if not confirm(gaze, table, base, it):
            say("취소했어요")
            continue
        info = json.dumps({"command": "fetch", "name": it["name"], "label": ITEMS[it["name"]],
                           "desk_cm": [round(float(v), 1) for v in it["xy"]],
                           "gaze_cm": [round(float(v), 1) for v in table.hit(ang)] if ang is not None else None,
                           "box": it["box"], "image_size": [frame.shape[1], frame.shape[0]]},
                          ensure_ascii=False)
        send(it, info)
        wait_start(desk, gaze, table)


def test(desk, gaze, table, hold=3.0, rounds=10):
    """말한 물건을 보게 하고 맞게 골랐는지 센다."""
    frame, items, skipped = look(desk, table)
    if len(items) < 2:
        sys.exit(f"쓸 수 있는 물건이 {len(items)}개예요(제외 {len(skipped)}개). 2개 이상 놓아 주세요")
    order = [i % len(items) for i in range(rounds)]          # 물건마다 고르게
    random.shuffle(order)
    hit = miss = 0
    errs = []
    for n, t in enumerate(order):
        base = draw(frame, table, items, skipped, f"시험 {n + 1}/{rounds}", t)
        say(f"왼쪽에서 {t + 1}번째, {ITEMS[items[t]['name']]}")
        got, ang = dwell(gaze, table, base, [i["angle"] for i in items], hold, LIMIT, 15)
        hit += got == t
        miss += got is None
        if ang is not None:
            errs.append(apart(ang, items[t]["angle"]))
    print(f"물건 {len(items)}개, 맞음 {hit}/{rounds}, 못 고름 {miss}, 잘못 고름 {rounds - hit - miss}"
          + (f", 평균 오차 {np.mean(errs):.1f}도" if errs else ""))
    return hit


def cam_name(n):
    """/dev/videoN의 카메라 이름 (없으면 빈 글자)."""
    try:
        with open(f"/sys/class/video4linux/video{n}/name") as f:
            return f.read().strip()
    except (OSError, TypeError):
        return ""


def check_cams(face, desk):
    """책상 카메라가 C270이 아니면(못 찾아서 노트북 카메라로 바뀌는 경우) 멈춘다. 어떤 카메라를 쓰는지 출력."""
    fn, dn = cam_name(face), cam_name(desk)
    where = lambda n, name: (f"{n} (다른 PC가 보내는 영상)" if isinstance(n, str) and n.startswith("http")  # noqa: E731
                             else f"/dev/video{n} {name or '(없음)'}")
    print(f"얼굴 카메라: {where(face, fn)}   책상 카메라: {where(desk, dn)}", flush=True)
    if face == desk:
        sys.exit("얼굴과 책상이 같은 카메라예요. C270이 꽂혀 있는지 확인하거나 --desk 번호를 정해 주세요")
    want = os.environ.get("GAZE_DESK_CAM", "").strip()
    remote = isinstance(desk, str) and desk.startswith("http")
    if not want and not remote and "c270" not in dn.lower():
        sys.exit(f"책상 카메라(C270)를 못 찾았어요 (지금 {dn or '없음'}). USB를 다시 꽂거나, "
                 "다른 카메라를 쓰려면 GAZE_DESK_CAM=이름 또는 --desk 번호로 정해 주세요\n"
                 "  카메라 목록: v4l2-ctl --list-devices")


def dots_image(frame, table, title, goal=None):
    """책상 영상 위에 점 번호를 쓴다. goal 점은 초록 원."""
    img = frame.copy()
    if goal is not None:
        cv2.circle(img, table.px(*table.points[goal]), 18, GREEN, 3)
    return write(img, [(title, frame.shape[1] // 2, 30, 24)] +
                 [(str(i + 1), *table.px(*pt), 24) for i, pt in enumerate(table.points)])


def test_dots(desk, gaze, table, hold=2.0, rounds=18):
    """물건 없이 책상 점 9개로 시선 시험. 말한 번호의 점을 hold초 보면 가장 가까운 점이 골라진다.
    점마다 2번(섞어서). 맞힘, 못 고름, 점마다 각도 오차를 출력한다."""
    targets = [table.angle(*pt) for pt in table.points]
    near = min(apart(targets[i], targets[j]) for i in range(9) for j in range(i))
    print(f"점 사이 가장 가까운 각도 {near:.1f}도 (이보다 오차가 작아야 구분돼요)", flush=True)
    order = [i % 9 for i in range(rounds)]
    while True:
        random.shuffle(order)
        if all(order[k] != order[k - 1] for k in range(1, len(order))):
            break
    hit = miss = 0
    errs = {i: [] for i in range(9)}
    for n, t in enumerate(order):
        base = dots_image(desk.shoot(), table, f"점 시험 {n + 1}/{rounds}", t)
        say(f"{t + 1}번 점")
        got, ang = dwell(gaze, table, base, targets, hold, LIMIT, 12)
        hit += got == t
        miss += got is None
        if ang is not None:
            errs[t].append(apart(ang, targets[t]))
        print(f"  {n + 1:2d}. {t + 1}번 → " + ("못 고름" if got is None else f"{got + 1}번" + (" ✓" if got == t else " ✗"))
              + (f"  (오차 {errs[t][-1]:.1f}도)" if ang is not None else ""), flush=True)
    every = [e for v in errs.values() for e in v]
    print(f"\n점 시험: 맞음 {hit}/{rounds}, 못 고름 {miss}, 잘못 고름 {rounds - hit - miss}"
          + (f", 평균 오차 {np.mean(every):.1f}도" if every else ""))
    print("점별 평균 오차(도): " + " ".join(f"{i + 1}번 {np.mean(v):.1f}" if v else f"{i + 1}번 -" for i, v in errs.items()))
    say(f"{rounds}번 중 {hit}번 맞았어요")
    return hit


def view(desk, gaze, table):
    """실시간 책상 화면에 지금 시선이 닿는 곳(보라색 원)과 가장 가까운 점·오차를 보여 준다. C 5번 점으로 바로잡기, ESC 끝."""
    targets = [table.angle(*pt) for pt in table.points]
    gaze.flush()
    while True:
        st, ang = gaze.read()
        frame = desk.live()
        if st == "ok":
            far = [apart(ang, t) for t in targets]
            k = int(np.argmin(far))
            title = f"가장 가까운 점 {k + 1}번 ({far[k]:.1f}도)   C 바로잡기  ESC 끝"
        else:
            title = {"noface": "얼굴이 안 보여요", "blink": "눈 감음"}[st] + "   C 바로잡기  ESC 끝"
        img = dots_image(frame, table, title)
        if st == "ok":
            cv2.circle(img, table.px(*table.hit(ang)), 14, (255, 0, 255), 3)
        show(img)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            return
        if key in (ord("c"), ord("C")):
            gaze.recenter(table)


def covering(items, table):
    """책상 가운데 점(5번)을 가린 물건 이름. 없으면 ""."""
    u, v = table.px(*table.points[4])
    return next((i["name"] for i in items
                 if i["box"][0] - 10 < u < i["box"][2] + 10 and i["box"][1] - 10 < v < i["box"][3] + 10), "")


def publish_loop(desk, gaze, table, url, every=0.2, clock=time.monotonic, align=False):
    """지금 보는 물건 이름과 시선 직선을 계속 보낸다 ("저거 줘"는 로봇 쪽 음성이 듣는다). 예/아니오 카드는 안 쓴다. R 물건 다시 찍기, C 어긋남 바로잡기, ESC 끝.
    align: 처음에 가운데 점(5번)을 보게 해서 그 사람에 맞춘다 (C 키와 같은 계산). 가운데 점이 가려졌으면 건너뛰고 알린다."""
    def shoot():
        frame, items, skipped = look(desk, table)
        w, d = table.grid                                 # 카드 옆이라 빠진 물건은 도로 넣는다. 책상 밖만 뺀다
        items += [i for i in skipped if -10 < i["xy"][0] < w + 10 and -10 < i["xy"][1] < d + 10]
        for i in items:
            if i["name"] not in HEIGHT:
                print(f"{i['name']}의 높이를 몰라 4cm로 봅니다 (HEIGHT에 넣어 주세요)", flush=True)
        return frame, items
    frame, items = shoot()
    if align:
        hide = covering(items, table)
        if hide:
            say(f"가운데 점이 {hide}에 가려져 있어요. 옆으로 옮기고 R을 누른 뒤 C로 맞춰 주세요")
        else:
            gaze.recenter(table)
    gaze.flush()
    sent, was = -every, None
    while True:
        st, ang = gaze.read()
        name = publish.looked_name(ang, items, LIMIT, apart) if st == "ok" else ""
        if st != "blink" and clock() - sent >= every:     # 깜빡임은 보내지 않는다. 이어서 본 것으로 친다
            sent = clock()
            ok = publish.send(url, name, **(publish.line(ang, table.eye) if st == "ok" else {}))
            if ok != was:
                was = ok
                print("시선을 보내는 중" if ok else f"gaze 노드에 못 보냄: {url}", flush=True)
        img = frame.copy()
        for i in items:
            a, b, c, e = i["box"]
            cv2.rectangle(img, (a, b), (c, e), GREEN if i["name"] == name else WHITE, 3)
        if st == "ok":
            cv2.circle(img, table.px(*table.hit(ang)), 14, (255, 0, 255), 3)
        show(write(img, [("보는 중: " + (name or "없음") + "   R 다시 찍기  C 바로잡기  ESC 끝", img.shape[1] // 2, 30, 24)]))
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            return
        if key in (ord("r"), ord("R")):
            frame, items = shoot()
        if key in (ord("c"), ord("C")):
            gaze.recenter(table)


class SegDesk(Desk):
    """등록한 상자 대신 학습한 검출기(web/desk_seg.py, 기본 RF-DETR)로 물건을 찾는다. 이름은 한글(휴지, 컵, 물통)."""

    def __init__(self, cam, spec):
        super().__init__(cam, None)
        import desk_seg                                    # web 폴더 (위에서 경로를 넣음). 검출기는 쓸 때만 불러온다
        self.seg = desk_seg.make(spec, self.items_file)
        print("물건 찾기:", self.seg.title, flush=True)

    def find(self, frame):
        return [(o.label, tuple(int(v) for v in o.box)) for o in self.seg(frame)]


def cam_arg(v):
    return int(v) if str(v).isdigit() else v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--face", type=cam_arg, default=FACE, help="얼굴 카메라 번호 (기본: GAZE_FACE_CAM 또는 노트북 내장)")
    p.add_argument("--desk", type=cam_arg, default=DESK, help="책상 카메라 번호 (기본: GAZE_DESK_CAM 또는 C270)")
    p.add_argument("--grid", type=float, nargs=2, default=[45, 45], metavar=("가로", "세로"),   # 실측 2026-12-24 (KimSeonWoo, 자로 잰 대략값). 60x30은 틀린 값
                   help="바깥쪽 점 사이 거리 cm (--setup 때 저장)")
    p.add_argument("--eye", type=float, nargs=2, default=[55, 60], metavar=("거리", "높이"),    # 실측 2026-12-24 (같은 측정)
                   help="7-8-9번 줄에서 눈까지 수평 거리와, 책상에서 눈까지 높이 cm (--setup 때 저장)")
    p.add_argument("--engine", choices=REAL_ENGINES, default=os.environ.get("GAZE_REAL_ENGINE", "mobilegaze_resnet34"),
                   help="시선 엔진. CPU: mobilegaze_resnet34(기본, 실제 물건용, 가장 정확) / gazetorch_mobilenet / mobilegaze(작고 빠름) / "
                        "eyetrax(예전 방식). GPU: gaze3d(실제 물건용) 등. 엔진마다 보정을 따로 저장")
    p.add_argument("--hold", type=float, default=3.0, help="물건 응시 시간(초)")
    p.add_argument("--zoom", type=float, default=None,
                   help="화면을 키우는 배율 (카메라는 640x480 그대로). 기본 1.4(얼굴 같이) / 1.8(--no-face-view). 화면보다 크면 낮추기")
    p.add_argument("--no-face-view", action="store_true", help="얼굴 카메라를 옆에 띄우지 않음")
    p.add_argument("--conf", type=float, default=0.15, help="(검출 모델을 쓸 때만) 낮추면 물건을 더 많이 찾음")
    p.add_argument("--setup", action="store_true", help="책상 점 클릭. C270을 움직였으면 다시")
    p.add_argument("--calib", action="store_true", help="시선 보정. 사람이 바뀌거나 다시 앉으면 다시")
    p.add_argument("--test", action="store_true", help="물건으로 정확도 시험 (물건 2개 이상 등록 필요)")
    p.add_argument("--dots", action="store_true", help="물건 없이 책상 점 9개로 시선 시험 (18번)")
    p.add_argument("--view", action="store_true", help="물건 없이 지금 시선이 닿는 곳을 실시간으로 보기")
    p.add_argument("--robot", default=os.environ.get("GAZE_ROBOT_URL", ""),
                   help="로봇 서버 주소 (예: http://127.0.0.1:8765). 토큰은 GAZE_ROBOT_TOKEN")
    p.add_argument("--publish", default="", metavar="URL", help="보는 물건을 로봇 쪽 gaze 노드로 계속 보낸다 (예: http://127.0.0.1:8766). 로봇을 부르지 않는다")
    p.add_argument("--seg", default="", help="물건 찾기. 비우면 웹에서 등록한 상자(전과 같음) / rfdetr(학습한 검출기) / yolo / trained:<폴더>")
    p.add_argument("--no-align", action="store_true", help="--publish를 시작할 때 가운데 점(5번)으로 맞추는 단계를 건너뛴다")
    p.add_argument("--expression", default="", metavar="URL", help="표정이 평소와 다르면 간호사 화면 서버에 알린다 (예: http://127.0.0.1:8775). expression.py")
    a = p.parse_args()

    robot = RobotLink(a.robot, os.environ.get("GAZE_ROBOT_TOKEN", ""))
    if "--desk" not in sys.argv[1:]:                       # 번호를 직접 정했으면 그대로 쓴다
        check_cams(a.face, a.desk)
    desk = SegDesk(a.desk, a.seg) if a.seg else Desk(a.desk, None, a.conf)
    gaze = Gaze(a.face, a.engine)
    print("시선 엔진:", a.engine, "· 보정 파일:", os.path.basename(gaze.model), flush=True)
    # 카메라는 640x480 그대로 (웹에서 등록한 물건 상자가 이 크기·비율 기준. 1280x720으로 바꾸면 화각이 달라져 어긋남).
    # 보여 주기만 --zoom배로 직접 키운다 (창 크기 설정은 이 노트북 Qt에서 무시됨). 클릭 좌표는 ZOOM으로 나눠 되돌린다
    ZOOM[0] = a.zoom or (1.8 if a.no_face_view else 1.4)   # 책상 640 + 얼굴 640 = 1280 → 1.4배면 가로 약 1800
    if not a.no_face_view:
        FACE_PANEL[0] = gaze.panel
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    try:
        if a.setup or not os.path.exists(SETUP):
            panel, FACE_PANEL[0] = FACE_PANEL[0], None          # 점 찍는 동안은 얼굴 영상이 없어서 책상만
            table = click_corners(desk, a.grid, a.eye)
            FACE_PANEL[0] = panel
            with open(SETUP, "w") as f:
                json.dump({"grid": a.grid, "eye": a.eye, "corners": table.corners}, f)
            a.calib = True                                   # 눈 위치가 바뀌면 보정도 다시
        else:
            with open(SETUP) as f:
                table = Table(**json.load(f))
        if not a.calib and os.path.exists(gaze.model):
            try:
                gaze.est.load_model(gaze.model)
            except (ValueError, KeyError, OSError, pickle.UnpicklingError) as e:
                print("보정 파일을 못 써요:", e, "→ 다시 보정", flush=True)
                a.calib = True
        if a.calib or not os.path.exists(gaze.model):
            photo = desk.shoot()

            def show_point(i):                       # 이름이 show면 위의 화면 함수 show를 가려서 자기 자신을 부른다
                img = photo.copy()
                cv2.circle(img, table.px(*table.points[i]), 16, GREEN, -1)
                show(img)
                cv2.waitKey(1)
            gaze.calibrate(table, show_point)
        if a.expression:                                 # 보정이 끝난 뒤, 평소처럼 앉아 있을 때부터 본다
            import expression
            gaze.expression = expression.Runner(a.expression)
        if a.publish:
            publish_loop(desk, gaze, table, a.publish, align=not a.no_align)
        elif a.dots or a.view:                                 # 물건 없이 시선만 확인
            wait_start(desk, gaze, table)
            if a.dots:
                test_dots(desk, gaze, table, min(a.hold, 2.0))
            if a.view:
                view(desk, gaze, table)
        elif a.test:
            wait_start(desk, gaze, table)                    # 물건을 놓고 SPACE
            test(desk, gaze, table, a.hold)
        else:
            check_robot(robot, desk)
            run(desk, gaze, table, a.hold, send=lambda it, info: (print("선택:", info, flush=True),
                                                                   robot_send(robot, desk, it)))
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
