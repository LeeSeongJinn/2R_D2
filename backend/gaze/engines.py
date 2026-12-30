"""시선 엔진 GazeTorch ViT-B/16 (2026-12-24 팀 선정, docs/GAZE_MODEL_SELECTION.md). GPU 필요. 비상업 라이선스(CC BY-NC-ND).

얼굴 카메라 프레임 한 장 → Obs (얼굴을 찾았는지, 눈을 감았는지, 시선 방향 특징).
특징을 책상 각도로 바꾸는 것은 gaze_real.EngineEstimator가 보정으로 배운다.
비교했던 다른 엔진(eyetrax, UniGaze, kkrausse, MobileGaze, Gaze3D)의 코드는 git 기록의 gaze_ui/web/engines.py에 있다.
"""
import math, os, pickle, sys, time, types, urllib.request, zipfile
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from cams import MODELS

HF_DIR = os.path.join(MODELS, "hf")          # 내려받은 모델 파일
FACE_MODEL_URL = "https://raw.githubusercontent.com/ut-vision/UniGaze/main/unigaze/data/face_model.txt"


@dataclass
class Obs:
    face: bool = False
    blink: bool = False
    feat: np.ndarray | None = None


# ───────── 공용 도구 ─────────

def download(url, path):
    """파일이 없으면 내려받는다 (큰 파일은 진행률 표시)."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print("내려받는 중:", url, flush=True)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total, done, last = int(r.headers.get("Content-Length", 0)), 0, 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and done - last > 50 << 20:
                last = done
                print(f"  {done >> 20} / {total >> 20} MB", flush=True)
    os.replace(tmp, path)
    return path


def hf_file(repo, name, rev="main"):
    return download(f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                    os.path.join(HF_DIR, repo.replace("/", "__"), name))


class Landmarker:
    """MediaPipe 얼굴 점 478개 (픽셀 좌표)."""
    def __init__(self):
        from eyetrax.gaze import _create_face_landmarker
        self.mp, self.lm = _create_face_landmarker(model_path=None)
        self.ts = 0

    def __call__(self, bgr):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self.ts = max(int(time.time() * 1000), self.ts + 1)
        r = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.ts)
        if not r.face_landmarks:
            return None
        h, w = bgr.shape[:2]
        return np.array([(p.x * w, p.y * h) for p in r.face_landmarks[0]], np.float64)


class Blink:
    """눈 세로/가로 비율(EAR)이 평소의 ratio 배보다 작으면 감은 것으로 본다 (eyetrax 와 같은 방식)."""
    def __init__(self, ratio=0.85):
        self.ratio, self.hist = ratio, deque(maxlen=50)

    def __call__(self, p):
        def ear(o, i, t, b):
            return np.linalg.norm(p[t] - p[b]) / (np.linalg.norm(p[o] - p[i]) + 1e-9)
        e = (ear(33, 133, 159, 145) + ear(263, 362, 386, 374)) / 2
        self.hist.append(e)
        thr = np.mean(self.hist) * self.ratio if len(self.hist) >= 15 else 0.2
        return e < thr

    def reset(self):
        self.hist.clear()


# 머리 자세: ETH-XGaze 3D 얼굴 모델(mm)의 눈꼬리 4점 + 콧방울 2점 ↔ MediaPipe 같은 위치 점
ETH6 = [20, 23, 26, 29, 15, 19]
MP6 = [33, 133, 362, 263, 98, 327]


def face_model6():
    return np.loadtxt(download(FACE_MODEL_URL, os.path.join(MODELS, "face_model.txt")))[ETH6].astype(np.float64)


def camera_matrix(w, h, focal_ratio):
    f = focal_ratio * w
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)


def head_pose(pts, K, fm):
    img = pts[MP6].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(fm, img, K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(fm, img, K, None, rvec, tvec, True)
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3)


def pose_vec(pts, hR, w, h):
    """자세 검사용 [좌우 돌림, 끄덕임, 위치x, 위치y, log거리]. 정면 근처에서 값이 끊기지 않게 계산."""
    f = hR[:, 2]
    if f[2] > 0:
        f = -f                                       # 얼굴 앞 방향이 늘 카메라 쪽(-z)을 보게
    yaw, pitch = math.atan2(f[0], -f[2]), math.asin(float(np.clip(f[1], -1, 1)))
    l, r = pts[33], pts[263]
    c = (l + r) / 2
    return np.array([yaw, pitch, c[0] / w, c[1] / h, math.log(np.linalg.norm(r - l) / w + 1e-6)])


class OneEuro1:
    """떨림은 줄이고 빠른 움직임은 따라가는 필터 (값 여러 개를 한 번에). 브라우저 시선 필터와 같은 방식."""
    def __init__(self, min_cut, beta, d_cut=1.0):
        self.min_cut, self.beta, self.d_cut = min_cut, beta, d_cut
        self.x = self.dx = self.t = None

    @staticmethod
    def _a(cut, dt):
        r = 2 * math.pi * cut * dt
        return r / (r + 1)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None or t - self.t > 0.5:          # 처음이거나 오래 끊겼으면 그대로
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        self.dx = self.dx + self._a(self.d_cut, dt) * (dx - self.dx)
        a = self._a(self.min_cut + self.beta * np.abs(self.dx), dt)   # 빨리 움직일수록 덜 거름
        self.x, self.t = self.x + a * (x - self.x), t
        return self.x

    def reset(self):
        self.x = self.dx = self.t = None


# ───────── 시선 방향 모델 ─────────

# 머리 자세 필터 [좌우 돌림, 끄덕임, 위치x, 위치y, log거리]. 머리는 눈보다 느리게 움직이니 세게 걸어도 늦지 않다.
# 0.3Hz·beta 0.8: 합성 시험에서 머리 자세 떨림이 시선 점에 더하는 흔들림 약 1px, 고개를 돌린 뒤 90% 따라오기 약 0.18초
# (0.6Hz·1.5는 +2.3px·0.14초, 0.2Hz·0.4는 +0.7px·0.42초. 2026-12-23 합성 데이터, 실측 아님)
HEAD_CUT, HEAD_BETA = 0.3, (0.8, 0.8, 4.0, 4.0, 4.0)


def eth_normalize(img, center, hR, K, focal_norm=960, distance_norm=600, roi=(224, 224)):
    """ETH-XGaze 방식 얼굴 정규화: 가상 카메라가 얼굴 중심을 600mm 앞에서 똑바로 보게 영상을 돌린다."""
    c = center.reshape(3)
    dist = np.linalg.norm(c)
    cam_norm = np.array([[focal_norm, 0, roi[0] / 2], [0, focal_norm, roi[1] / 2], [0, 0, 1]])
    S = np.diag([1.0, 1.0, distance_norm / dist])
    forward = c / dist
    down = np.cross(forward, hR[:, 0])
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    right /= np.linalg.norm(right)
    R = np.stack([right, down, forward])                       # 행: right, down, forward
    W = cam_norm @ S @ R @ np.linalg.inv(K)
    return cv2.warpPerspective(img, W, roi), R, R @ hR


def pitchyaw_to_vector(p, y):
    return np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])


def github_code(repo, commit):
    """연구 코드를 정해진 커밋으로 내려받아 풀고 그 폴더를 돌려준다 (모델 클래스를 불러오는 데 필요)."""
    dest = os.path.join(HF_DIR, repo.replace("/", "__") + "_" + commit[:7])
    if not os.path.isdir(dest):
        zpath = download(f"https://codeload.github.com/{repo}/zip/{commit}", dest + ".zip")
        tmp = dest + ".part"
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        inner = os.path.join(tmp, os.listdir(tmp)[0])
        os.replace(inner, dest)
        os.rmdir(tmp)
        os.remove(zpath)
    return dest


class _ModelOnlyUnpickler(pickle.Unpickler):
    """GazeTorch 체크포인트는 모델 객체를 통째로 pickle 해 둔 것. 모델 클래스와 텐서 말고는 아무것도 못 만들게 막는다."""
    PKGS = ("model", "config", "tools")
    EXTRA = {("collections", "OrderedDict"), ("builtins", "set"), ("__builtin__", "set"),
             ("torch", "Size"), ("torch", "device"), ("torch", "dtype"),
             # ViT-B/16 체크포인트가 쓰는 것만 하나씩 (timm 1.x 필요)
             ("functools", "partial"), ("timm.layers.attention", "Attention"), ("timm.layers.format", "Format"),
             ("timm.layers.mlp", "Mlp"), ("timm.layers.patch_embed", "PatchEmbed"), ("timm.models.vision_transformer", "Block")}

    def find_class(self, mod, name):
        top = mod.split(".")[0]
        if (top in self.PKGS or mod.startswith("torch.nn") or mod == "torch._utils"
                or (mod == "torch" and name.endswith("Storage")) or (mod, name) in self.EXTRA):
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f"체크포인트에 허용하지 않은 객체가 있어요: {mod}.{name}")


SAFE_PICKLE = types.SimpleNamespace(Unpickler=_ModelOnlyUnpickler, load=lambda f, **kw: _ModelOnlyUnpickler(f, **kw).load(),
                                    __name__="safe_pickle")


def dir_feat(center, g, head):
    """시선 방향 g(카메라 좌표, 단위 벡터)와 눈 중심(mm) → 특징. 시선 직선이 카메라 평면(z=0)과 만나는 점이 화면 좌표와 거의 1차."""
    t = -center[2] / min(g[2], -1e-3)
    ix, iy = center[0] + t * g[0], center[1] + t * g[1]
    return np.array([ix / 100, iy / 100, g[0], g[1], g[2], center[0] / 1000, center[1] / 1000, center[2] / 1000, *head])


class DirEngine:
    """시선 방향을 내는 모델의 공통 부분: 얼굴 점, 머리 자세(필터), 깜빡임, 특징."""
    cam_size = (1280, 720)

    def __init__(self, focal=0.8):
        """focal: 얼굴 카메라 초점거리 / 영상 가로 (대략 0.7~1.0)."""
        import torch
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.focal = focal
        self.lm, self.blink, self.fm = Landmarker(), Blink(), face_model6()
        self.head_f = OneEuro1(HEAD_CUT, np.array(HEAD_BETA))

    def direction(self, frame, pts, hR, K, center):
        raise NotImplementedError

    def step(self, frame):
        pts = self.lm(frame)                                       # 원본(좌우반전 안 한) 영상
        if pts is None:
            self.head_f.reset()
            return Obs()
        h, w = frame.shape[:2]
        K = camera_matrix(w, h, self.focal)
        hR, ht = head_pose(pts, K, self.fm)
        head = self.head_f(pose_vec(pts, hR, w, h), time.time())
        if self.blink(pts):
            return Obs(True, True)
        Fc = hR @ self.fm.T + ht.reshape(3, 1)
        center = 0.5 * (Fc[:, :4].mean(axis=1) + Fc[:, 4:6].mean(axis=1))   # 두 눈과 코 사이 (mm)
        g = self.direction(frame, pts, hR, K, center)
        if g is None:
            return Obs(True, False)
        g = g / np.linalg.norm(g)
        if g[2] > 0:
            g = -g                                                  # 시선은 화면(카메라 쪽)을 향함
        return Obs(True, False, dir_feat(center, g, head))

    def reset(self):
        self.blink.reset()
        self.head_f.reset()


GT_CODE = ("liszth87/GazeTorch", "b60f4c6bfed6fe8b5b1649bc11dcff56c8c48192")
GT_REPO = "7thChord/GazeTorch"                                      # 체크포인트 (CC BY-NC-ND 4.0)
GT_CKPT = "GazeTorch_ViT_b16.pkl"


class GazeTorchViT(DirEngine):
    """GazeTorch (Li 외, 2026, arXiv 2603.26945). ETH-XGaze 방식으로 정규화한 224 얼굴 → (pitch, yaw) 라디안.
    입력은 RGB 0~1을 영상마다 채널별 평균·표준편차로 맞춘 것 (학습 코드의 시험용 설정과 같음)."""

    def __init__(self, focal=0.8):
        super().__init__(focal)
        code = github_code(*GT_CODE)
        if code not in sys.path:
            sys.path.insert(0, code)
        path = hf_file(GT_REPO, GT_CKPT)
        self.model = self.torch.load(path, map_location=self.dev, weights_only=False, pickle_module=SAFE_PICKLE)
        self.model.eval()
        if self.dev == "cpu":
            print("경고: GPU를 못 찾아 CPU로 돌려요. 느릴 수 있어요", flush=True)

    def direction(self, frame, pts, hR, K, center):
        img, R, hRn = eth_normalize(frame, center, hR, K)
        if math.degrees(math.acos(min(1.0, abs(hRn[2, 2])))) > 80:          # 고개를 너무 돌림
            return None
        x = img[:, :, ::-1].astype(np.float32) / 255
        sd = x.std(axis=(0, 1))
        x = (x - x.mean(axis=(0, 1))) / np.where(sd == 0, 1, sd)
        t = self.torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None])).to(self.dev)
        with self.torch.no_grad():
            p, y = self.model([t])["head"][0][0].float().cpu().numpy()[:2]
        return np.linalg.inv(R) @ pitchyaw_to_vector(float(p), float(y))       # 정규화 공간 → 카메라 좌표


ENGINES = {"gazetorch_vit": GazeTorchViT}
