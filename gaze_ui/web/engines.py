"""시선 엔진들. 서버(app.py)는 엔진 하나를 골라 쓰고, 보정·학습·화면은 모두 같은 방식으로 돈다.

엔진이 하는 일: 얼굴 카메라 프레임 한 장 → Obs
    face   얼굴을 찾았는지
    blink  눈을 감았는지
    feat   화면 좌표를 계산할 특징 벡터 (없으면 None)
    sample 보정 때 모아 둘 값. 보통 feat 과 같고, kkrausse 는 잘라 낸 눈 영상
    head   자세 검사용 [좌우 돌림, 끄덕임, 위치x, 위치y, log거리]

특징 → 화면 좌표(0~1)는 app.py 의 Mapper(Ridge 회귀)가 보정 데이터로 배운다.

엔진
    eyetrax   지금까지 쓰던 방식. 눈 주변 얼굴 점 + 머리 자세. CPU로 충분
    unigaze   UniGaze (WACV 2026). 얼굴 영상 → 3D 시선 방향. GPU 권장
    kkrausse  kkrausse/gaze (Sapiens2 기반). 보정 점 9개를 함께 보고 화면 위치(mm)를 냄. GPU 권장
              모델 출력에 머리 자세를 붙여서, 고개를 조금 돌려도 Ridge가 어긋남을 바로잡게 함
    gazetorch_mobilenet  GazeTorch MobileNet (2026). 정규화한 얼굴 → 시선 방향. 15MB라 CPU로 충분
    gazetorch_vit        GazeTorch ViT-B/16 (2026). 같은 방식의 큰 모델. GPU 권장
    gaze3d               Gaze3D GaT (CVPR 2025, Swin3D). 머리 영상 → 3D 시선. 고개를 많이 돌려도 강함. GPU 권장
"""
import json, math, os, pickle, sys, time, types, urllib.request, zipfile
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gaze"))
from common import FEATURE_VERSION, MODELS, HeadPoseEstimator  # noqa: E402

HF_DIR = os.path.join(MODELS, "hf")          # 내려받은 모델 파일
FACE_MODEL_URL = "https://raw.githubusercontent.com/ut-vision/UniGaze/main/unigaze/data/face_model.txt"


@dataclass
class Obs:
    face: bool = False
    blink: bool = False
    feat: np.ndarray | None = None
    sample: object = None
    head: np.ndarray | None = None
    pose: np.ndarray | None = None      # head를 떨림 필터에 넣기 전 값 (고개짓용. 필터가 빠른 끄덕임을 줄인다)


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


# ───────── 1. eyetrax (지금까지 방식) ─────────

def eyetrax_head(feat):
    """eyetrax 특징 끝 6칸 [기울기, 좌우 돌림, 끄덕임, x, y, 거리] → 자세 검사용 5칸"""
    h = np.array(feat[-6:], dtype=float)
    return np.array([h[1], h[2], h[3], h[4], math.log(max(h[5], 1e-6))])


class EyetraxEngine:
    key, title, cam_size, sample_every = "eyetrax", "eyetrax (기본)", (640, 480), 1
    version = FEATURE_VERSION

    def __init__(self, args):
        self.est = HeadPoseEstimator(blink_threshold_ratio=0.85)
        self.ready = True

    def step(self, frame):
        feat, blink = self.est.extract_features(frame)          # 내부에서 좌우반전
        if feat is None:
            return Obs()
        return Obs(True, bool(blink), None if blink else feat, None if blink else feat, eyetrax_head(feat))

    def weights(self, d):
        w = np.ones(d)
        w[-6:] = 2.0                                             # 머리 자세 특징에 가중치
        return w

    def features(self, samples):
        return np.array(samples)

    def fit_context(self, groups, view):
        pass

    def reset(self):
        self.est._ear_history.clear()


# ───────── 2. UniGaze (WACV 2026) ─────────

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


class UniGazeEngine:
    key, cam_size, sample_every = "unigaze", (1280, 720), 1
    version = 1
    MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def __init__(self, args):
        import torch
        import unigaze
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self.dev == "cpu":
            print("경고: GPU를 못 찾아 CPU로 돌려요. 매우 느릴 수 있어요", flush=True)
        self.name = args.unigaze_model
        self.key = f"unigaze_{self.name}"
        self.title = f"UniGaze ({self.name})"
        self.model = unigaze.load(self.name, device=self.dev)
        self.model.eval()
        self.focal = args.focal
        self.lm, self.blink, self.fm = Landmarker(), Blink(), face_model6()
        self.ready = True

    def step(self, frame):
        pts = self.lm(frame)                                       # 원본(좌우반전 안 한) 영상
        if pts is None:
            return Obs()
        h, w = frame.shape[:2]
        K = camera_matrix(w, h, self.focal)
        hR, ht = head_pose(pts, K, self.fm)
        head = pose_vec(pts, hR, w, h)
        if self.blink(pts):
            return Obs(True, True, head=head, pose=head)
        Fc = hR @ self.fm.T + ht.reshape(3, 1)
        center = 0.5 * (Fc[:, :4].mean(axis=1) + Fc[:, 4:6].mean(axis=1))   # 두 눈과 코 사이
        img, R, hRn = eth_normalize(frame, center, hR, K)
        if math.degrees(math.acos(min(1.0, abs(hRn[2, 2])))) > 80:          # 고개를 너무 돌림
            return Obs(True, False, head=head, pose=head)
        x = (img[:, :, ::-1] / 255.0 - self.MEAN) / self.STD
        x = self.torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32)).to(self.dev)
        with self.torch.no_grad():
            p, y = self.model(x)["pred_gaze"][0].float().cpu().numpy()
        g = np.linalg.inv(R) @ pitchyaw_to_vector(float(p), float(y))       # 정규화 공간 → 카메라 좌표
        g /= np.linalg.norm(g)
        if g[2] > 0:
            g = -g                                                           # 시선은 화면(카메라 쪽)을 향함
        # 시선 직선이 카메라 평면(z=0, 화면과 거의 같은 면)과 만나는 점(mm). 화면 좌표와 거의 1차 관계
        t = -center[2] / min(g[2], -1e-3)
        ix, iy = center[0] + t * g[0], center[1] + t * g[1]
        feat = np.array([ix / 100, iy / 100, g[0], g[1], g[2],
                         center[0] / 1000, center[1] / 1000, center[2] / 1000, head[0], head[1]])
        return Obs(True, False, feat, feat, head, head)

    def weights(self, d):
        return np.ones(d)

    def features(self, samples):
        return np.array(samples)

    def fit_context(self, groups, view):
        pass

    def reset(self):
        self.blink.reset()


# ───────── 3. kkrausse/gaze (Sapiens2 기반, 보정 점을 직접 보는 모델) ─────────

LM6 = [33, 133, 362, 263, 61, 291]          # 눈꼬리 4점 + 입꼬리 2점
# 머리 자세 필터 [좌우 돌림, 끄덕임, 위치x, 위치y, log거리]. 머리는 눈보다 느리게 움직이니 세게 걸어도 늦지 않다.
# 0.3Hz·beta 0.8: 합성 시험에서 머리 자세 떨림이 시선 점에 더하는 흔들림 약 1px, 고개를 돌린 뒤 90% 따라오기 약 0.18초
# (0.6Hz·1.5는 +2.3px·0.14초, 0.2Hz·0.4는 +0.7px·0.42초. 2026-12-23 합성 데이터, 실측 아님)
HEAD_CUT, HEAD_BETA = 0.3, (0.8, 0.8, 4.0, 4.0, 4.0)


def kk_feat(mm, h):
    """모델이 낸 화면 위치(mm/100) + 머리 자세 → Ridge 입력.
    돌림·끄덕임·위치·거리는 화면 위치를 통째로 미는 양을, 돌림×x·끄덕임×y는 고개를 돌렸을 때 폭이 늘거나 주는 양을 배운다."""
    mx, my = float(mm[0]), float(mm[1])
    yaw, pitch, px, py, ld = (float(v) for v in h)
    return np.array([mx, my, yaw, pitch, px, py, ld, yaw * mx, pitch * my])
MM_PER_PX = 25.4 / 96                       # 데모와 같은 가정 (CSS px 96dpi). 모델 안에서 단위가 상쇄됨


def page_to_mm(x, y, w, h):
    return [-(x - w / 2) * MM_PER_PX, (y - h / 2) * MM_PER_PX]


def py_round(v):
    return int(round(v))                    # 파이썬 round 는 원래 짝수 반올림 (데모의 pyRound 와 같음)


class KKrausseEngine:
    cam_size, sample_every = (1280, 720), 2   # 보정 때 눈 영상은 두 장에 한 장만 모음 (메모리)
    version = 2                               # 2: 머리 자세 특징을 더함 (이전 보정은 다시 해야 함)
    calib_turns = True                        # 보정에 "고개를 돌린 채 점 보기" 단계를 더함

    def __init__(self, args):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()                 # pip 으로 깐 CUDA/cuDNN 라이브러리 불러오기
            except Exception:
                pass
        self.repo = args.kk_repo
        self.key = "kkrausse_" + self.repo.split("/")[-1] + ("_" + args.kk_precision if args.kk_precision != "fp16" else "")
        self.title = f"kkrausse/{self.repo.split('/')[-1]} ({args.kk_precision})"
        suffix = {"fp16": "", "fp32": ".fp32", "q8": ".q8", "q8.fp32": ".q8.fp32"}[args.kk_precision]
        cfg = json.load(open(hf_file(self.repo, "model.json")))
        kv = hf_file(self.repo, f"kv{suffix}.onnx")
        xa = hf_file(self.repo, f"xattn{suffix}.onnx")
        hf_file(self.repo, f"xattn{suffix}.onnx.data")             # 외부 가중치 (같은 폴더에 있어야 함)
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.kv = ort.InferenceSession(kv, providers=prov)
        self.xa = ort.InferenceSession(xa, providers=prov)
        print("kkrausse 실행 장치:", self.xa.get_providers()[0], flush=True)
        self.K, self.R, self.D = cfg["K"], cfg["cal_tokens"], cfg["feat_dim"]
        self.n_aux, self.g = cfg["n_aux"], cfg["window"]
        self.scale_rel = bool(cfg.get("aux_scale_rel", False))
        self.xa_out = [o.name for o in self.xa.get_outputs()]
        self.lm, self.blink, self.fm = Landmarker(), Blink(), face_model6()
        self.focal = args.focal
        self.head_f = OneEuro1(HEAD_CUT, np.array(HEAD_BETA))
        self.sref = 0.0
        self.empty = self._pack(np.zeros((self.K, self.R, self.D), np.float32),
                                np.zeros((self.K, 2), np.float32), np.zeros(self.K, np.float32))
        self.ctx, self.ready = self.empty, False
        self.ctx_file = os.path.join(MODELS, self.key, "context.npz")
        if os.path.exists(self.ctx_file):
            d = np.load(self.ctx_file)
            self.sref = float(d["sref"])
            self.ctx = self._pack(d["cal"], d["mm"], d["keep"])
            self.ready = True

    def _pack(self, cal, mm, keep):
        names = [o.name for o in self.kv.get_outputs()]
        out = dict(zip(names, self.kv.run(None, {"ctx_cal": cal.astype(np.float32), "ctx_mm": mm.astype(np.float32),
                                                  "ctx_keep": keep.astype(np.float32)})))
        return {"k": out["ctx_k"], "v": out["ctx_v"], "keep": keep.reshape(1, -1).astype(np.float32),
                "box": out["box"].reshape(1, 2, 2).astype(np.float32)}

    def cut(self, frame, pts):
        """데모(window.ts)와 같은 방식으로 눈 영역을 잘라 768x252 로 만든다."""
        g = self.g
        lm6 = pts[LM6]
        vx, vy = lm6[3] - lm6[0]
        if vx < 0:
            vx, vy = -vx, -vy
        roll = math.atan2(vy, vx)
        span = float(np.linalg.norm(lm6[3] - lm6[0]))
        k = (640 * (g["stripW"] - 32)) / 1024 / span
        cx, cy = lm6[:4].mean(axis=0)
        sw, sh = max(1, py_round(g["stripW"] / k)), max(1, py_round(g["stripH"] / k))
        co, si = math.cos(roll), math.sin(roll)
        kx, ky = g["stripW"] / sw, g["stripH"] / sh
        ox = (g["stripW"] - g["winW"]) // 2
        oy = min(max((g["stripH"] - g["winH"]) // 2 + g.get("dy", 0), 0), g["stripH"] - g["winH"])
        tx, ty = sw / 2 - (co * cx + si * cy), sh / 2 - (-si * cx + co * cy)
        M = np.array([[kx * co, kx * si, kx * tx + 0.5 * kx - 0.5 - ox],
                      [-ky * si, ky * co, ky * ty + 0.5 * ky - 0.5 - oy]])
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.warpAffine(rgb, M, (g["winW"], g["winH"]),
                             flags=cv2.INTER_CUBIC if kx >= 1 else cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        aux = np.zeros(31, np.float32)
        for i, (x, y) in enumerate(lm6):
            u, v = M @ [x, y, 1]
            aux[12 + 2 * i] = u / g["winW"] - 0.5
            aux[13 + 2 * i] = v / g["winH"] - 0.5
        h, w = frame.shape[:2]
        aux[27] = ((cx - sw / 2) + (ox + g["winW"] / 2) / kx) / w - 0.5
        aux[28] = ((cy - sh / 2) + (oy + g["winH"] / 2) / ky) / h - 0.5
        aux[29] = math.log((kx + ky) / 2)
        aux[30] = roll
        return img, aux

    def _run(self, sample, ctx):
        img, aux = sample
        aux = aux.copy()
        if self.scale_rel:
            aux[29] -= self.sref
        out = dict(zip(self.xa_out, self.xa.run(None, {
            "img": img[None].astype(np.float32), "aux": aux[None, :self.n_aux],
            "ctx_k": ctx["k"], "ctx_v": ctx["v"], "ctx_keep": ctx["keep"], "ctx_box": ctx["box"]})))
        return out

    def step(self, frame):
        pts = self.lm(frame)                                       # 원본(좌우반전 안 한) 영상
        if pts is None:
            self.head_f.reset()
            return Obs()
        h, w = frame.shape[:2]
        hR, _ = head_pose(pts, camera_matrix(w, h, self.focal), self.fm)
        head = self.head_f(pose_vec(pts, hR, w, h), time.time())   # 머리 자세 떨림이 시선 점에 옮지 않게
        if self.blink(pts):
            return Obs(True, True, head=head)
        sample = self.cut(frame, pts)
        feat = None
        if self.ready:
            feat = kk_feat(np.asarray(self._run(sample, self.ctx)["mm"]).reshape(2) / 100, head)
        return Obs(True, False, feat, (sample[0].astype(np.uint8), sample[1], head.copy()), head)

    def weights(self, d):
        return np.ones(d)

    def features(self, samples):
        rows = []
        for s in samples:
            if isinstance(s, tuple):                         # (눈 영상, aux, 머리 자세)
                s = kk_feat(np.asarray(self._run(s[:2], self.ctx)["mm"]).reshape(2) / 100, s[2])
            rows.append(s)
        return np.array(rows)

    def fit_context(self, groups, view):
        """첫 단계(편한 자세) 보정 점들로 모델의 '보정 점 기억(context)'을 만든다.
        groups: [((x, y) 화면 비율, [sample...]), ...]   view: (화면 가로, 세로) CSS px"""
        vw, vh = view
        pts = {}
        for (x, y), samples in groups:
            if samples:
                pts[(round(x, 3), round(y, 3))] = samples[len(samples) // 2]   # 가운데 시점의 한 장
        xs, ys = sorted({p[0] for p in pts}), sorted({p[1] for p in pts})
        corners = [p for p in pts if p[0] in (xs[0], xs[-1]) and p[1] in (ys[0], ys[-1])]
        edges = [p for p in pts if p not in corners and (p[0] in (xs[0], xs[-1]) or p[1] in (ys[0], ys[-1]))]
        rest = [p for p in pts if p not in corners and p not in edges]
        order = (corners + edges + rest)[:self.K]
        if len(order) < min(self.K, 4):
            raise ValueError(f"보정 점이 부족해요 ({len(order)}/{self.K})")
        if self.scale_rel:                                   # 거리 기준: 모서리 점들의 평균 크기
            ref = [pts[p][1][29] for p in (corners if len(corners) >= 3 else order)]
            self.sref = float(np.mean(ref))
        cal = np.zeros((self.K, self.R, self.D), np.float32)
        mm = np.zeros((self.K, 2), np.float32)
        keep = np.zeros(self.K, np.float32)
        for i, p in enumerate(order):
            cal[i] = np.asarray(self._run(pts[p][:2], self.empty)["cal"]).reshape(self.R, self.D)
            mm[i] = page_to_mm(p[0] * vw, p[1] * vh, vw, vh)
            keep[i] = 1
        self.ctx, self.ready = self._pack(cal, mm, keep), True
        os.makedirs(os.path.dirname(self.ctx_file), exist_ok=True)
        np.savez(self.ctx_file, cal=cal, mm=mm, keep=keep, sref=self.sref)

    def reset(self):
        self.blink.reset()
        self.head_f.reset()
        self.ctx, self.ready, self.sref = self.empty, False, 0.0
        if os.path.exists(self.ctx_file):
            os.remove(self.ctx_file)


# ───────── 4~6. 시선 방향 모델 (GazeTorch, Gaze3D) ─────────
# 얼굴(또는 머리) 영상 → 3D 시선 방향 → UniGaze와 같은 특징 → Ridge가 화면 좌표로.
# 고개를 돌려도 맞도록 머리 자세(필터 거친 값)를 특징에 넣고, 보정에 고개 돌림 단계를 붙인다 (kkrausse와 같음).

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
    cam_size, sample_every = (1280, 720), 1
    calib_turns = True

    def __init__(self, args):
        import torch
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.focal = args.focal
        self.lm, self.blink, self.fm = Landmarker(), Blink(), face_model6()
        self.head_f = OneEuro1(HEAD_CUT, np.array(HEAD_BETA))
        self.ready = True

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
        pose = pose_vec(pts, hR, w, h)
        head = self.head_f(pose, time.time())
        if self.blink(pts):
            return Obs(True, True, head=head, pose=pose)
        Fc = hR @ self.fm.T + ht.reshape(3, 1)
        center = 0.5 * (Fc[:, :4].mean(axis=1) + Fc[:, 4:6].mean(axis=1))   # 두 눈과 코 사이 (mm)
        g = self.direction(frame, pts, hR, K, center)
        if g is None:
            return Obs(True, False, head=head, pose=pose)
        g = g / np.linalg.norm(g)
        if g[2] > 0:
            g = -g                                                  # 시선은 화면(카메라 쪽)을 향함
        feat = dir_feat(center, g, head)
        return Obs(True, False, feat, feat, head, pose)

    def weights(self, d):
        return np.ones(d)

    def features(self, samples):
        return np.array(samples)

    def fit_context(self, groups, view):
        pass

    def reset(self):
        self.blink.reset()
        self.head_f.reset()


GT_CODE = ("liszth87/GazeTorch", "b60f4c6bfed6fe8b5b1649bc11dcff56c8c48192")
GT_REPO = "7thChord/GazeTorch"                                      # 체크포인트 (CC BY-NC-ND 4.0)
GT_CKPT = {"mobilenet": "GazeTorch_MobileNet.pkl", "vit": "GazeTorch_ViT_b16.pkl"}


class GazeTorchEngine(DirEngine):
    """GazeTorch (Li 외, 2026, arXiv 2603.26945). ETH-XGaze 방식으로 정규화한 224 얼굴 → (pitch, yaw) 라디안.
    입력은 RGB 0~1을 영상마다 채널별 평균·표준편차로 맞춘 것 (학습 코드의 시험용 설정과 같음)."""
    version = 1
    variant = "mobilenet"

    def __init__(self, args):
        super().__init__(args)
        code = github_code(*GT_CODE)
        if code not in sys.path:
            sys.path.insert(0, code)
        path = hf_file(GT_REPO, GT_CKPT[self.variant])
        self.model = self.torch.load(path, map_location=self.dev, weights_only=False, pickle_module=SAFE_PICKLE)
        self.model.eval()
        name = {"mobilenet": "MobileNet", "vit": "ViT-B/16"}[self.variant]
        self.key, self.title = f"gazetorch_{self.variant}", f"GazeTorch {name} (2026)"
        if self.dev == "cpu" and self.variant == "vit":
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


class GazeTorchMobileNet(GazeTorchEngine):
    variant = "mobilenet"


class GazeTorchViT(GazeTorchEngine):
    variant = "vit"


G3D_CODE = ("idiap/gaze3d", "31342f166e7750c3a1c5d84d03bf2849c9320612")   # 코드·체크포인트 CC BY-NC 4.0
G3D_CKPT = "gat_stwsge_gaze360_gf.ckpt"                                     # Gaze360 + GazeFollow 로 학습한 가장 좋은 판


class Gaze3DEngine(DirEngine):
    """Gaze3D GaT (Vuillecard·Odobez, CVPR 2025). 머리 영역 224 → 머리 기준 3D 시선 (Gaze360 방식).
    머리 상자는 원래 YOLO 머리 검출기를 쓰지만, 여기서는 얼굴 점으로 비슷하게 만든다 (머리카락까지 조금 넓게)."""
    version = 1
    MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, args):
        super().__init__(args)
        code = github_code(*G3D_CODE)
        if code not in sys.path:
            sys.path.insert(0, code)
        from functools import partial
        from src.models.gat_model import GaT, HeadDict, MLPHead, Swin3D
        ckpt = download(f"https://media.githubusercontent.com/media/{G3D_CODE[0]}/{G3D_CODE[1]}/checkpoints/{G3D_CKPT}",
                        os.path.join(HF_DIR, "gaze3d", G3D_CKPT))
        self.model = GaT(encoder=Swin3D(pretrained=False),                  # 뼈대 코드는 torch.hub(omnivore)에서 받음
                         head_dict=HeadDict(names=["gaze"], modules=[partial(MLPHead, hidden_dim=256, num_layers=1, out_features=3)]))
        state = self.torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.dev).eval()
        self.key, self.title = "gaze3d", "Gaze3D GaT (CVPR 2025)"
        if self.dev == "cpu":
            print("경고: GPU를 못 찾아 CPU로 돌려요. 느릴 수 있어요", flush=True)

    @staticmethod
    def head_box(pts):
        """얼굴 점 → 원본 데모의 머리 상자와 비슷한 정사각형 (x0, y0, 한 변)."""
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        w, h = x1 - x0, y1 - y0
        top = y0 - 0.35 * h                                         # 얼굴 점은 이마 위까지만 있음
        side = max(1.35 * w, y1 + 0.05 * h - top) * 0.9             # 데모: 정사각형으로 만든 뒤 10% 줄임
        return (x0 + x1) / 2 - side / 2, top + 0.1 * side, side

    def direction(self, frame, pts, hR, K, center):
        bx, by, side = self.head_box(pts)
        k = 224 / side
        M = np.array([[k, 0, -bx * k], [0, k, -by * k]])
        img = cv2.warpAffine(frame, M, (224, 224), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        x = (img[:, :, ::-1].astype(np.float32) / 255 - self.MEAN) / self.STD
        t = self.torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None, None])).to(self.dev)   # B T C H W
        with self.torch.no_grad():
            g = self.model(t)["gaze"][0, 0].float().cpu().numpy()
        u, v = bx + side / 2, by + side / 2                         # 머리 상자 가운데 → 머리 기준 좌표축 (README 식)
        z = np.linalg.inv(K) @ [u, v, 1.0]
        z /= np.linalg.norm(z)
        a = np.array([0.0, -1.0, 0.0])
        y = a - (a @ z) * z
        y /= np.linalg.norm(y)
        xh = np.cross(y, z)
        return g[0] * xh + g[1] * y + g[2] * z


MG_URL = "https://github.com/yakhyo/gaze-estimation/releases/download/weights/{}_gaze.onnx"   # 코드 MIT (417c596)
MG_VARIANTS = ("mobilenetv2", "mobileone_s0", "resnet18", "resnet34", "resnet50")


class MobileGazeEngine(DirEngine):
    """MobileGaze (yakhyo/gaze-estimation, L2CS 방식). Gaze360으로만 학습한 모델:
    실내·실외에서 사람이 주변 사물·사람을 보는 장면, 고개·시선 각도가 큰 장면이라 화면이 아니라 실제 물건을 볼 때에 맞는다.
    얼굴 상자를 448x448로 늘려 넣으면 yaw·pitch를 90칸(4도) 분류의 기대값으로 낸다. onnxruntime만 있으면 CPU로 돈다."""
    version = 1
    MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    BINS, WIDTH, OFFSET = 90, 4, 180

    def __init__(self, args):                                     # torch가 필요 없어서 DirEngine.__init__을 부르지 않는다
        import onnxruntime as ort
        self.focal = args.focal
        self.lm, self.blink, self.fm = Landmarker(), Blink(), face_model6()
        self.head_f = OneEuro1(HEAD_CUT, np.array(HEAD_BETA))
        v = getattr(args, "mg_model", "mobilenetv2")
        path = download(MG_URL.format(v), os.path.join(HF_DIR, "mobilegaze", f"{v}_gaze.onnx"))
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.idx = np.arange(self.BINS, dtype=np.float32)
        self.key, self.title = "mobilegaze", f"MobileGaze {v} (Gaze360)"
        self.ready = True

    @staticmethod
    def face_box(pts, w, h):
        """얼굴 점 → 원본 데모(RetinaFace)와 비슷한 얼굴 상자. 얼굴 점은 이마 위까지만 있어서 위로 조금 넓힌다."""
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        fw, fh = x1 - x0, y1 - y0
        x0, x1, y0 = x0 - 0.05 * fw, x1 + 0.05 * fw, y0 - 0.1 * fh
        return int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1 + 0.03 * fh))

    def angles(self, logits):
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return math.radians(float((e / e.sum(axis=1, keepdims=True) * self.idx).sum()) * self.WIDTH - self.OFFSET)

    def direction(self, frame, pts, hR, K, center):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.face_box(pts, w, h)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        img = cv2.resize(frame[y0:y1, x0:x1], (448, 448))
        x = (img[:, :, ::-1].astype(np.float32) / 255 - self.MEAN) / self.STD
        yaw_l, pitch_l = self.sess.run(["yaw", "pitch"], {self.inp: np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[:2]
        yaw, pitch = self.angles(yaw_l), self.angles(pitch_l)
        # 원본 데모의 화살표: 영상에서 dx = -sin(yaw)cos(pitch), dy = -sin(pitch). 카메라 쪽을 보면 -z
        return np.array([-math.sin(yaw) * math.cos(pitch), -math.sin(pitch), -math.cos(yaw) * math.cos(pitch)])


ENGINES = {"eyetrax": EyetraxEngine, "unigaze": UniGazeEngine, "kkrausse": KKrausseEngine,
           "gazetorch_mobilenet": GazeTorchMobileNet, "gazetorch_vit": GazeTorchViT, "gaze3d": Gaze3DEngine,
           "mobilegaze": MobileGazeEngine}

# 웹에서 고를 때 보여 줄 정보. needs: 있어야 하는 파이썬 패키지. gpu: GPU가 있어야 쓸 만한 속도
ENGINE_INFO = {
    "eyetrax": dict(title="eyetrax", gpu=False, needs=["eyetrax"], desc="지금까지 쓰던 방식. 눈 주변 점 + 머리 자세", lic="MIT"),
    "gazetorch_mobilenet": dict(title="GazeTorch MobileNet", gpu=False, needs=["torch", "torchvision"], desc="2026. 작은 모델(15MB)로 UniGaze-H에 가까운 범용 정확도", lic="비상업(CC BY-NC-ND)"),
    "mobilegaze": dict(title="MobileGaze (Gaze360)", gpu=False, needs=["onnxruntime"], real=True,
                       desc="실제 물건 보기용. 주변 사물을 보는 영상(Gaze360)으로만 학습, 아래·옆을 크게 봐도 됨. 10MB, CPU",
                       lic="코드 MIT, 학습 데이터 Gaze360(연구용)"),
    "kkrausse": dict(title="kkrausse", gpu=True, needs=["onnxruntime"], desc="Sapiens2 기반. 보정 점을 직접 기억. 고개 돌림 보정 포함", lic="비상업"),
    "unigaze": dict(title="UniGaze", gpu=True, needs=["torch", "unigaze"], desc="WACV 2026. 얼굴 → 3D 시선 (ViT-H)", lic="비상업"),
    "gazetorch_vit": dict(title="GazeTorch ViT-B/16", gpu=True, needs=["torch", "torchvision", "timm", "skimage"], desc="2026. GazeTorch의 큰 모델(344MB)", lic="비상업(CC BY-NC-ND)"),
    "gaze3d": dict(title="Gaze3D GaT", gpu=True, needs=["torch", "einops", "timm", "hydra", "iopath"], real=True,
                   desc="실제 물건 보기용. CVPR 2025, Gaze360 + 사람이 사물을 보는 사진(GazeFollow)으로 학습. 고개를 많이 돌려도 강함",
                   lic="비상업(CC BY-NC)"),
}


def engine_ok(name, cuda):
    """(쓸 수 있는지, 이유). 패키지가 없으면 못 씀. GPU 모델인데 GPU가 없으면 쓸 수는 있지만 느리다고 알림."""
    import importlib.util
    info = ENGINE_INFO[name]
    miss = [m for m in info["needs"] if importlib.util.find_spec(m) is None]
    if miss:
        return False, "설치 안 됨: " + ", ".join(miss) + (" (./setup_gpu.sh)" if info["gpu"] else "")
    if info["gpu"] and not cuda:
        return True, "GPU가 없어 아주 느려요"
    return True, ""


def add_args(p):
    p.add_argument("--engine", choices=["auto", *ENGINES], default=os.environ.get("GAZE_ENGINE", "auto"),
                   help="auto(기본): 장치 검사 후 GPU면 kkrausse, CPU면 eyetrax")
    p.add_argument("--unigaze-model", default="unigaze_h14_joint",
                   help="unigaze_b16_joint / unigaze_l16_joint / unigaze_h14_joint / unigaze_h14_cross_X")
    p.add_argument("--kk-repo", default="kkrausse/gaze-nc", help="kkrausse/gaze-nc (보정 9점) 또는 kkrausse/gaze (4점)")
    p.add_argument("--kk-precision", default="fp16", choices=["fp16", "fp32", "q8", "q8.fp32"])
    p.add_argument("--mg-model", default="mobilenetv2", choices=MG_VARIANTS,
                   help="MobileGaze 크기: mobilenetv2(10MB, 기본) / mobileone_s0(5MB) / resnet18·34·50 (크고 조금 정확)")
    p.add_argument("--focal", type=float, default=0.8, help="얼굴 카메라 초점거리 / 영상 가로 (대략 0.7~1.0)")
