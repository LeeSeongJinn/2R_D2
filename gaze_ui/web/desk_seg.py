"""책상 웹캠(C270) 사진에서 물건 윤곽과 이름을 얻는다. 로봇을 움직이지 않는다. 사진은 저장하지 않는다.

채점이나 재학습은 하지 않는다. 이미 만든 결과를 불러와 쓰기만 한다 (채점은 vision 담당).
고르는 방법 (fetch_app.py --seg 또는 GAZE_SEG):
  rfdetr           학습한 RF-DETR-Seg (objects-rfdetr, 리얼센스 사진 210장). 기본 (2026-12-24 사용자 결정)
                   폴더는 GAZE_SEG_RUN → pick.yaml의 eyes.rfdetr 폴더 (없으면 MLflow에서 받는다) → vision/runs/detect/의 가장 새 *_rfdetr_*
  trained:<폴더>   vision/tools/train_detect.py가 만든 runs/detect/<폴더> (model/info.json + 가중치). objects-yolo / objects-rfdetr
  yoloe            학습 없이 글자로 찾기 (vision/detection/open_vocab.py, 팀에서 고른 YOLOE-11m-seg + 설명형 프롬프트)
  manual           웹 화면(run_web.sh → 물건 등록)에서 손으로 그린 상자 (gaze/models/web_items.json)
필요한 패키지: rfdetr==1.14.0 (venvs/detect.requirements.txt와 같은 판). 이 환경에 없으면 venvs/detect에서 따로 돌리고 답만 받는다 (Bridged)
주의: 학습한 두 모델은 손목 D435 사진으로만 학습했고 책상 웹캠에서는 채점한 적이 없다 (2026-12-24).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LABELS = {"tissue_box": "휴지", "tissue box": "휴지", "cup": "컵", "bottle": "물통", "charger": "충전기"}   # 모델 이름 → 화면·로봇에 쓰는 이름


@dataclass
class Obj:
    name: str                  # 모델이 붙인 이름 (또는 등록한 이름)
    label: str                 # 화면과 로봇에 보내는 한글 이름
    conf: float
    box: tuple                 # (x1, y1, x2, y2) 픽셀
    poly: list = field(default_factory=list)    # 윤곽 [[x, y], ...] 픽셀


def label(name: str) -> str:
    return LABELS.get(name, name)


def outline(mask) -> list:
    """마스크에서 가장 큰 윤곽 (점 수를 줄인 다각형)."""
    import cv2
    m = (np.asarray(mask) > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return []
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True)
    return c.reshape(-1, 2).astype(int).tolist()


def from_mask(name, conf, mask) -> Obj | None:
    poly = outline(mask)
    if len(poly) < 3:
        return None
    p = np.array(poly)
    return Obj(name, label(name), float(conf), (int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())), poly)


class Manual:
    """손으로 그린 상자 (영상 비율 0~1). 윤곽은 상자 네 꼭짓점."""
    kind = "manual"

    def __init__(self, items_file):
        self.items_file = items_file
        self.title = "손으로 등록한 상자"

    def __call__(self, frame) -> list:
        try:
            with open(self.items_file) as f:
                items = json.load(f)
        except (OSError, ValueError):
            return []
        h, w = frame.shape[:2]
        out = []
        for it in items:
            x, y, bw, bh = (float(it[k]) for k in ("x", "y", "w", "h"))
            a, b, c, d = int(x * w), int(y * h), int((x + bw) * w), int((y + bh) * h)
            if c > a and d > b:
                out.append(Obj(str(it["name"]), label(str(it["name"])), 1.0, (a, b, c, d), [[a, b], [c, b], [c, d], [a, d]]))
        return out


class Trained:
    """학습한 검출기 (train_detect.py가 만든 폴더를 그대로 읽는다). 가중치 파일이 info.json과 같은지만 본다."""
    kind = "trained"

    def __init__(self, run_dir, conf: float, device: str | None = None):
        run = Path(run_dir).expanduser()
        model = model_dir(run)
        if model is None:
            raise SystemExit(f"검출기 폴더가 아니에요 (info.json 없음): {run}")
        info = json.loads((model / "info.json").read_text(encoding="utf-8"))
        kind = info.get("kind") or ("rfdetr" if "rfdetr" in run.name else "yolo")
        weights = model / info["weights"]
        if not weights.is_file():
            raise SystemExit(f"가중치 파일이 없어요: {weights}")
        sys.path.insert(0, str(REPO))
        sys.path.insert(0, str(REPO / "vision" / "tools"))
        from train_detect import predictor               # 채점 때와 같은 방법으로 읽는다
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.run, self.classes, self.conf = predictor(kind, weights, info, device), info["dataset"]["classes"], conf
        self.title = f"학습 검출기 {kind} ({run.name})"

    def __call__(self, frame) -> list:
        out = []
        for c, s, m in self.run(frame):
            if s >= self.conf and 0 <= c < len(self.classes):
                o = from_mask(self.classes[c], s, m)
                if o:
                    out.append(o)
        return best_each(out)


class Bridged:
    """Trained와 같은 일. rfdetr이 없는 환경(~/gaze_gpu_env)에서 venvs/detect로 따로 돌린다 (tools/act/eyes.py)."""
    kind = "trained"

    def __init__(self, run_dir, conf: float):
        sys.path.append(str(REPO / "tools" / "act"))
        import eyes
        model = model_dir(Path(run_dir))
        if model is None:
            raise SystemExit(f"검출기 폴더가 아니에요 (info.json 없음): {run_dir}")
        self.eyes = eyes.Detr({**eyes.settings()["eyes"], "rfdetr": str(model), "rfdetr_conf": conf})
        self.conf, self.title = conf, f"학습 검출기 rfdetr ({Path(run_dir).name}, venvs/detect)"

    def __call__(self, frame) -> list:
        # whole: 손목 카메라의 홈 자세용 가림막을 씌우지 않는다
        out = [from_mask(s.label, s.conf, s.mask) for s in self.eyes.find(frame, whole=True) if s.conf >= self.conf]
        return best_each([o for o in out if o])


class OpenVocab:
    """학습 없이 글자로 찾기 (YOLOE-11m-seg). 팀에서 고른 설정 그대로 (vision/README 2단계)."""
    kind = "yoloe"

    def __init__(self, conf: float = 0.1):
        sys.path.insert(0, str(REPO))
        from vision.detection.open_vocab import Detector
        from vision.settings import load_config
        ev = load_config()["detect_eval"]
        spec = next(m for m in ev["models"] if m["name"] == "yoloe-11m-seg")
        self.det, self.conf, self.title = Detector(spec, ev["prompts"]["desc"], ev["image_size"]), conf, "YOLOE-11m-seg (학습 안 함)"

    def __call__(self, frame) -> list:
        out = []
        for d in self.det.predict(frame, self.conf)[0]:
            o = from_mask(d.label, d.conf, d.mask) if d.mask is not None else None
            if o is None:
                a, b, c, e = (int(v) for v in d.box)
                o = Obj(d.label, label(d.label), float(d.conf), (a, b, c, e), [[a, b], [c, b], [c, e], [a, e]])
            out.append(o)
        return best_each(out)


def best_each(objs: list, iou: float = 0.5) -> list:
    """같은 자리에 겹친 것은 확신이 큰 하나만 남긴다."""
    keep = []
    for o in sorted(objs, key=lambda o: -o.conf):
        if all(box_iou(o.box, k.box) < iou for k in keep):
            keep.append(o)
    return keep


def box_iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def model_dir(p: Path) -> Path | None:
    """가중치와 info.json이 있는 폴더: 학습 결과 폴더(<폴더>/model) 또는 MLflow에서 받은 폴더 (train_detect.py score와 같은 규칙)."""
    for m in (p / "model", p):
        if (m / "info.json").is_file():
            return m
    return None


def settings() -> dict:
    """팀 모델의 폴더와 기준값 (tools/config/pick.yaml의 eyes)."""
    sys.path.append(str(Path(__file__).resolve().parents[2] / "tools" / "act"))
    import eyes
    return eyes.settings()["eyes"]


def find_model(kind: str) -> Path:
    """GAZE_SEG_RUN → pick.yaml의 팀 모델 폴더 (MLflow에서 받은 것, vision 담당이 채점한 판) → vision/runs/detect/의 가장 새 *_<kind>_*."""
    env = os.environ.get("GAZE_SEG_RUN", "").strip()
    if env:
        return Path(env).expanduser()
    got = REPO / settings()["rfdetr" if kind == "rfdetr" else "team"]
    sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
    import model_fetch
    model_fetch.ensure(got, REPO)                                            # 없으면 MLflow에서 그 버전을 받는다
    if model_dir(got):
        return got
    runs = sorted((p for p in (REPO / "vision" / "runs" / "detect").glob(f"*_{kind}_*")
                   if not p.name.endswith("_smoke") and model_dir(p)), key=lambda p: p.name.rsplit("_", 2)[-2:])
    if not runs:
        raise SystemExit(f"{kind} 검출기가 없어요 ({got} 또는 vision/runs/detect/*_{kind}_*). "
                         "MLflow에서 받거나 학습한 PC에서 복사하거나 GAZE_SEG_RUN=<폴더>")
    return runs[-1]


def make(spec: str, items_file, conf: float | None = None):
    """'rfdetr' / 'manual' / 'yoloe' / 'trained:<폴더>' → 세그멘테이션 함수 (사진 → [Obj])."""
    spec = (spec or os.environ.get("GAZE_SEG") or "rfdetr").strip()
    if spec in ("rfdetr", "yolo"):
        here = spec == "yolo" or importlib.util.find_spec("rfdetr")
        return (Trained if here else Bridged)(find_model(spec), settings()["rfdetr_conf"] if conf is None else conf)
    if spec == "manual":
        return Manual(items_file)
    if spec == "yoloe":
        return OpenVocab(0.1 if conf is None else conf)
    if spec.startswith("trained:"):
        return Trained(spec.split(":", 1)[1], settings()["rfdetr_conf"] if conf is None else conf)
    raise SystemExit(f"모르는 세그멘테이션: {spec} (rfdetr / yolo / manual / yoloe / trained:<폴더>)")
