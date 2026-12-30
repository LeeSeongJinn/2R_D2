"""책상 웹캠(C270) 사진에서 물건 윤곽과 이름을 얻는다. 로봇을 움직이지 않는다. 사진은 저장하지 않는다.

학습한 RF-DETR-Seg(objects-rfdetr)를 불러와 쓰기만 한다 (2026-12-24 사용자 결정, 채점은 vision 담당).
폴더는 GAZE_SEG_RUN → pick.yaml의 eyes.desk_rfdetr 폴더 (없으면 MLflow에서 받는다) → vision/runs/detect/의 가장 새 *_rfdetr_*
필요한 패키지: rfdetr==1.14.0 (venvs/detect.requirements.txt와 같은 판). 이 환경에 없으면 venvs/detect에서 따로 돌리고 답만 받는다 (Bridged)
손목 카메라로 집는 쪽은 eyes.rfdetr를 쓴다. v4는 책상 웹캠 사진 41장도 배웠고 책상 웹캠에서 한 자리만 확인했다 (2026-12-30).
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
LABELS = {"tissue_box": "휴지", "tissue box": "휴지", "cup": "컵", "bottle": "물통", "charger": "충전기", "snack": "과자", "power_strip": "멀티탭"}   # 모델 이름 → 화면·로봇에 쓰는 이름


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


class Trained:
    """학습한 검출기 (train_detect.py가 만든 폴더를 그대로 읽는다). 가중치 파일이 info.json과 같은지만 본다."""
    def __init__(self, run_dir, conf: float, device: str | None = None):
        run = Path(run_dir).expanduser()
        model = model_dir(run)
        if model is None:
            raise SystemExit(f"검출기 폴더가 아니에요 (info.json 없음): {run}")
        info = json.loads((model / "info.json").read_text(encoding="utf-8"))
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
        self.run, self.classes, self.conf = predictor("rfdetr", weights, info, device), info["dataset"]["classes"], conf
        self.title = f"학습 검출기 rfdetr ({run.name})"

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


def find_model() -> Path:
    """GAZE_SEG_RUN → pick.yaml의 책상 카메라용 모델 폴더 (MLflow에서 받은 것) → vision/runs/detect/의 가장 새 *_rfdetr_*."""
    env = os.environ.get("GAZE_SEG_RUN", "").strip()
    if env:
        return Path(env).expanduser()
    got = REPO / settings()["desk_rfdetr"]
    sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
    import model_fetch
    model_fetch.ensure(got, REPO)                                            # 없으면 MLflow에서 그 버전을 받는다
    if model_dir(got):
        return got
    runs = sorted((p for p in (REPO / "vision" / "runs" / "detect").glob("*_rfdetr_*")
                   if not p.name.endswith("_smoke") and model_dir(p)), key=lambda p: p.name.rsplit("_", 2)[-2:])
    if not runs:
        raise SystemExit(f"rfdetr 검출기가 없어요 ({got} 또는 vision/runs/detect/*_rfdetr_*). "
                         "MLflow에서 받거나 학습한 PC에서 복사하거나 GAZE_SEG_RUN=<폴더>")
    return runs[-1]


def make(conf: float | None = None):
    """책상 사진 → [Obj]를 돌려주는 검출기. conf가 없으면 pick.yaml의 rfdetr_conf."""
    kind = Trained if importlib.util.find_spec("rfdetr") else Bridged
    return kind(find_model(), settings()["rfdetr_conf"] if conf is None else conf)
