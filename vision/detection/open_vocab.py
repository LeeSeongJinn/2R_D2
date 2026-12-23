"""고정 클래스(COCO)와 글자 프롬프트(YOLOE, YOLO-World) 검출기를 같은 형식으로 부른다.
결과의 label은 우리 클래스 이름(cup, bottle, tissue_box)이다. 우리 클래스가 아닌 검출은 버린다."""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from vision.settings import ROOT

KINDS = ("coco", "yoloe", "world")


@dataclass
class Det:
    label: str                     # 우리 클래스
    raw: str                       # 모델이 붙인 이름 (COCO 이름 또는 프롬프트)
    conf: float
    box: list                      # [x1, y1, x2, y2] 원본 픽셀
    mask: Optional[np.ndarray] = None   # (H, W) uint8, 원본 해상도. world는 None


def label_map(spec: dict, prompts: Optional[dict]) -> dict:
    """모델 이름 → 우리 클래스. coco는 spec['classes'](우리 → COCO), 나머지는 prompts(우리 → 글자)."""
    if spec["kind"] not in KINDS:
        raise ValueError(f"kind는 {KINDS} 중 하나: {spec['kind']}")
    if spec["kind"] == "coco":
        pairs = spec["classes"]
    else:
        if not prompts:
            raise ValueError(f"{spec['name']}: 글자 프롬프트가 필요함")
        pairs = prompts
    inv = {}
    for ours, raw in pairs.items():
        if raw in inv:
            raise ValueError(f"같은 프롬프트가 두 클래스에 쓰임: {raw}")
        inv[raw] = ours
    return inv


@contextlib.contextmanager
def _in_dir(path: Path):
    """YOLOE는 텍스트 인코더(mobileclip_blt.ts)를 현재 폴더에서 찾는다."""
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class Detector:
    def __init__(self, spec: dict, prompts: Optional[dict] = None, image_size: int = 640):
        cache = ROOT / "results" / ".cache"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
        os.environ.setdefault("MPLCONFIGDIR", str(cache))
        os.environ["YOLO_AUTOINSTALL"] = "false"
        weights = ROOT / spec["weights"]
        if not weights.is_file():
            raise FileNotFoundError(f"{weights} 없음")
        self.spec, self.imgsz = spec, image_size
        self.to_ours = label_map(spec, prompts)
        kind = spec["kind"]
        if kind == "coco":
            from ultralytics import YOLO
            self.model = YOLO(str(weights))
            known = set(self.model.names.values())
            missing = set(self.to_ours) - known
            if missing:
                raise ValueError(f"모델에 없는 COCO 이름: {missing}")
            self.classes = [k for k, v in self.model.names.items() if v in self.to_ours]
        else:
            names = list(self.to_ours)
            with _in_dir(weights.parent):
                if kind == "yoloe":
                    from ultralytics import YOLOE
                    self.model = YOLOE(str(weights))
                    self.model.set_classes(names, self.model.get_text_pe(names))
                else:
                    from ultralytics import YOLOWorld
                    self.model = YOLOWorld(str(weights))
                    self.model.set_classes(names)
            self.classes = None

    def predict(self, image: np.ndarray, conf: float) -> tuple:
        """(검출 목록, 추론 ms)"""
        r = self.model.predict(image, conf=conf, classes=self.classes, device="cpu", imgsz=self.imgsz,
                               retina_masks=True, verbose=False)[0]
        out = []
        masks = r.masks.data.cpu().numpy().astype(np.uint8) if r.masks is not None else None
        for i, (c, p, b) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), strict=True)):
            raw = r.names[int(c)]
            if raw not in self.to_ours:
                continue
            m = None
            if masks is not None:
                m = masks[i]
                if m.shape != image.shape[:2]:
                    raise ValueError(f"마스크 크기 {m.shape}가 사진 {image.shape[:2]}과 다름")
            out.append(Det(self.to_ours[raw], raw, float(p), [float(v) for v in b], m))
        return out, float(r.speed["inference"])
