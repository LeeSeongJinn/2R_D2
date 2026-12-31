"""홈 자세의 사진에서 물건 찾기. 로봇에 명령하지 않는다. 설정은 tools/config/pick.yaml.

팀이 학습한 RF-DETR이 이 PC에 있으면 그것을, 없으면 팀 YOLO를, 그것도 없으면 글자로 찾는 YOLOE를 쓴다 (YOLOE는 충전기를 못 찾는다).
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Seen:
    label: str            # bottle, cup, tissue_box, charger, snack
    conf: float
    box: list             # x1, y1, x2, y2 (사진 픽셀)
    mask: np.ndarray      # (H, W) bool


def settings() -> dict:
    import yaml
    return yaml.safe_load((ROOT / "tools/config/pick.yaml").read_text(encoding="utf-8"))


def cover(img: np.ndarray, keep_px, gray: int) -> np.ndarray:
    """keep_px 밖을 회색으로 가린 사진. 팀 모델은 이렇게 가린 사진으로 배웠다."""
    import cv2
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.asarray(keep_px, np.int32)], 1)
    return np.where(m[..., None] > 0, img, gray).astype(np.uint8)


def fetch_models(c: dict, root: Path, kind: str = "") -> None:
    """설정에 적힌 팀 모델 폴더가 없으면 MLflow에서 받는다. 못 받으면 있는 것을 쓴다."""
    sys.path.append(str(ROOT / "tools"))
    import model_fetch
    if kind not in ("", "rfdetr"):
        return
    if not model_fetch.ensure(root / c["rfdetr"], root) and not kind:
        model_fetch.ensure(root / c["team"], root)


def open_eyes(c: dict, kind: str = "", root: Path = ROOT):
    """kind: rfdetr | team | spare. 비우면 있는 것 중 가장 믿을 만한 것."""
    fetch_models(c, root, kind)
    if kind == "rfdetr" or (not kind and (root / c["rfdetr"] / "info.json").exists() and (root / c["rfdetr_python"]).exists()):
        return Detr(c, root)
    return Eyes(c, root, use_team=kind != "spare")


def snack_check(open_them, c: dict | None = None, root: Path = ROOT):
    """먹여주기의 과자 확인 (bedside_robot/feeding/camera.py finder의 seen). 설정된 모델이 과자를 모르면 None: 전처럼 깊이로만 찾는다.
    open_them(): 켜 둔 눈(open_eyes)을 돌려주는 함수. 과자를 아는 모델일 때만 부른다. 모델을 바꾸는 곳은 pick.yaml eyes.rfdetr 한 곳이다."""
    f = root / (c or settings()["eyes"])["rfdetr"] / "info.json"
    if not f.exists() or "snack" not in json.loads(f.read_text(encoding="utf-8"))["dataset"]["classes"]:
        return None
    eyes = open_them()
    if "snack" not in eyes.knows:                      # RF-DETR을 못 켜 다른 모델로 바뀜
        return None

    def look(img, home) -> tuple:
        """(과자 윤곽들, 다른 물건 윤곽들)"""
        found = eyes.find(img, whole=not home)
        return [s.mask for s in found if s.label == "snack"], [s.mask for s in found if s.label != "snack"]
    return look


def unpack(found: list, body: bytes, h: int, w: int) -> list:
    """eyes_server.py의 답을 Seen 목록으로. 윤곽은 한 물건씩 비트로 묶어 이어 붙인 것이다. 못 찾았으면 빈 목록."""
    if not found:
        return []
    bits = np.unpackbits(np.frombuffer(body, np.uint8)).reshape(len(found), -1)[:, :h * w]
    return [Seen(f["label"], f["conf"], f["box"], b.reshape(h, w) > 0) for f, b in zip(found, bits)]


class Detr:
    """RF-DETR. 따로 도는 프로그램(eyes_server.py)에 사진을 보내고 답을 받는다."""

    def __init__(self, c: dict, root: Path = ROOT):
        import socket
        import subprocess
        import sys
        import tempfile
        sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_vla"))
        from bedside_vla import wire
        d = root / c["rfdetr"]
        ds = json.loads((d / "info.json").read_text(encoding="utf-8"))["dataset"]
        self.wire, self.name, self.low, self.wait = wire, f"팀 RF-DETR ({d.name})", c["rfdetr_conf"], c["answer_s"]
        self.keep, self.gray, self.knows = ds["keep_px"], ds["mask_gray"], sorted(ds["classes"])
        self.con, child = socket.socketpair()
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}      # ROS의 numpy 등이 섞이지 않게
        self.err = tempfile.TemporaryFile()                                   # 파이프로 받으면 경고가 쌓여 가득 찼을 때 저쪽이 멈춘다
        self.p = subprocess.Popen([str(root / c["rfdetr_python"]), str(Path(__file__).with_name("eyes_server.py")), str(d), str(child.fileno())],
                                  pass_fds=[child.fileno()], env=env, stdout=subprocess.DEVNULL, stderr=self.err, start_new_session=True)
        child.close()
        self._ask(None, c["start_s"])

    def _ask(self, msg, wait: float) -> tuple:
        try:
            self.con.settimeout(wait)
            if msg:
                self.wire.send(self.con, *msg)
            return self.wire.recv(self.con)
        except (OSError, ValueError) as e:
            self.close()
            self.err.seek(0)
            why = self.err.read().decode(errors="replace").strip().splitlines()[-1:] or [str(e)]
            raise RuntimeError(f"RF-DETR이 답하지 않습니다: {why[0]}") from e

    def find(self, img: np.ndarray, whole: bool = False) -> list:
        """whole: 홈이 아닌 자리에서 찍은 사진. 가림막은 홈 자세에서만 맞아서, 가까이 가면 물건을 가린다 (2026-12-24 병)."""
        rgb = np.ascontiguousarray((img if whole else cover(img, self.keep, self.gray))[:, :, ::-1])
        head, body = self._ask(({"shape": list(rgb.shape), "low": self.low}, rgb.tobytes()), self.wait)
        return distinct(unpack(head["found"], body, *img.shape[:2]))

    def close(self) -> None:
        self.con.close()
        self.p.kill()
        self.p.wait()


class Eyes:
    def __init__(self, c: dict, root: Path = ROOT, use_team: bool = True):
        os.environ["YOLO_AUTOINSTALL"] = "false"
        team, self.keep, self.gray = root / c["team"], c["keep_px"], c["gray"]
        if use_team and (team / "info.json").exists():
            from ultralytics import YOLO
            info = json.loads((team / "info.json").read_text(encoding="utf-8"))
            ds = info["dataset"]
            self.name, self.size, self.keep, self.gray = f"팀 YOLO ({team.name})", info["train"]["imgsz"], ds["keep_px"], ds["mask_gray"]
            self.model, self.label, self.low = YOLO(str(team / info["weights"])), list(ds["classes"]), {n: c["team_conf"] for n in ds["classes"]}
        else:
            from ultralytics import YOLOE
            f = root / c["spare"]
            pairs = [(k, w) for k, v in c["spare_words"].items() for w in v]
            words = [w for _, w in pairs]
            with chdir(f.parent):                      # 글자를 읽는 파일(mobileclip_blt.ts)을 현재 폴더에서 찾는다. 없으면 572MB를 새로 받는다
                self.model = YOLOE(str(f))
                self.model.set_classes(words, self.model.get_text_pe(words))
            self.name, self.size, self.label, self.low = f"이 PC의 YOLO ({f.stem})", c["spare_size"], [k for k, _ in pairs], c["spare_conf"]

    @property
    def knows(self) -> list:
        return sorted(set(self.label))

    def find(self, img: np.ndarray, whole: bool = False) -> list:
        """확신이 기준을 넘은 물건들, 확신 큰 순서. whole은 Detr.find와 같다."""
        r = self.model.predict(img if whole else cover(img, self.keep, self.gray), imgsz=self.size, conf=min(self.low.values()), retina_masks=True, verbose=False)[0]
        if r.masks is None:
            return []
        out = [Seen(self.label[int(k)], float(s), [float(v) for v in b], m > 0.5)
               for k, s, b, m in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), r.masks.data.cpu().numpy())]
        return distinct([s for s in out if s.conf >= self.low[s.label]])

    def close(self) -> None:
        pass


def distinct(found: list, overlap: float = 0.6) -> list:
    """한 물건을 두 번 찾은 것(뚜껑만 따로 등)은 확신이 큰 하나만 남긴다."""
    out = []
    for s in sorted(found, key=lambda s: -s.conf):
        if all(np.logical_and(s.mask, o.mask).sum() <= overlap * min(s.mask.sum(), o.mask.sum()) for o in out):
            out.append(s)
    return out


COLORS = {"bottle": (255, 140, 0), "cup": (0, 0, 255), "tissue_box": (0, 200, 0), "charger": (255, 0, 255), "snack": (0, 255, 255)}


def draw(img: np.ndarray, found: list) -> np.ndarray:
    """찾은 물건의 윤곽과 이름. 창 글꼴에 한글이 없어 영어로 쓴다."""
    import cv2
    img = img.copy()
    for s in found:
        col = COLORS.get(s.label, (0, 255, 255))
        cv2.drawContours(img, cv2.findContours(s.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, col, 2)
        x, y = int(s.box[0]), max(int(s.box[1]) - 8, 16)
        cv2.putText(img, f"{s.label} {s.conf:.2f}", (x, y), 0, 0.6, (0, 0, 0), 4)
        cv2.putText(img, f"{s.label} {s.conf:.2f}", (x, y), 0, 0.6, col, 2)
    return img
