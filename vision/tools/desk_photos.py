"""이 프로그램은 로봇을 움직이지 않는다. 책상 카메라(C270)로 과자 객체인식 학습 사진을 찍는다.

  tools/robot/desk_photos.sh            찍기. 이미 찍은 것은 건너뛴다
  tools/robot/desk_photos.sh --check    찍지 않는다: 카메라, 책상 점, 남은 장수만 본다

먼저 빈 책상(과자만 치움)을 한 장 찍고, 화면의 노란 선에 맞춰 과자를 세우며 40장을 찍는다.
  스페이스: 찍기 (손을 뺀 뒤)   b: 방금 것 지우고 다시   n: 이 장 건너뛰기   q: 그만 (다음에 이어서)
책상에는 과자와 접시만 둔다. 컵, 병, 휴지, 충전기가 라벨 없이 찍히면 그 물건을 배경으로 가르치게 된다.
책상 밖은 회색으로 가려 저장한다. 책상 점을 찍은 뒤 카메라를 옮겼으면 환자 화면의 [시선 맞추기]에서 점부터 다시 찍는다.
눈으로 고르기를 켠 화면이 있으면 카메라를 쓰고 있으니 먼저 끈다. 저장 위치: vision/datasets/raw/<날짜>_snack_desk/ (git 제외)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE / "backend/gaze")]
GRAY = 114                                       # vision/capture/auto.py FILL과 같은 값
WINDOW = "desk photos"


def main_folder(here: Path = HERE) -> Path:
    """사진과 책상 점이 있는 원래 저장소. 작업 폴더를 나눠 써도(git worktree) 사진이 한곳에 모이고, 작업 폴더를 지워도 남는다."""
    r = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True)
    return Path(r.stdout.strip()).parent if r.returncode == 0 else here


class Table:
    """책상 점 → 화소. grid: 점 사이 (가로, 세로) cm. corners: 먼 왼쪽, 먼 오른쪽, 가까운 오른쪽, 가까운 왼쪽 화소 (gaze_real.Table과 같음)."""

    def __init__(self, grid, corners):
        self.w, self.d = grid
        cm = np.float32([(0, self.d), (self.w, self.d), (self.w, 0), (0, 0)])
        self.m = cv2.getPerspectiveTransform(cm, np.float32(corners))

    def px(self, points) -> np.ndarray:
        return cv2.perspectiveTransform(np.float32(points)[None], self.m)[0]

    def outside(self, shape, margin: float) -> np.ndarray:
        """책상 점에서 margin cm 넘게 벗어난 화소 (True = 가린다)."""
        keep = np.zeros(shape[:2], np.uint8)
        a, b, c, d = -margin, self.w + margin, -margin, self.d + margin
        cv2.fillConvexPoly(keep, np.int32(self.px([(a, c), (b, c), (b, d), (a, d)]).round()), 1)
        return keep == 0


def shots(c: dict) -> list:
    """찍을 것 [(자리 번호, 장 번호, 자리, 방향)]. 0번 자리는 빈 책상."""
    return [(0, 1, None, None)] + [(p, k, at, turn) for p, at in enumerate(c["places"], 1) for k, turn in enumerate(c["turns"], 1)]


def folder(root: Path, shot) -> Path:
    return root / f"place{shot[0]}" / f"{shot[1]:02d}"


def left(root: Path, c: dict) -> list:
    return [s for s in shots(c) if not (folder(root, s) / "meta.json").exists()]


def spot(table: Table, c: dict, at, turn) -> tuple:
    """안내선의 (가운데, 한 끝, 다른 끝) 화소."""
    x, y, a = at[0] * table.w, at[1] * table.d, np.radians(turn)
    dx, dy = np.cos(a) * c["line_cm"] / 2, np.sin(a) * c["line_cm"] / 2
    return tuple(table.px([(x, y), (x - dx, y - dy), (x + dx, y + dy)]))


def placed(img, empty, table: Table, c: dict, at) -> int:
    """안내한 자리 둘레에서 빈 책상과 달라진 화소 수. 전체 밝기가 바뀐 것은 뺀다."""
    x, y, r = at[0] * table.w, at[1] * table.d, c["near_cm"]
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.int32(table.px([(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]).round()), 1)
    diff = img.astype(np.float32) - empty
    diff -= np.median(diff[~table.outside(img.shape, 0)], axis=0)
    return int(((np.abs(diff).max(2) > c["seen"]) & (m > 0)).sum())


def save(root: Path, shot, img, table: Table, c: dict) -> Path:
    """한 장. 다 쓴 뒤에 이름을 바꾼다 (도중에 꺼져도 반쪽이 남지 않게)."""
    dst, (p, _, at, turn) = folder(root, shot), shot
    part = dst.with_name(dst.name + "_partial")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    img = img.copy()
    img[table.outside(img.shape, c["margin_cm"])] = GRAY
    if not cv2.imwrite(str(part / "color.png"), img):
        raise OSError(f"사진을 쓰지 못했어요: {part}")
    meta = {"format": 1, "camera": "desk", "objects": [] if p == 0 else [{"name": "snack", "posture": "standing"}], "taken": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            "grid_cm": [table.w, table.d], "table_to_px": table.m.tolist(), "place": None if p == 0 else {"at": list(at), "turn": turn},
            "snack_px": None if p == 0 else spot(table, c, at, turn)[0].tolist()}      # 사람이 맞춘 자리라 몇 cm 다를 수 있다
    (part / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    part.rename(dst)
    return dst


class Session:
    """누른 키에 따라 찍는다. 창과 카메라를 모른다 (shoot: 지금 장면 한 장)."""

    def __init__(self, root: Path, c: dict, table: Table, shoot, sleep=time.sleep):
        self.root, self.c, self.table, self.shoot, self.sleep = root, c, table, shoot, sleep
        self.todo, self.last, self.note, self.anyway = left(root, c), None, "", False

    @property
    def shot(self):
        return self.todo[0] if self.todo else None

    def press(self, key: str) -> None:
        sure, self.anyway, self.note = self.anyway, False, ""
        if key == "b":
            return self._back()
        if self.shot is None:
            return
        if key == "n" and self.shot[0]:                       # 빈 책상은 건너뛰지 않는다: 과자가 놓였는지 볼 때 쓴다
            self.todo.pop(0)
        elif key == " ":
            self._take(sure)

    def _take(self, sure: bool) -> None:
        a = self.shoot()
        self.sleep(self.c["still_s"])
        img = self.shoot()
        inside = ~self.table.outside(img.shape, self.c["margin_cm"])
        if np.abs(img.astype(np.float32) - a)[inside].mean() > self.c["still"]:
            self.note = "움직이고 있어요. 손을 빼고 다시 눌러 주세요"
            return
        if self.shot[0] and not sure:
            empty = cv2.imread(str(folder(self.root, (0, 1)) / "color.png")).astype(np.float32)
            if placed(img, empty, self.table, self.c, self.shot[2]) < self.c["seen_px"]:
                self.note, self.anyway = "선 자리에 과자가 안 보여요. 맞게 놓였으면 한 번 더 누르세요", True
                return
        save(self.root, self.shot, img, self.table, self.c)
        self.last = self.todo.pop(0)
        self.note = "찍었어요"

    def _back(self) -> None:
        """이번에 켠 뒤 방금 찍은 한 장만 지운다."""
        if self.last is None:
            self.note = "지울 사진이 없어요"
            return
        shutil.rmtree(folder(self.root, self.last))
        self.todo.insert(0, self.last)
        self.last, self.note = None, "방금 것을 지웠어요. 다시 찍어 주세요"


def view(img, s: Session) -> np.ndarray:
    """창에 보일 그림: 저장될 모양(가린 것) 위에 안내선과 글."""
    from desk_view import write
    pic = img.copy()
    pic[s.table.outside(img.shape, s.c["margin_cm"])] = GRAY
    if s.shot is None:
        lines = ["다 찍었어요. q를 누르세요"]
    elif s.shot[0] == 0:
        lines = ["과자를 치우고 접시만 둔 채 스페이스"]
    else:
        mid, a, b = (tuple(int(v) for v in p) for p in spot(s.table, s.c, *s.shot[2:]))
        cv2.circle(pic, mid, 26, (0, 220, 255), 1)
        for p, q in ((a, b),):                                # 가운데를 비워 과자가 보이게
            cv2.line(pic, p, tuple(np.int32(np.add(p, np.subtract(p, q) * 0.4)).tolist()), (0, 220, 255), 2)
            cv2.line(pic, q, tuple(np.int32(np.add(q, np.subtract(q, p) * 0.4)).tolist()), (0, 220, 255), 2)
        lines = [f"{len(shots(s.c)) - len(s.todo)}/{len(shots(s.c)) - 1}  동그라미 안에, 넓은 면을 노란 선과 나란히 세우기"]
    pic = cv2.resize(pic, None, fx=1.5, fy=1.5)
    h, w = pic.shape[:2]
    texts = [(lines[0], w // 2, 24, 22), ("스페이스 찍기 · b 다시 · n 건너뛰기 · q 그만", w // 2, h - 22, 18)]
    return write(pic, texts + ([(s.note, w // 2, 58, 22)] if s.note else []))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--preview", help="--check와 같이: 저장될 모양(책상 밖을 가린 것) 한 장을 이 파일에 쓴다")
    a = ap.parse_args()
    c = yaml.safe_load((HERE / "tools/config/snack_desk_photos.yaml").read_text(encoding="utf-8"))
    home = main_folder()
    setup = home / "backend/gaze/models/gaze_real_setup.json"
    if not setup.exists():
        print("책상 점이 없어요. 환자 화면의 [시선 맞추기]에서 네 점을 먼저 찍어 주세요")
        return 1
    v = json.loads(setup.read_text(encoding="utf-8"))
    table = Table(v["grid"], v["corners"])
    from cams import desk_cam
    from desk_view import Desk
    n = desk_cam()
    if n is None:
        print("책상 카메라(C270)를 찾지 못했어요")
        return 1
    desk = Desk(n)
    try:
        for _ in range(20):                                   # 밝기가 맞춰질 때까지
            img = desk.live()
        root = home / "vision/datasets/raw" / f"{datetime.now():%Y%m%d}_{c['session']}"
        s = Session(root, c, table, desk.shoot)
        print(f"책상 카메라 {n}번 {img.shape[1]}x{img.shape[0]}, 책상 점 {datetime.fromtimestamp(setup.stat().st_mtime):%m-%d %H:%M}, 남은 사진 {len(s.todo)}장, 저장 {root}", flush=True)
        if a.check:
            if a.preview:
                img[table.outside(img.shape, c["margin_cm"])] = GRAY
                cv2.imwrite(a.preview, img)
            return 0
        while True:
            cv2.imshow(WINDOW, view(desk.live(), s))
            k = cv2.waitKey(15) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k in (ord(" "), ord("b"), ord("n")):
                s.press(chr(k))
                if s.note:
                    print(s.note, flush=True)
        print(f"남은 사진 {len(left(root, c))}장. {root}")
        return 0
    finally:
        desk.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
