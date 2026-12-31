"""환자 화면의 눈으로 고르기에 쓰는 책상 시선: 카메라 두 대, 물건 찾기, 책상 점과 보정 저장. backend/app/desk_child.py가 부른다.

로봇에 아무것도 보내지 않는다. 영상은 메모리에서만 쓰고 저장하지 않는다.
"""
import json, os, threading, time
from collections import deque

import cv2
import numpy as np

import calib as cb  # noqa: F401  (desk_child가 여기서 가져다 쓴다)
import desk_seg  # noqa: F401
import gaze_real as gr
from cams import FACE, capture, desk_cam, desk_flip, fix_desk, is_url, open_cam

LIMIT = 8.0                                # 시선이 대상에서 이 각도(도) 안이면 그것을 보는 것
SPEECH = deque(maxlen=20)                  # 화면이 읽어 줄 안내 [(번호, 글)]
S = {"table": None, "items": [], "skipped": [], "cards": None}      # 실행 중 쓰는 것들 (desk_child.Desk가 채움). cards: 예·아니오 점을 쓰는지


def say(text):
    print("[안내]", text, flush=True)
    SPEECH.append((SPEECH[-1][0] + 1 if SPEECH else 1, text))


class FaceLoop(threading.Thread):
    """얼굴 카메라 → 시선 각도 (보정 때 눈 위치에서 본 좌우·위아래 도). 영상은 메모리에만."""

    def __init__(self, est, window):
        super().__init__(daemon=True)
        self.est, self.window = est, window
        self.gaze, self.ok, self.jpg, self.fps = {"state": "noface", "angle": None, "t": 0.0}, False, None, 0.0
        self.recent = deque()

    def run(self):
        cap, n, t0 = None, 0, time.time()
        while True:
            if cap is None or not cap.isOpened():
                cap = capture(FACE)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.est.cam_size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.est.cam_size[1])
                if not cap.isOpened():
                    self.ok = False
                    cap.release()
                    cap = None
                    time.sleep(1)
                    continue
            ok, frame = cap.read()
            if not ok:
                self.ok = False
                cap.release()
                cap = None
                time.sleep(0.5)
                continue
            self.ok, now = True, time.time()
            try:
                feat, blink = self.est.extract_features(frame)
            except Exception as e:                          # 한 장 실패로 멈추지 않게
                print("시선 계산 오류:", repr(e), flush=True)
                feat, blink = None, False
            if S.get("calib"):
                S["calib"].feed(feat, blink)
            g = {"state": "noface" if feat is None else "blink" if blink else "ok", "angle": None, "t": now}
            if feat is None:
                self.recent.clear()
            elif not blink and S.get("calibrated"):
                self.recent.append((now, self.est.predict(np.array([feat]))[0]))
                while now - self.recent[0][0] > self.window:   # 중앙값으로 떨림 줄이기 (gaze_real.Gaze.read와 같음)
                    self.recent.popleft()
                g["angle"] = np.median([a for _, a in self.recent], axis=0).tolist()
            self.gaze = g
            self.jpg = cv2.imencode(".jpg", cv2.flip(frame, 1), [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes()
            n += 1
            if now - t0 >= 2:
                self.fps, n, t0 = n / (now - t0), 0, now


class DeskLoop(threading.Thread):
    """책상 카메라(C270) 최신 장면."""

    def __init__(self, turn=False):
        """turn: 화면에 보일 사진(jpg)만 왼쪽으로 90도 돌린다. frame은 그대로."""
        super().__init__(daemon=True)
        self.turn, self.frame, self.jpg, self.ok, self.t = turn, None, None, False, 0.0

    def run(self):
        cap, flip = None, ""
        while True:
            if cap is None:
                n = desk_cam()
                if n is None:
                    self.ok = False
                    time.sleep(2)
                    continue
                flip = "" if is_url(n) else desk_flip()
                try:
                    cap = open_cam(n)
                except SystemExit:
                    self.ok = False
                    time.sleep(1)
                    continue
            ok, frame = cap.read()
            if not ok:
                self.ok = False
                cap.release()
                cap = None
                time.sleep(0.5)
                continue
            frame = fix_desk(frame, flip)
            self.ok, self.frame, self.t = True, frame, time.time()
            shown = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE) if self.turn else frame
            self.jpg = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def find():
    """책상을 찍어 물건마다 책상 위치(cm)와 시선 각도. (물건, 뺀 것, 오류 글). gaze_real.look과 같은 규칙."""
    desk, table = S["desk"], S["table"]
    if table is None:
        return [], [], "책상 점을 아직 안 찍었어요"
    if not desk.ok or desk.frame is None or time.time() - desk.t > 1.0:
        return [], [], "책상 카메라 사진이 없어요"
    try:
        objs = S["seg"](desk.frame.copy())
    except Exception as e:
        return [], [], f"물건 찾기 오류 ({e!r})"
    cards = [table.angle(*c, gr.CARD_HEIGHT) for c in table.cards] if S["cards"] else []
    w, d = table.grid
    items, skipped = [], []
    for o in objs:
        a, b, c, e = o.box
        x, y = table.cm((a + c) / 2, e - min((c - a) / 4, (e - b) / 2))      # 물건이 책상에 닿은 자리의 가운데
        ang = table.angle(x, y, gr.HEIGHT.get(o.label, gr.HEIGHT.get(o.name, 4)))
        it = {"label": o.label, "name": o.name, "box": list(o.box), "xy": [float(x), float(y)], "angle": [float(v) for v in ang]}
        if not (-10 < x < w + 10 and -10 < y < d + 10):
            skipped.append({**it, "why": "책상 밖"})
        elif cards and min(gr.apart(ang, k) for k in cards) <= gr.APART:
            skipped.append({**it, "why": "예/아니오 카드 옆"})
        else:
            items.append(it)
    return sorted(items, key=lambda i: i["xy"][0]), skipped, ""


def seen_at(table, ang):
    """화면에 그릴 내 시선의 자리 (카메라 화소). 물건이나 카드를 보고 있으면 그 높이에서 만나는 곳을 그린다:
    책상 면으로만 계산하면 키 큰 병을 볼 때 병 뒤쪽에 찍힌다. 그리기만 하고, 고르는 계산(각도)에는 쓰지 않는다."""
    near = [(gr.apart(ang, it["angle"]), gr.HEIGHT.get(it["label"], 4)) for it in list(S["items"])]
    near += [(gr.apart(ang, table.angle(*c, gr.CARD_HEIGHT)), gr.CARD_HEIGHT) for c in (table.cards if S["cards"] else [])]
    off, z = min(near, default=(LIMIT, 0))
    x, y = table.hit(ang)
    if off < LIMIT:
        k = 1 - z / table.eye[2]                              # 눈에서 그 점까지 간 비율
        x, y = table.eye[0] + (x - table.eye[0]) * k, table.eye[1] + (y - table.eye[1]) * k
    return table.px(x, y)


def write_file(path, write):
    """쓰다가 꺼져도 전 파일이 남게 옆에 쓴 뒤 바꾼다."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write(path + ".tmp")
    os.replace(path + ".tmp", path)


def make_table(**v):
    """환자 화면의 예·아니오 자리는 1번(예)과 2번(아니오) 점 (2026-12-28 사용자)."""
    table = gr.Table(**v)
    table.cards = table.points[:2]
    return table


def use_table(table):
    """새 책상 점을 저장하고 쓴다."""
    def dump(p):
        with open(p, "w") as f:
            json.dump({"grid": list(table.grid), "eye": list(table.eye_arg), "corners": table.corners}, f)
    write_file(gr.SETUP, dump)
    S["table"], S["items"], S["skipped"] = table, [], []


def use_calib(table, est):
    """9점 보정이 끝난 뒤: 보정과 책상 점을 함께 저장하고 쓴다."""
    write_file(gr.model_path(S["engine"]), est.save_model)
    use_table(table)
    S["est"].geo, S["est"].table = est.geo, table
    S["face"].recent.clear()
    S["calibrated"] = True
