"""시선으로 고른 물건을 로봇(ACT)이 건네주는 웹 화면. 기본은 모의 (로봇 서버 없이 가짜 로봇).

  ./run_fetch.sh                                   # 모의: 화면 안의 가짜 로봇 (장비 안 움직임)
  ./run_fetch.sh --robot http://127.0.0.1:8765     # 로봇 서버(tools/act/fetch_server.py)에 잇는다. 그 서버도 기본은 모의, --real일 때만 팔이 움직인다
  ./run_fetch.sh --seg manual                      # 물건 찾기를 웹에서 손으로 등록한 상자로 (기본 rfdetr: 학습한 RF-DETR, GAZE_SEG_RUN=<폴더>)
  ./run_fetch.sh --mouse --seg manual              # 시연: 시선 엔진 없이 책상 화면 위 마우스가 시선 대신 (흐름·화면 보기용, GPU 필요 없음)

보정은 화면의 [위치·시선 보정]에서 한다 (calib.py): 책상 점 4개 찍기 → 점 9개 보기. 카메라·책상·의자를 옮기면 다시 한다.
저장 파일은 실제 물건 모드(run_real.sh --setup --calib)와 같다.

시작하면 먼저 책상 가운데 점(5번)을 보게 해서 그 사람의 시선에 맞춘다 (--no-align이면 건너뜀). 가운데 점은 물건으로 가리지 않는다.
흐름은 flow.py, 확인 입력은 confirm.py, 물건 찾기는 desk_seg.py. 얼굴 영상은 메모리에서만 쓰고 저장하지 않는다.
화면의 [중지] 버튼(또는 Space)은 새 동작 명령을 멈추게 할 뿐, 비상정지 버튼을 대신하지 않는다.
"""
import argparse, json, os, sys, threading, time, webbrowser
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from flask import Flask, Response, jsonify, request, send_from_directory

WEB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(WEB), "gaze"))
sys.path.insert(0, WEB)
from common import FACE, MODELS, capture, desk_cam, desk_flip, fix_desk, is_url, open_cam  # noqa: E402
import gaze_real as gr  # noqa: E402  (Table, EngineEstimator, 보정 파일, 물건 높이)
import actions  # noqa: E402
import calib as cb  # noqa: E402
import desk_seg  # noqa: E402
import flow as fl  # noqa: E402
from confirm import Either, GazeCards, HeadNod, Voice, asked, loud  # noqa: E402
from bedside_core.dialog.emergency_words import classify  # noqa: E402  (경로는 confirm.py가 넣는다)
from ear import Ear  # noqa: E402
from manager_link import MOCK_DOMAIN, domain, screen_lost  # noqa: E402
from mock_robot import MockRobot  # noqa: E402
from robot_link import RobotLink  # noqa: E402
from topview import top_view  # noqa: E402
from tts import EdgeVoice  # noqa: E402

STATIC = os.path.join(WEB, "static")
ITEM_NAMES = os.path.join(WEB, "../../ros2_ws/src/bedside_bringup/config/items.yaml")      # 물건을 말로 부르는 이름 (팀 공용)
SNACK_SPOT = os.path.join(MODELS, "snack_spot.json")       # 책상 화면에서 정한 과자 자리 (카메라 화소)
STOP = threading.Event()
SPEECH = deque(maxlen=20)                  # 브라우저가 읽어 줄 안내 [(번호, 글)]
app = Flask(__name__, static_folder=None)
S = {"table": None}                        # 실행 중 쓰는 것들 (main에서 채움). table은 책상 점을 찍기 전에는 None
GATE = threading.Lock()                    # 보정과 고르기가 동시에 시작되지 않게
BUSY = (fl.ALIGN, fl.SELECT, fl.CONFIRM, fl.RUN)


def say(text):
    print("[안내]", text, flush=True)
    i = SPEECH[-1][0] + 1 if SPEECH else 1
    S["talk"] = [i, time.monotonic(), 3.0 + 0.25 * len(text), None]      # 번호, 시작, 화면이 끝을 안 알려 줄 때 기다릴 시간, 끝난 때
    SPEECH.append((i, text))
    if S.get("voice"):
        S["voice"].prepare(text)                    # 화면이 받으러 오기 전에 미리 만든다 (한 문장 약 1초)


def quiet():
    """안내가 끝난 때 (monotonic). 아직 말하는 중이면 None."""
    if not S.get("talk"):
        return 0.0
    _, begin, long, end = S["talk"]
    if end is None and time.monotonic() - begin > long:
        end = begin + long
    return None if end is None else end + 0.2                 # 방 울림


def heard(text, conf, rms, t0):
    """듣는 스레드에서. 들은 글은 화면에만 보이고 저장하거나 찍지 않는다."""
    S["heard"] = [text, time.time()]
    f = S["flow"]
    moving = f.state == fl.RUN and (f.robot_state or {}).get("state") != "handover"
    if classify(text, moving) and (f.state in BUSY or S["calib"].active):      # "멈춰", "아파"는 안내 중에도 듣는다
        print("⛔ 음성으로 중지", flush=True)
        f.stop("음성")
        S["calib"].cancel()
    elif S["voice_in"]:
        if f.state == fl.CONFIRM:
            return S["voice_in"].hear(text, conf, rms, t0)
        end, names = quiet(), asked(text, S["names"])
        if names and end is not None and t0 >= end and loud(conf, rms):
            f.ask_name(names, t0)


class FaceLoop(threading.Thread):
    """얼굴 카메라 → 시선 각도 (보정 때 눈 위치에서 본 좌우·위아래 도). 영상은 메모리에만."""

    def __init__(self, est, window):
        super().__init__(daemon=True)
        self.est, self.window = est, window
        self.gaze, self.ok, self.jpg, self.fps = {"state": "noface", "angle": None, "t": 0.0}, False, None, 0.0
        self.recent = deque()

    def run(self):
        cap, n, t0 = None, 0, time.time()
        while not STOP.is_set():
            if cap is None or not cap.isOpened():
                cap = capture(FACE)
                size = getattr(self.est, "cam_size", None)
                if size:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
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
            if S.get("expression"):
                S["expression"].feed(frame)
            try:
                feat, blink = self.est.extract_features(frame)
            except Exception as e:                          # 한 장 실패로 멈추지 않게
                print("시선 계산 오류:", repr(e), flush=True)
                feat, blink = None, False
            if S.get("calib"):
                S["calib"].feed(feat, blink)
            g = {"state": "noface" if feat is None else "blink" if blink else "ok", "angle": None, "t": now,
                 "head": None if feat is None else getattr(self.est, "head", None)}      # 고개짓 (깜빡이는 동안에도 준다)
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
        if cap is not None:
            cap.release()


class MouseGaze:
    """시연용: 시선 엔진 대신 책상 화면 위 마우스 위치. FaceLoop와 같은 모양(gaze, ok, jpg, fps)으로 흐름에 넣는다.
    물건 상자 안이면 그 물건의 각도, 예/아니오 카드 근처면 카드 각도, 아니면 책상 면의 각도. 흐름·확인 코드는 그대로 쓴다."""
    CARD_PX = 45

    def __init__(self):
        self.gaze, self.ok, self.jpg, self.fps = {"state": "noface", "angle": None, "t": 0.0}, True, None, 0.0

    def start(self):
        pass

    def set(self, u, v):
        now = time.time()
        if u is None or v is None:
            self.gaze = {"state": "noface", "angle": None, "t": now}
            return
        table = S["table"]
        if table is None:
            return
        ang = None
        for it in list(S["flow"].items):
            a, b, c, e = it["box"]
            if a <= u <= c and b <= v <= e:
                ang = list(it["angle"])
                break
        if ang is None:
            for c in table.cards if S["cards"] else []:
                cu, cv = table.px(*c)
                if (u - cu) ** 2 + (v - cv) ** 2 <= self.CARD_PX ** 2:
                    ang = [float(x) for x in table.angle(*c, gr.CARD_HEIGHT)]
                    break
        if ang is None:
            ang = [float(x) for x in table.angle(*table.cm(u, v))]
        self.gaze = {"state": "ok", "angle": ang, "t": now, "spot": [u, v]}


class DeskLoop(threading.Thread):
    """책상 카메라(C270) 최신 장면. app.py DeskWorker와 같다 (뒤집기 포함)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.frame, self.jpg, self.ok, self.t = None, None, False, 0.0

    def run(self):
        cap, flip = None, ""
        while not STOP.is_set():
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
            self.jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        if cap is not None:
            cap.release()


LOOKING = threading.Lock()                 # 물건 찾기 모델을 두 곳(시작할 때, Tracker)에서 동시에 부르지 않는다
TRACK_S = 0.5                              # 고르는 동안 책상을 다시 보는 간격 (초). 모델이 느리면 그만큼 늦어진다


def look():
    with LOOKING:
        return _look()


class Tracker(threading.Thread):
    """고르거나 확인하는 동안 책상을 계속 다시 본다. flow는 기다리지 않고 최근 것(seen)을 가져간다 (2026-12-28 사용자: 물건을 옮겨도 따라가게)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.last = None

    def seen(self):
        return self.last

    def run(self):
        while not STOP.is_set():
            f = S.get("flow")
            if f is not None and f.state in (fl.SELECT, fl.CONFIRM):
                t = time.monotonic()                       # flow의 시계와 같다. 찍기 시작한 때
                items, skipped, err = look()
                self.last = (items, skipped, err, t)
            time.sleep(TRACK_S)


def _look():
    """찾은 물건에 할 일(actions.py)을 붙인다. 말로 고를 때는 과자 자리를 안 정했어도 "과자 줘"를 받는다 (자리는 로봇이 스스로 찾는다)."""
    items, skipped, err = _find()
    items = [actions.add(i) for i in items]
    if S.get("manager"):                                      # manager에는 물 따르기가 없다: 따르겠다고 묻고 병을 가져다주지 않는다
        items = [{k: v for k, v in i.items() if k != "do"} if i.get("do") is actions.POUR else i for i in items]
    if not err and S["flow"].mode == "voice" and not any(i["label"] == actions.SNACK for i in items):
        items.append(actions.add({"label": actions.SNACK, "angle": [0.0, 0.0]}))
    return items, skipped, err


def _find():
    """책상을 찍어 세그멘테이션 → 물건마다 책상 위치(cm)와 시선 각도. (물건, 뺀 것, 오류 글). gaze_real.look과 같은 규칙."""
    desk, table, seg = S["desk"], S["table"], S["seg"]
    talk = S["flow"].mode == "voice"                          # 말로 고르면 시선 각도가 필요 없어 책상 점이 없어도 된다
    if table is None and not talk:
        return [], [], "책상 점을 아직 안 찍었어요"
    if not desk.ok or desk.frame is None or time.time() - desk.t > 1.0:
        return [], [], "책상 카메라 사진이 없어요"
    frame = desk.frame.copy()
    try:
        objs = seg(frame)
    except Exception as e:
        return [], [], f"물건 찾기 오류 ({e!r})"
    if S.get("snack") and not any(o.label == actions.SNACK for o in objs):      # 모델이 과자를 모르는 동안은 정해 둔 자리를 쓴다
        objs = [*objs, SimpleNamespace(**actions.spot_box(S["snack"]))]
    if table is None:                                          # 자리가 바뀐 것을 따라가는 데만 쓰는 어림 각도 (화면 12칸에 1도)
        h, w = frame.shape[:2]
        return sorted([{"label": o.label, "name": o.name, "conf": round(o.conf, 2), "box": list(o.box), "poly": o.poly, "on_center": False,
                        "angle": [((o.box[0] + o.box[2]) / 2 - w / 2) / 12, (h / 2 - (o.box[1] + o.box[3]) / 2) / 12]} for o in objs], key=lambda i: i["angle"][0]), [], ""
    cards = [table.angle(*c, gr.CARD_HEIGHT) for c in table.cards] if S["cards"] else []
    w, d = table.grid
    cu, cv = table.px(*table.points[4])
    items, skipped = [], []
    for o in objs:
        a, b, c, e = o.box
        x, y = table.cm((a + c) / 2, e - min((c - a) / 4, (e - b) / 2))      # 물건이 책상에 닿은 자리의 가운데
        ang = table.angle(x, y, gr.HEIGHT.get(o.label, gr.HEIGHT.get(o.name, 4)))
        it = {"label": o.label, "name": o.name, "conf": round(o.conf, 2), "box": list(o.box), "poly": o.poly,
              "xy": [round(float(x), 1), round(float(y), 1)], "angle": [float(v) for v in ang],
              "on_center": bool(a - 10 < cu < c + 10 and b - 10 < cv < e + 10)}     # 시작할 때 볼 가운데 점을 가림
        if not (-10 < x < w + 10 and -10 < y < d + 10):
            skipped.append({**it, "why": "책상 밖"})
        elif cards and min(fl.apart(ang, k) for k in cards) <= gr.APART:
            skipped.append({**it, "why": "예/아니오 카드 옆"})
        else:
            items.append(it)
    return sorted(items, key=lambda i: i["xy"][0]), skipped, ""


class FlowLoop(threading.Thread):
    def run(self):
        last = 0.0
        while not STOP.is_set():
            face, desk = S["face"], S["desk"]
            if S.get("manager") and screen_lost(S["flow"].state, S.get("page_at", 0.0), time.monotonic()):
                S["flow"].stop("화면 끊김")                       # 로봇 서버와 달리 manager·robot은 화면이 꺼져도 모른다
            if S["flow"].state != fl.RUN and time.time() - last > 1.0:     # 실행 중이 아닐 때도 로봇 상태를 보여 준다 (실행 중에는 flow가 묻는다)
                last, S["robot_info"] = time.time(), S["robot"].state()
            g = face.gaze
            fresh = time.time() - g["t"] < 0.5                 # 0.5초보다 오래된 시선은 쓰지 않는다 (카메라가 멈춘 것)
            try:
                S["flow"].tick(g, face.ok and fresh, desk.ok and time.time() - desk.t < 1.0)
            except Exception as e:                          # 흐름 오류는 멈춘 상태로 보여 준다
                print("흐름 오류:", repr(e), flush=True)
                S["flow"].stop("오류")
            try:
                S["calib"].step()
            except Exception as e:
                print("보정 오류:", repr(e), flush=True)
                S["calib"].cancel("보정 중 오류가 났어요. 전 보정은 그대로예요")
            time.sleep(0.03)


def write_file(path, write):
    """쓰다가 꺼져도 전 파일이 남게 옆에 쓴 뒤 바꾼다."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write(path + ".tmp")
    os.replace(path + ".tmp", path)


def make_table(**v):
    """이 웹의 카드 자리는 1번(예)과 2번(아니오) 점 (2026-12-28 사용자). 실제 물건 모드(gaze_real)는 1번과 3번 그대로."""
    table = gr.Table(**v)
    table.cards = table.points[:2]
    return table


def note_of(table):
    return f"점 {table.grid[0]:.0f}x{table.grid[1]:.0f}cm, 눈 {table.eye_arg[0]:.0f}/{table.eye_arg[1]:.0f}cm"


def use_table(table):
    """새 책상 점을 저장하고 고르기에 쓰는 각도를 모두 바꾼다."""
    def dump(p):
        with open(p, "w") as f:
            json.dump({"grid": list(table.grid), "eye": list(table.eye_arg), "corners": table.corners}, f)
    write_file(gr.SETUP, dump)
    f = S["flow"]
    with f.lock:
        S["table"], S["setup_note"] = table, note_of(table)
        if S["cards"]:
            S["want_cards"] = True
            why = set_cards(True)                          # 새 점의 각도로. 너무 가까우면 카드를 끈다
            if why:
                print("카드를 껐어요:", why, flush=True)
                S["want_cards"] = False
                if set_cards(False):                       # 다른 방법이 없으면 그대로 두지 않고 시작을 막는다
                    S["cards"].cards, S["other"] = [], False
        f.align_at = table.angle(*table.points[4]) if S["align"] else None
        f.items, f.skipped = [], []
        if S.get("tracker"):
            S["tracker"].last = None


def use_calib(table, est):
    """9점 보정이 끝난 뒤: 보정과 책상 점을 함께 저장하고 쓴다."""
    write_file(gr.model_path(S["engine"]), est.save_model)
    use_table(table)
    S["est"].geo, S["est"].table = est.geo, table
    S["face"].recent.clear()
    S["calibrated"] = True


def jpeg(data, name):
    if data is None:
        return f"{name} 사진 없음", 503
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/")
def index():
    return send_from_directory(STATIC, "fetch.html")


@app.get("/static/<path:p>")
def static_file(p):
    return send_from_directory(STATIC, p)


@app.get("/api/face.jpg")
def face_jpg():
    return jpeg(S["face"].jpg, "얼굴")


@app.get("/api/desk.jpg")
def desk_jpg():
    return jpeg(S["desk"].jpg, "책상")


@app.get("/api/speech/<int:n>.mp3")
def speech_mp3(n):
    """안내 n번의 자연스러운 음성 (edge-tts). 못 만들면 503 → 화면이 브라우저 음성으로 읽는다. 안내로 나온 글만 읽는다."""
    text = next((t for i, t in list(SPEECH) if i == n), None)
    data = S["voice"].get(text) if text and S.get("voice") else None
    if not data:
        return "음성 없음", 503
    return Response(data, mimetype="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/robot/camera.jpg")
def robot_jpg():
    return jpeg(S["robot"].camera(), "로봇")


def set_cards(on):
    """확인 질문에 받을 답을 정한다: 고개짓, 음성, (고르면) 카드. 고르는 중이 아닐 때만 부른다. 못 켜면 이유."""
    table, f = S["table"], S.get("flow")
    talk = S["mode"] == "voice"                               # 음성 모드는 말로만 답한다
    on, nod = on and not talk, S["nod"] and not talk
    angles = [table.angle(*c, gr.CARD_HEIGHT) for c in table.cards] if table else []
    if on and angles and fl.apart(*angles) <= gr.APART:
        return f"1번과 2번 점이 눈에서 {fl.apart(*angles):.0f}도밖에 안 떨어져 있어 예와 아니오를 헷갈릴 수 있어요. {gr.APART:.0f}도 넘게 띄워 주세요"
    cards = GazeCards(fl.Dwell, angles, fl.CONFIRM_HOLD, fl.LIMIT) if on else None
    ways = [w for w in (HeadNod() if nod else None, S["voice_in"], cards) if w]
    if not ways:
        return "답할 방법이 하나는 있어야 해요"
    ask = [w for w in ("맞으면 고개를 두 번 끄덕이고, 아니면 저어 주세요." if nod else "", "예 카드나 아니오 카드를 봐 주세요." if cards else "",
                       ("네, 아니로 말씀하셔도 돼요." if nod or cards else Voice.ask) if S["voice_in"] else "") if w]
    confirm = Either(*ways, ask=" ".join(ask))
    S["cards"], S["other"] = cards, nod or bool(cards)
    if f:
        with f.lock:
            f.confirm = confirm
        if S.get("tracker"):
            S["tracker"].last = None                       # 카드 옆이라 뺀 물건이 달라진다
    S["confirm"] = confirm
    return ""


@app.post("/api/cards")
def cards_switch():
    on = (request.get_json(silent=True) or {}).get("on")
    if not isinstance(on, bool):
        return jsonify(ok=False, msg="on은 참이나 거짓"), 400
    with GATE:
        why = not_now() or ("음성 모드에서는 카드를 쓰지 않아요" if S["mode"] == "voice" else set_cards(on))
        if not why:
            S["want_cards"] = on
    return jsonify(ok=not why, msg=why), (409 if why else 200)


@app.post("/api/snack")
def snack_spot():
    """과자 자리를 정한다 (카메라 화소 u, v). 비우면 지운다. 점을 찍듯 사람이 화면에서 누른 자리이고, 로봇은 이 값을 쓰지 않는다."""
    d, frame = request.get_json(silent=True) or {}, S["desk"].frame
    at = None
    if d.get("u") is not None:
        try:
            at = [float(d["u"]), float(d["v"])]
        except (KeyError, TypeError, ValueError):
            at = [-1.0, -1.0]
        if frame is None:
            return jsonify(ok=False, msg="책상 카메라 사진이 없어요"), 400
        if not (0 <= at[0] < frame.shape[1] and 0 <= at[1] < frame.shape[0]):
            return jsonify(ok=False, msg="책상 화면 안을 눌러 주세요"), 400
    with GATE:
        why = not_now()
        if not why:
            def dump(p):
                with open(p, "w") as f:
                    json.dump(at, f)
            write_file(SNACK_SPOT, dump)
            S["snack"] = at
    return jsonify(ok=not why, msg=why), (409 if why else 200)


@app.post("/api/mode")
def mode_switch():
    """시선 모드(보고 고르기)와 음성 모드(말로 고르기)를 바꾼다."""
    mode = (request.get_json(silent=True) or {}).get("mode")
    if mode not in ("gaze", "voice"):
        return jsonify(ok=False, msg="mode는 gaze나 voice"), 400
    with GATE:
        why = not_now() or ("음성을 끄고 켠 웹이에요 (--no-voice)" if mode == "voice" and not S["voice_in"] else "")
        if not why:
            old, S["mode"] = S["mode"], mode
            why = set_cards(S["want_cards"])
            if why and S["want_cards"]:                    # 그사이 점이 바뀌어 카드를 못 켠다: 끄고 바꾼다
                S["want_cards"] = False
                why = set_cards(False)
            if why:
                S["mode"] = old
            else:
                with S["flow"].lock:
                    S["flow"].mode = mode
                    S["flow"].items, S["flow"].skipped = [], []
    return jsonify(ok=not why, msg=why), (409 if why else 200)


def ear_state():
    e, h = S["ear"], S.get("heard")
    return {"use": e is not None, "ok": bool(e and e.ok), "why": e.why if e else "", "text": h[0] if h and time.time() - h[1] < 6 else ""}


@app.post("/api/said")
def said():
    """화면이 안내 하나를 다 읽었다."""
    t = S.get("talk")
    if t and (request.get_json(silent=True) or {}).get("id") == t[0] and t[3] is None:
        t[3] = time.monotonic()
    return jsonify(ok=True)


def seen_at(table, ang, f):
    """화면에 그릴 내 시선의 자리 (카메라 화소). 물건이나 카드를 보고 있으면 그 높이에서 만나는 곳을 그린다:
    책상 면으로만 계산하면 키 큰 병을 볼 때 병 뒤쪽에 찍힌다. 그리기만 하고, 고르는 계산(각도)에는 쓰지 않는다."""
    near = [(fl.apart(ang, it["angle"]), gr.HEIGHT.get(it["label"], 4)) for it in list(f.items) if "box" in it]
    near += [(fl.apart(ang, table.angle(*c, gr.CARD_HEIGHT)), gr.CARD_HEIGHT) for c in (table.cards if S["cards"] else [])]
    off, z = min(near, default=(fl.LIMIT, 0))
    x, y = table.hit(ang)
    if off < fl.LIMIT:
        k = 1 - z / table.eye[2]                              # 눈에서 그 점까지 간 비율
        x, y = table.eye[0] + (x - table.eye[0]) * k, table.eye[1] + (y - table.eye[1]) * k
    return table.px(x, y)


@app.get("/api/flow")
def flow_state():
    S["page_at"] = time.monotonic()
    f, face, desk, table = S["flow"], S["face"], S["desk"], S["table"]
    snap = f.snapshot()
    g = face.gaze
    spot = g.get("spot")                           # 마우스 시연이면 마우스 자리 그대로
    c = S["calib"].snapshot()
    if spot is None and g.get("angle") is not None and table is not None and not c["active"] and S["mode"] == "gaze":
        spot = seen_at(table, f.fixed(g)["angle"], f)
    h, w = desk.frame.shape[:2] if desk.frame is not None else (480, 640)
    robot = S["robot"]
    top = top_view(table.to_cm, table.grid, (w, h)) if table else None
    info = snap["robot"] if snap["state"] == fl.RUN and snap["robot"] else S.get("robot_info") or {}
    if snap["state"] == fl.RUN:
        info = {**info, "connected": True}
    return jsonify(flow=snap, gaze={"state": g["state"], "spot": spot}, speech=list(SPEECH)[-1] if SPEECH else None, voice=S["voice"].title if S.get("voice") else "browser",
                   cams={"face": face.ok, "desk": desk.ok, "fps": round(face.fps, 1)},
                   cards=[table.px(*c) for c in table.cards] if table and S["cards"] else [], center=table.px(*table.points[4]) if table else None, desk_size=[w, h], top=top, snack=S.get("snack"),
                   ear=ear_state(), cards_on=S["cards"] is not None, mode=S["mode"], answers=S["flow"].confirm.title,
                   calib=c, table={"grid": list(table.grid), "eye": list(table.eye_arg)} if table else None,
                   engine=S["engine"], calibrated=S["calibrated"], seg=S["seg"].title, mouse=S["mouse"],
                   managed=bool(S.get("manager")),
                   robot_mode=(("manager" if os.environ["ROS_DOMAIN_ID"] == MOCK_DOMAIN else "real") if S.get("manager") else "mock-inapp" if isinstance(robot, MockRobot) else info.get("mode") or "?"),
                   robot_info={k: info.get(k) for k in ("connected", "state", "message", "mode", "undo")},
                   robot_url=robot.url, setup=S["setup_note"])


@app.post("/api/start")
def start():
    if S["mode"] == "gaze" and (S["table"] is None or not S["calibrated"]):
        return jsonify(ok=False, msg="먼저 [위치·시선 보정]을 해 주세요"), 400
    if not S["other"] and not (S["ear"] and S["ear"].ok):       # 답을 받을 방법이 없다
        return jsonify(ok=False, msg="대답을 들을 방법이 없어요. " + (S["ear"].why if S["ear"] else "카드 자리(1, 2번 점)를 더 띄워 주세요")), 409
    with GATE:
        ok, why = (False, "보정 중이에요") if S["calib"].active else S["flow"].start()
    return jsonify(ok=ok, msg=why), (200 if ok else 409)


def clicked():
    """요청에 담긴 책상 점 → (Table, 오류, 주의)."""
    d, frame = request.get_json(silent=True) or {}, S["desk"].frame
    if frame is None or not S["desk"].ok:
        return None, "책상 카메라 사진이 없어요", ""
    v, err, warn = cb.check_points(d.get("corners"), d.get("grid"), d.get("eye"), (frame.shape[1], frame.shape[0]))
    return (None if err else make_table(**v)), err, warn


def not_now():
    if S["calib"].active:
        return "이미 보정 중이에요"
    return "물건을 고르거나 로봇이 움직이는 중이에요. 끝난 뒤에 해 주세요" if S["flow"].state in BUSY else ""


@app.post("/api/calib/check")
def calib_check():
    """찍은 점으로 1~9번이 어디에 그려지는지. 저장하지 않는다."""
    table, err, warn = clicked()
    if err:
        return jsonify(ok=False, msg=err), 400
    return jsonify(ok=True, warn=warn, points=[table.px(*p) for p in table.points])


@app.post("/api/calib/desk")
def calib_desk():
    """책상 점만 저장 (책상 카메라만 옮겼을 때). 시선 보정은 그대로 쓴다."""
    table, err, _ = clicked()
    if err:
        return jsonify(ok=False, msg=err), 400
    with GATE:
        why = not_now()
        old = S["table"]
        if not why and not S["mouse"] and (not S["calibrated"] or old is None):
            why = "시선 보정이 없어요. 시선 보정까지 해 주세요"
        if not why and not S["mouse"] and [*old.grid, *old.eye_arg] != [*table.grid, *table.eye_arg]:
            why = "거리가 바뀌면 시선 보정도 다시 해야 해요"
        if why:
            return jsonify(ok=False, msg=why), 409
        use_table(table)
    return jsonify(ok=True)


@app.post("/api/calib/start")
def calib_start():
    """9점 시선 보정 시작. corners가 없으면 저장된 책상 점을 쓴다. 저장은 끝난 뒤에 한다."""
    if S["mouse"]:
        return jsonify(ok=False, msg="마우스 시연에는 시선 보정이 없어요"), 409
    if (request.get_json(silent=True) or {}).get("corners"):
        table, err, _ = clicked()
    else:
        table, err = S["table"], "" if S["table"] else "책상 점을 먼저 찍어 주세요"
    if not err and not S["face"].ok:
        err = "얼굴 카메라 영상이 없어요"
    if err:
        return jsonify(ok=False, msg=err), 400
    with GATE:
        why = not_now()
        if not why:
            S["calib"].start(table, S["est"])
    return jsonify(ok=not why, msg=why), (409 if why else 200)


@app.post("/api/calib/keep")
def calib_keep():
    """오차가 커도 사람이 쓰겠다고 할 때."""
    with GATE:
        why = not_now()
        ok, why = (False, why) if why else S["calib"].keep()
    return jsonify(ok=ok, msg=why), (200 if ok else 409)


@app.post("/api/calib/cancel")
def calib_cancel():
    return jsonify(ok=S["calib"].cancel())


@app.post("/api/undo")
def undo():
    i = str((request.get_json(silent=True) or {}).get("id") or "")
    with GATE:
        ok, why = (False, "보정 중이에요") if S["calib"].active else S["flow"].undo(i)
    return jsonify(ok=ok, msg=why), (200 if ok else 409)


@app.post("/api/nurse")
def nurse():
    if not S.get("manager"):
        return jsonify(ok=False), 404
    S["robot"].nurse()
    return jsonify(ok=True)


@app.post("/api/release")
def release():
    """정지 해제. 팔은 움직이지 않고, 원인이 남아 있으면 robot이 거부한다."""
    if not S.get("manager"):
        return jsonify(ok=False), 404
    ok, why = S["robot"].release()
    return jsonify(ok=ok, msg=why), (200 if ok else 409)


@app.post("/api/mouse")
def mouse():
    if not S["mouse"]:
        return jsonify(ok=False), 404
    d = request.get_json(silent=True) or {}
    try:
        u, v = float(d["u"]), float(d["v"])
    except (KeyError, TypeError, ValueError):
        u = v = None
    S["face"].set(u, v)
    return jsonify(ok=True)


@app.post("/api/stop")
def stop():
    by = (request.get_json(silent=True) or {}).get("by")
    out = S["flow"].stop(by if by in ("버튼", "Space") else "버튼")
    S["calib"].cancel()
    print("⛔ 화면에서 중지", flush=True)
    return jsonify(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", choices=[e for e in gr.REAL_ENGINES if e != "eyetrax"],   # eyetrax는 보정 파일 모양이 달라 뺀다
                   default=os.environ.get("GAZE_REAL_ENGINE", "gazetorch_vit"),
                   help="시선 엔진 (기본 gazetorch_vit, 예비 unigaze. GPU)")
    p.add_argument("--seg", default="", help="rfdetr(기본, 학습한 RF-DETR) / manual / yoloe / trained:<runs/detect/폴더>. 또는 GAZE_SEG")
    p.add_argument("--seg-conf", type=float, default=None, help="세그멘테이션 확신 기준 (trained 0.5, yoloe 0.1)")
    p.add_argument("--robot", default=os.environ.get("GAZE_ROBOT_URL", ""),
                   help="로봇 서버 주소 (fetch_server.py). 없으면 화면 안의 가짜 로봇. 토큰은 GAZE_ROBOT_TOKEN")
    p.add_argument("--manager", action="store_true",
                   help="로봇 서버 대신 manager에 보낸다 (ROS를 source하고 실행). 도메인 60(실제 로봇), 모의는 ROS_DOMAIN_ID=77")
    p.add_argument("--hold", type=float, default=fl.HOLD, help="물건 응시 시간(초)")
    p.add_argument("--no-align", action="store_true", help="시작할 때 가운데 점(5번)을 보고 시선을 맞추는 단계를 건너뛴다")
    p.add_argument("--nod", action="store_true", help="예전 옵션. 이제 가짜 로봇이면 늘 켜진다 (실제 로봇·--mouse와 함께 쓰면 오류)")
    p.add_argument("--no-nod", action="store_true", help="고개짓을 받지 않는다")
    p.add_argument("--no-voice", action="store_true", help="음성 대답을 받지 않는다 (마이크를 쓰지 않음)")
    p.add_argument("--cards", action="store_true", help="예/아니오 카드 응시도 받는다 (예 1번, 아니오 2번 점). 화면에서도 켜고 끌 수 있다")
    p.add_argument("--port", type=int, default=int(os.environ.get("GAZE_PORT", 5001)))
    p.add_argument("--mouse", action="store_true", help="시연: 시선 엔진 없이 책상 화면 위 마우스로 고른다 (보정 필요 없음)")
    p.add_argument("--voice", choices=["edge", "browser"], default=os.environ.get("GAZE_VOICE", "edge"),
                   help="안내 음성: edge(기본, 자연스러운 신경망 음성, 인터넷 필요. 안 되면 브라우저 음성) / browser(브라우저 음성만)")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--expression", default="", metavar="URL", help="표정이 평소와 다르면 간호사 화면 서버에 알린다 (예: http://127.0.0.1:8775)")
    a = p.parse_args()
    if a.manager:
        if a.robot:
            p.error("--manager와 --robot(GAZE_ROBOT_URL)은 함께 못 써요")
        os.environ["ROS_DOMAIN_ID"] = domain(os.environ)
        a.no_voice, a.no_nod, a.cards = True, True, True      # 마이크는 bedside_voice 것. 답은 예/아니오 카드
    if a.nod and a.robot:
        p.error("--nod는 아직 가짜 로봇에서만 써요 (--robot 또는 GAZE_ROBOT_URL을 빼세요)")
    if a.nod and a.mouse:
        p.error("--mouse에는 얼굴이 없어 --nod를 쓸 수 없어요")
    # 확인 질문에는 고개짓과 음성을 함께 받는다. 먼저 들어온 답을 쓴다. 카드는 --cards일 때만 (2026-12-28 사용자).
    # 고개짓 기준은 실제 얼굴로 확인하기 전이라, 실제 로봇 서버(--robot)와 --mouse(얼굴 없음)에서는 받지 않는다
    nod = not (a.no_nod or a.robot or a.mouse)
    if a.no_voice and not nod and not a.cards:
        p.error("답할 방법이 없어요. 음성, 고개짓, --cards 가운데 하나는 켜 주세요")

    table, note = None, "점 안 찍음"
    try:
        with open(gr.SETUP) as f:
            table = make_table(**json.load(f))
        note = note_of(table)
    except (OSError, ValueError, TypeError) as e:
        print(f"책상 점 설정이 없어요 ({type(e).__name__}). 화면의 [위치·시선 보정]에서 찍어 주세요", flush=True)
    if a.mouse:
        est, calibrated, a.engine = None, True, "마우스 (시연, 시선 대신)"
    else:
        est = gr.EngineEstimator(a.engine)
        est.table = table
        calibrated = False
        try:
            est.load_model(gr.model_path(a.engine))
            calibrated = True
        except (OSError, ValueError, KeyError) as e:
            print(f"시선 보정이 없어요 ({type(e).__name__}). 화면의 [위치·시선 보정]에서 해 주세요", flush=True)
    seg = desk_seg.make(a.seg, os.path.join(MODELS, "web_items.json"), a.seg_conf)
    with open(ITEM_NAMES, encoding="utf-8") as f:
        things = yaml.safe_load(f)
    names = [v["names"] + (["물병"] if "물" in v["names"] else []) for v in things.values()]
    if a.manager:
        import manager_link
        robot = manager_link.connect({n: i for i, v in things.items() for n in v["names"]})
    else:
        robot = RobotLink(a.robot, os.environ.get("GAZE_ROBOT_TOKEN", "")) if a.robot else MockRobot()
    S.update(table=table, nod=nod, voice_in=None if a.no_voice else Voice(quiet), mode="gaze", want_cards=a.cards, names=names, snack=actions.load_spot(SNACK_SPOT))
    why = set_cards(a.cards)
    if why:
        print("카드를 못 켜요:", why, flush=True)
        S["want_cards"] = False
        if set_cards(False):
            sys.exit("답할 방법이 없어요. " + why)
    confirm = S["confirm"]
    if a.robot and not a.no_nod:
        print("고개짓은 실제 얼굴로 확인하기 전이라 로봇 서버와 함께일 때는 받지 않아요", flush=True)
    S["voice"] = EdgeVoice() if a.voice == "edge" else None
    S["manager"] = a.manager
    S.update(table=table, seg=seg, robot=robot, engine=a.engine, calibrated=calibrated, setup_note=note, est=est, align=not a.no_align,
             calib=cb.Calib(gr.apart, say, use_calib),
             face=MouseGaze() if a.mouse else FaceLoop(est, 0.5), desk=DeskLoop(), mouse=a.mouse)
    S["tracker"] = Tracker()
    S["flow"] = fl.Flow(robot, look, confirm, say, hold=a.hold, seen=S["tracker"].seen,
                        align=table.angle(*table.points[4]) if table and not a.no_align else None)
    print(f"시선 엔진: {a.engine} · 보정 {'있음' if calibrated else '없음'} · {note}", flush=True)
    print(f"물건 찾기: {seg.title}", flush=True)
    print("확인 입력:", confirm.title, flush=True)
    print("로봇:", robot.url if a.robot or a.manager else "화면 안의 가짜 로봇 (모의, 장비 안 움직임)", flush=True)
    if a.expression:
        import expression
        S["expression"] = expression.Runner(a.expression)
    S["ear"] = None if a.no_voice else Ear(heard)
    S["face"].start()
    S["desk"].start()
    S["tracker"].start()
    FlowLoop(daemon=True).start()
    url = f"http://127.0.0.1:{a.port}"
    print("열기:", url, flush=True)
    if not a.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    try:
        app.run(host="127.0.0.1", port=a.port, threaded=True)
    finally:
        try:
            S["flow"].stop("종료")                          # 실행 중에 끄면 로봇에 멈춤을 보낸다
        finally:
            STOP.set()
            print("종료", flush=True)
            os._exit(0)


if __name__ == "__main__":
    main()
