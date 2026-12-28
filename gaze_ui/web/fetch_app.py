"""시선으로 고른 물건을 로봇(ACT)이 건네주는 웹 화면. 기본은 모의 (로봇 서버 없이 가짜 로봇).

  ./run_fetch.sh                                   # 모의: 화면 안의 가짜 로봇 (장비 안 움직임)
  ./run_fetch.sh --robot http://127.0.0.1:8765     # 로봇 서버(tools/act/fetch_server.py)에 잇는다. 그 서버도 기본은 모의, --real일 때만 팔이 움직인다
  ./run_fetch.sh --seg manual                      # 물건 찾기를 웹에서 손으로 등록한 상자로 (기본 rfdetr: 학습한 RF-DETR, GAZE_SEG_RUN=<폴더>)
  ./run_fetch.sh --mouse --seg manual              # 시연: 시선 엔진 없이 책상 화면 위 마우스가 시선 대신 (흐름·화면 보기용, GPU 필요 없음)

먼저 한 번 (책상 점·시선 보정은 실제 물건 모드와 같은 파일을 쓴다. 웹과 동시에 켜지 마세요):
  ./run_real.sh --engine gazetorch_vit --setup --calib --grid 45 45 --eye 55 60

시작하면 먼저 책상 가운데 점(5번)을 보게 해서 그 사람의 시선에 맞춘다 (--no-align이면 건너뜀). 가운데 점은 물건으로 가리지 않는다.
흐름은 flow.py, 확인 입력은 confirm.py, 물건 찾기는 desk_seg.py. 얼굴 영상은 메모리에서만 쓰고 저장하지 않는다.
화면의 [중지] 버튼(또는 Space)은 새 동작 명령을 멈추게 할 뿐, 비상정지 버튼을 대신하지 않는다.
"""
import argparse, json, os, sys, threading, time, webbrowser
from collections import deque

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

WEB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(WEB), "gaze"))
sys.path.insert(0, WEB)
from common import FACE, MODELS, capture, desk_cam, desk_flip, fix_desk, is_url, open_cam  # noqa: E402
import gaze_real as gr  # noqa: E402  (Table, EngineEstimator, 보정 파일, 물건 높이)
import desk_seg  # noqa: E402
import flow as fl  # noqa: E402
from confirm import Either, GazeCards, HeadNod  # noqa: E402
from mock_robot import MockRobot  # noqa: E402
from robot_link import RobotLink  # noqa: E402
from tts import EdgeVoice  # noqa: E402

STATIC = os.path.join(WEB, "static")
STOP = threading.Event()
SPEECH = deque(maxlen=20)                  # 브라우저가 읽어 줄 안내 [(번호, 글)]
app = Flask(__name__, static_folder=None)
S = {}                                     # 실행 중 쓰는 것들 (main에서 채움)


def say(text):
    print("[안내]", text, flush=True)
    SPEECH.append((SPEECH[-1][0] + 1 if SPEECH else 1, text))
    if S.get("voice"):
        S["voice"].prepare(text)                    # 화면이 받으러 오기 전에 미리 만든다 (한 문장 약 1초)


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
        ang = None
        for it in list(S["flow"].items):
            a, b, c, e = it["box"]
            if a <= u <= c and b <= v <= e:
                ang = list(it["angle"])
                break
        if ang is None:
            for c in table.cards:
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
    """책상을 찍어 세그멘테이션 → 물건마다 책상 위치(cm)와 시선 각도. (물건, 뺀 것, 오류 글). gaze_real.look과 같은 규칙."""
    desk, table, seg = S["desk"], S["table"], S["seg"]
    if not desk.ok or desk.frame is None or time.time() - desk.t > 1.0:
        return [], [], "책상 카메라 사진이 없어요"
    frame = desk.frame.copy()
    try:
        objs = seg(frame)
    except Exception as e:
        return [], [], f"물건 찾기 오류 ({e!r})"
    cards = [table.angle(*c, gr.CARD_HEIGHT) for c in table.cards]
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
        elif min(fl.apart(ang, k) for k in cards) <= gr.APART:
            skipped.append({**it, "why": "예/아니오 카드 옆"})
        else:
            items.append(it)
    return sorted(items, key=lambda i: i["xy"][0]), skipped, ""


class FlowLoop(threading.Thread):
    def run(self):
        last = 0.0
        while not STOP.is_set():
            face, desk = S["face"], S["desk"]
            if S["flow"].state != fl.RUN and time.time() - last > 1.0:     # 실행 중이 아닐 때도 로봇 상태를 보여 준다 (실행 중에는 flow가 묻는다)
                last, S["robot_info"] = time.time(), S["robot"].state()
            g = face.gaze
            fresh = time.time() - g["t"] < 0.5                 # 0.5초보다 오래된 시선은 쓰지 않는다 (카메라가 멈춘 것)
            try:
                S["flow"].tick(g, face.ok and fresh, desk.ok and time.time() - desk.t < 1.0)
            except Exception as e:                          # 흐름 오류는 멈춘 상태로 보여 준다
                print("흐름 오류:", repr(e), flush=True)
                S["flow"].stop("오류")
            time.sleep(0.03)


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


@app.get("/api/flow")
def flow_state():
    f, face, desk, table = S["flow"], S["face"], S["desk"], S["table"]
    snap = f.snapshot()
    g = face.gaze
    spot = g.get("spot")                           # 마우스 시연이면 마우스 자리 그대로
    if spot is None and g.get("angle") is not None:
        spot = table.px(*table.hit(f.fixed(g)["angle"]))
    h, w = desk.frame.shape[:2] if desk.frame is not None else (480, 640)
    robot = S["robot"]
    info = snap["robot"] if snap["state"] == fl.RUN and snap["robot"] else S.get("robot_info") or {}
    if snap["state"] == fl.RUN:
        info = {**info, "connected": True}
    return jsonify(flow=snap, gaze={"state": g["state"], "spot": spot}, speech=list(SPEECH)[-1] if SPEECH else None, voice=S["voice"].title if S.get("voice") else "browser",
                   cams={"face": face.ok, "desk": desk.ok, "fps": round(face.fps, 1)},
                   cards=[table.px(*c) for c in table.cards], center=table.px(*table.points[4]), desk_size=[w, h],
                   engine=S["engine"], calibrated=S["calibrated"], seg=S["seg"].title, mouse=S["mouse"],
                   robot_mode=("mock-inapp" if isinstance(robot, MockRobot) else info.get("mode") or "?"),
                   robot_info={k: info.get(k) for k in ("connected", "state", "message", "mode", "undo")},
                   robot_url=robot.url, setup=S["setup_note"], calib_cmd=S["calib_cmd"])


@app.post("/api/start")
def start():
    if not S["calibrated"]:
        return jsonify(ok=False, msg="시선 보정이 없어요: " + S["calib_cmd"]), 400
    ok, why = S["flow"].start()
    return jsonify(ok=ok, msg=why), (200 if ok else 409)


@app.post("/api/undo")
def undo():
    ok, why = S["flow"].undo(str((request.get_json(silent=True) or {}).get("id") or ""))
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
    p.add_argument("--hold", type=float, default=fl.HOLD, help="물건 응시 시간(초)")
    p.add_argument("--no-align", action="store_true", help="시작할 때 가운데 점(5번)을 보고 시선을 맞추는 단계를 건너뛴다")
    p.add_argument("--nod", action="store_true", help="예전 옵션. 이제 가짜 로봇이면 늘 켜진다 (실제 로봇·--mouse와 함께 쓰면 오류)")
    p.add_argument("--no-nod", action="store_true", help="고개짓을 받지 않고 예/아니오 카드만")
    p.add_argument("--port", type=int, default=int(os.environ.get("GAZE_PORT", 5001)))
    p.add_argument("--mouse", action="store_true", help="시연: 시선 엔진 없이 책상 화면 위 마우스로 고른다 (보정 필요 없음)")
    p.add_argument("--voice", choices=["edge", "browser"], default=os.environ.get("GAZE_VOICE", "edge"),
                   help="안내 음성: edge(기본, 자연스러운 신경망 음성, 인터넷 필요. 안 되면 브라우저 음성) / browser(브라우저 음성만)")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--expression", default="", metavar="URL", help="표정이 평소와 다르면 간호사 화면 서버에 알린다 (예: http://127.0.0.1:8775)")
    a = p.parse_args()
    if a.nod and a.robot:
        p.error("--nod는 아직 가짜 로봇에서만 써요 (--robot 또는 GAZE_ROBOT_URL을 빼세요)")
    if a.nod and a.mouse:
        p.error("--mouse에는 얼굴이 없어 --nod를 쓸 수 없어요")
    # 확인 질문에는 카드 응시와 고개짓을 함께 받는다. 따로 고르지 않고 먼저 들어온 답을 쓴다 (2026-12-28 사용자).
    # 고개짓 기준은 실제 얼굴로 확인하기 전이라, 실제 로봇 서버(--robot)와 --mouse(얼굴 없음)에서는 카드만 받는다
    nod = not (a.no_nod or a.robot or a.mouse)

    calib_cmd = f"./run_real.sh --engine {a.engine} --setup --calib --grid 45 45 --eye 55 60"
    if not os.path.exists(gr.SETUP):
        sys.exit(f"책상 점 설정이 없어요 ({gr.SETUP}). 먼저: {calib_cmd}")
    with open(gr.SETUP) as f:
        setup = json.load(f)
    table = gr.Table(**setup)
    note = f"점 {setup['grid'][0]:.0f}x{setup['grid'][1]:.0f}cm, 눈 {setup['eye'][0]:.0f}/{setup['eye'][1]:.0f}cm"
    if [round(v) for v in setup["grid"]] != [45, 45] or [round(v) for v in setup["eye"]] != [55, 60]:
        print(f"⚠ 책상 설정이 실측값(--grid 45 45 --eye 55 60)과 달라요: {note}. 다시: {calib_cmd}", flush=True)
        note += " (실측값과 다름)"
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
            print(f"시선 보정을 못 읽었어요 ({e}). 먼저: {calib_cmd}", flush=True)
    seg = desk_seg.make(a.seg, os.path.join(MODELS, "web_items.json"), a.seg_conf)
    robot = RobotLink(a.robot, os.environ.get("GAZE_ROBOT_TOKEN", "")) if a.robot else MockRobot()
    confirm = GazeCards(fl.Dwell, [table.angle(*c, gr.CARD_HEIGHT) for c in table.cards], fl.CONFIRM_HOLD, fl.LIMIT)
    if nod:
        confirm = Either(confirm, HeadNod(), ask="고개를 두 번 끄덕이거나 예 카드를 봐 주세요. 아니면 고개를 저어 주세요")
    elif a.robot and not a.no_nod:
        print("고개짓은 실제 얼굴로 확인하기 전이라 로봇 서버와 함께일 때는 카드만 받아요", flush=True)
    S["voice"] = EdgeVoice() if a.voice == "edge" else None
    S.update(table=table, seg=seg, robot=robot, engine=a.engine, calibrated=calibrated, setup_note=note, calib_cmd=calib_cmd,
             face=MouseGaze() if a.mouse else FaceLoop(est, 0.5), desk=DeskLoop(), mouse=a.mouse)
    S["tracker"] = Tracker()
    S["flow"] = fl.Flow(robot, look, confirm, say, hold=a.hold, seen=S["tracker"].seen,
                        align=None if a.no_align else table.angle(*table.points[4]))
    print(f"시선 엔진: {a.engine} · 보정 {'있음' if calibrated else '없음'} · {note}", flush=True)
    print(f"물건 찾기: {seg.title}", flush=True)
    print("확인 입력:", confirm.title, flush=True)
    print("로봇:", robot.url if a.robot else "화면 안의 가짜 로봇 (모의, 장비 안 움직임)", flush=True)
    if a.expression:
        import expression
        S["expression"] = expression.Runner(a.expression)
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
