"""시선 선택 웹 앱 서버.

카메라 두 대와 시선 추적은 이 서버가 맡고, 화면은 브라우저(http://127.0.0.1:5000)에서 봅니다.
    python web/app.py                       # 기본 엔진(eyetrax)
    python web/app.py --engine unigaze      # UniGaze (GPU 권장)
    python web/app.py --engine kkrausse     # kkrausse/gaze (GPU 권장)
    python web/app.py --no-browser
    python web/app.py --robot http://127.0.0.1:8765   # "예"를 고르면 로봇(tools/serve_robot.py)이 가져다줌
엔진마다 보정과 정확도 기록을 따로 저장해서 대시보드에서 비교할 수 있습니다.
"""
import argparse, json, os, pickle, sys, threading, time, webbrowser
from collections import deque
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "gaze"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FACE, MODELS, capture, desk_cam, desk_flip, fix_desk, is_url, open_cam  # noqa: E402
import device  # noqa: E402
import engines  # noqa: E402
from robot_link import RobotLink  # noqa: E402

ITEMS = os.path.join(MODELS, "web_items.json")       # 물건 위치(책상 영상 비율 0~1)
LOG = os.path.join(MODELS, "selections.jsonl")       # 선택 기록
EXTRA_MAX = 900          # 위치 맞추기·확정 선택으로 더한 데이터는 최근 것만 이만큼 유지
BLINK_HOLD = 0.25        # 깜빡임 뒤 시선 계산을 쉬는 시간(초)
# 자세 범위 검사 [좌우 돌림, 끄덕임, 위치x, 위치y, log거리]: 이만큼은 늘 허용
POSE_MIN_TOL = np.array([0.12, 0.12, 0.06, 0.06, 0.12])    # 라디안, 라디안, 영상비율, 영상비율, log
STOP = threading.Event()                             # Ctrl+C로 끌 때 카메라 작업을 멈추는 신호
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
robot = RobotLink()                                  # --robot 이 없으면 로봇 없이 선택만 기록
SCREEN_ORIGIN = os.environ.get("BEDSIDE_SCREEN_ORIGIN", "http://127.0.0.1:8000")


def read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def pose_message(h, lo, hi):
    """보정 때 자세 범위를 많이 벗어났으면 이유를 돌려준다. 괜찮으면 None."""
    tol = np.maximum((hi - lo) * 0.5, POSE_MIN_TOL)
    over = np.maximum(lo - h, h - hi) / tol
    i = int(np.argmax(over))
    if over[i] <= 1:
        return None
    big = h[i] > hi[i]
    return ["고개가 옆으로 많이 돌아갔어요",
            "고개를 많이 숙이거나 들었어요",
            "몸이 오른쪽으로 많이 갔어요" if big else "몸이 왼쪽으로 많이 갔어요",
            "몸이 아래로 많이 내려갔어요" if big else "몸이 위로 많이 올라갔어요",
            "화면에 너무 가까워요" if big else "화면에서 너무 멀어요"][i]


def drop_outliers(F, H, keep=0.8):
    """한 점을 보는 동안 모은 값 중 튀는 값(곁눈질, 반쯤 감은 눈)을 버리고 중앙값에 가까운 80%만 남긴다."""
    if len(F) < 10:
        return F, H
    dist = np.linalg.norm(F - np.median(F, axis=0), axis=1)
    idx = np.argsort(dist)[:int(len(F) * keep)]
    return F[idx], H[idx]


class Mapper:
    """특징 → 화면 좌표(0~1). 표준화 후 열마다 가중치를 곱하고 Ridge 회귀."""
    def __init__(self, w):
        self.w, self.scaler, self.ridge = w, StandardScaler(), Ridge(alpha=1.0)

    def fit(self, X, Y):
        self.ridge.fit(self.scaler.fit_transform(X) * self.w, Y)
        return self

    def predict(self, X):
        return self.ridge.predict(self.scaler.transform(X) * self.w)


class FaceWorker(threading.Thread):
    """얼굴 카메라를 계속 읽어 엔진으로 시선 좌표(화면 비율 0~1)와 자세 상태를 만든다."""

    def __init__(self, engine):
        super().__init__(daemon=True)
        self.engine = engine
        self.dir = os.path.join(MODELS, engine.key)
        self.model_file = os.path.join(self.dir, "mapper.pkl")
        self.data_file = os.path.join(self.dir, "calib_data.npz")
        self.status_file = os.path.join(self.dir, "status.json")
        self.lock = threading.Lock()
        self.gaze = {"face": False, "blink": False, "x": None, "y": None, "pose": None, "t": 0}
        self.jpg, self.ok, self.collect, self.fps = None, False, None, 0.0
        self.recent = deque(maxlen=200)      # 최근 약 6초의 (시각, 특징, 자세): 확정 선택 때 씀
        self.pending = None                  # 물건을 다 바라본 순간의 데이터, "예"면 학습에 더함
        self.blink_until = 0.0
        self.halt = threading.Event()        # 엔진을 바꿀 때 이 작업만 멈춤 (카메라를 놓음)
        self.mapper, self.range, self.data = None, None, None
        st = read_json(self.status_file, {})
        st["title"] = engine.title
        write_json(self.status_file, st)
        try:
            if engine.ready and os.path.exists(self.model_file) and os.path.exists(self.data_file):
                d = np.load(self.data_file)
                if int(d["ver"]) != engine.version:
                    raise ValueError("특징 구성이 바뀌었어요")
                with open(self.model_file, "rb") as f:
                    self.mapper = pickle.load(f)
                self.data = {k: d[k] for k in ("Xb", "Yb", "Hb", "Xe", "Ye", "He")}
                self._set_range()
        except Exception as e:
            self.mapper = None
            print("저장된 보정을 못 읽었어요. 다시 보정하세요:", e, flush=True)

    @property
    def trained(self):
        return self.mapper is not None

    def _set_range(self):
        H = np.vstack([self.data["Hb"], self.data["He"]])
        self.range = (H.min(axis=0), H.max(axis=0))

    def run(self):
        cap, n, t0, every = None, 0, time.time(), 0
        while not (STOP.is_set() or self.halt.is_set()):
            if cap is None or not cap.isOpened():
                cap = capture(FACE)                    # 번호면 이 PC 카메라, http 주소면 다른 PC가 보내는 영상
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.engine.cam_size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.engine.cam_size[1])
                if not cap.isOpened():
                    self.ok = False
                    cap.release()                      # 다른 PC 영상(NetCam)은 받는 스레드가 있어서 닫고 다시 연다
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
            self.ok = True
            try:
                o = self.engine.step(frame)
            except Exception as e:                       # 한 프레임 실패로 서버가 멈추지 않게
                print("시선 계산 오류:", repr(e), flush=True)
                o = engines.Obs()
            now = time.time()
            blink = o.blink
            # 눈을 막 뜬 직후 몇 프레임은 눈꺼풀이 덜 올라가 시선이 튄다. 잠깐 깜빡임으로 처리.
            if blink:
                self.blink_until = now + BLINK_HOLD
            elif now < self.blink_until:
                blink = True
            g = {"face": o.face, "blink": bool(blink), "x": None, "y": None, "pose": None, "t": now}
            if o.face and not blink:
                buf = self.collect
                if buf is not None and o.sample is not None and o.head is not None:
                    every += 1
                    if every % self.engine.sample_every == 0:
                        buf.append((o.sample, o.head))
                if o.feat is not None:
                    self.recent.append((now, o.feat, o.head))
                    with self.lock:
                        mapper, rng = self.mapper, self.range
                    if mapper is not None:
                        x, y = mapper.predict(np.asarray(o.feat)[None])[0]
                        g["x"], g["y"] = float(x), float(y)
                        if rng is not None and o.head is not None:
                            g["pose"] = pose_message(o.head, *rng)
            self.gaze = g
            self.jpg = cv2.imencode(".jpg", cv2.flip(frame, 1), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            n += 1
            if now - t0 >= 2:
                self.fps, n, t0 = n / (now - t0), 0, now
        if cap is not None:
            cap.release()

    def error(self, X, Y):
        """화면 비율 단위 평균 오차"""
        with self.lock:
            return float(np.mean(np.linalg.norm(self.mapper.predict(X) - Y, axis=1)))

    def fit(self, Xb, Yb, Hb, Xe, Ye, He):
        """기본 보정 + 추가 데이터로 학습하고 저장. 추가 데이터는 지금 자세를 반영하도록 2배로 셈."""
        X, Y = np.vstack([Xb, Xe, Xe]), np.vstack([Yb, Ye, Ye])
        m = Mapper(self.engine.weights(X.shape[1])).fit(X, Y)
        os.makedirs(self.dir, exist_ok=True)
        with self.lock:
            with open(self.model_file, "wb") as f:
                pickle.dump(m, f)
            np.savez(self.data_file, Xb=Xb, Yb=Yb, Hb=Hb, Xe=Xe, Ye=Ye, He=He, ver=self.engine.version)
            self.mapper = m
            self.data = dict(Xb=Xb, Yb=Yb, Hb=Hb, Xe=Xe, Ye=Ye, He=He)
            self._set_range()

    def add_extra(self, X, Y, H):
        d = self.data
        self.fit(d["Xb"], d["Yb"], d["Hb"], np.vstack([d["Xe"], X])[-EXTRA_MAX:],
                 np.vstack([d["Ye"], Y])[-EXTRA_MAX:], np.vstack([d["He"], H])[-EXTRA_MAX:])

    def reset(self):
        with self.lock:
            for f in (self.model_file, self.data_file):
                if os.path.exists(f):
                    os.remove(f)
            self.mapper, self.range, self.data, self.pending = None, None, None, None
        self.engine.reset()


class DeskWorker(threading.Thread):
    """책상 카메라의 최신 프레임을 들고 있는다."""

    def __init__(self):
        super().__init__(daemon=True)
        self.frame, self.jpg, self.ok = None, None, False

    def run(self):
        cap = None
        while not STOP.is_set():
            if cap is None:
                n = desk_cam()                         # 매번 다시 찾는다: 나중에 C270을 꽂아도 잡힌다
                if n is None:                          # 책상 카메라 없음 → 얼굴 카메라를 건드리지 않고 기다린다
                    self.ok = False
                    time.sleep(2)
                    continue
                flip = "" if is_url(n) else desk_flip()     # 다른 PC 영상은 보내는 쪽에서 이미 뒤집음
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
            self.ok, self.frame = True, frame
            self.jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        if cap is not None:
            cap.release()


face = None                                    # setup() 에서 엔진을 정한 뒤 만든다
desk = DeskWorker()
calib = {"groups": [], "view": (1920, 1080)}   # 보정 중 모은 점들
app = Flask(__name__, static_folder=None)


DEVICE = {"label": "?"}                        # 장치 검사 결과 (대시보드 표시용)


def make_engine(args):
    """--engine auto: 장치 검사 → GPU(CUDA)면 kkrausse, 아니면 eyetrax.
    kkrausse가 안 켜지거나 CPU로 돌게 되면 (한 장에 2초 넘게 걸림) eyetrax로 바꾼다."""
    info = device.check()
    print(device.report(info), flush=True)
    name = device.pick(info) if args.engine == "auto" else args.engine
    print(f"시선 엔진 준비 중: {name}", flush=True)
    try:
        eng = engines.ENGINES[name](args)
    except Exception as e:
        if args.engine != "auto" or name == "eyetrax":
            raise
        print(f"kkrausse를 못 켰어요 ({e!r}). eyetrax로 진행합니다", flush=True)
        name, eng = "eyetrax", engines.ENGINES["eyetrax"](args)
    if args.engine == "auto" and name == "kkrausse" and eng.xa.get_providers()[0] != "CUDAExecutionProvider":
        print("kkrausse가 GPU를 못 써서 eyetrax로 진행합니다 (CUDA 라이브러리를 확인하세요)", flush=True)
        eng = engines.ENGINES["eyetrax"](args)
    eng.reg_name = "eyetrax" if eng.key == "eyetrax" else name
    DEVICE.update(info, label=device.label(info, eng.key))
    return eng


ARGS = None                                     # 엔진을 다시 만들 때 쓰는 실행 옵션
SWITCH = {"busy": None, "error": None}          # 엔진 바꾸는 중이면 그 이름, 실패하면 이유


def setup(args):
    global face, ARGS
    ARGS = args
    face = FaceWorker(make_engine(args))
    print(f"시선 엔진: {face.engine.title} · {DEVICE['label']}", flush=True)
    return face


def switch_engine(name):
    """웹에서 고른 엔진으로 바꾼다. 새 엔진을 다 만든 뒤에 옛 엔진을 멈춰서, 실패하면 옛 엔진을 그대로 쓴다.
    보정은 엔진마다 따로 저장돼 있어서, 전에 보정한 엔진으로 돌아가면 그 보정을 그대로 쓴다."""
    global face
    try:
        print(f"시선 엔진 바꾸는 중: {name}", flush=True)
        eng = engines.ENGINES[name](ARGS)
        eng.reg_name = name
        new = FaceWorker(eng)
        old = face
        old.halt.set()
        old.join(3)                                       # 카메라를 놓을 때까지
        calib["groups"] = []
        face = new
        face.start()
        DEVICE["label"] = device.label(DEVICE, eng.key)
        print(f"시선 엔진: {eng.title} · {DEVICE['label']}", flush=True)
    except Exception as e:
        SWITCH["error"] = f"{engines.ENGINE_INFO[name]['title']}을(를) 못 켰어요: {e}"
        print(SWITCH["error"], flush=True)
    finally:
        SWITCH["busy"] = None


def status():
    return read_json(face.status_file, {})


def save_status(**kw):
    st = status()
    st.update(kw)
    write_json(face.status_file, st)


def jpeg(data, name):
    """카메라 사진 한 장. 브라우저가 계속 다시 받아 영상처럼 보여준다."""
    if data is None:
        return f"{name} 카메라 없음", 503
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:p>")
def static_file(p):
    return send_from_directory(STATIC, p)


@app.get("/api/face.jpg")
def face_snapshot():
    return jpeg(face.jpg, "얼굴")


@app.get("/api/desk.jpg")
def desk_snapshot():
    return jpeg(desk.jpg, "책상")


@app.get("/events/gaze")
def gaze_events():
    def gen():
        last = 0
        while True:
            g = face.gaze
            if g["t"] != last:
                last = g["t"]
                yield f"data: {json.dumps(g)}\n\n"
            time.sleep(0.01)
    # 환자 화면(backend, 8000)이 다른 포트에서 시선 좌표를 읽는다. 그 주소만 허용한다
    headers = {"Cache-Control": "no-cache", "Access-Control-Allow-Origin": SCREEN_ORIGIN}
    return Response(gen(), mimetype="text/event-stream", headers=headers)


@app.get("/api/state")
def state():
    h, w = desk.frame.shape[:2] if desk.frame is not None else (480, 640)
    st = status()
    return jsonify(face_ok=face.ok, desk_ok=desk.ok, calibrated=face.trained,
                   engine=face.engine.title, fps=round(face.fps, 1),
                   calibrated_at=st.get("calibrated_at"), calib_err=st.get("calib_err"),
                   adapted=st.get("adapted", 0), aligned_at=st.get("aligned_at"),
                   last_test=st.get("last_test"), last_bench=st.get("last_bench"),
                   items=read_json(ITEMS, []), desk_size=[w, h],
                   robot=robot.url or None, device=DEVICE["label"],
                   calib_turns=bool(getattr(face.engine, "calib_turns", False)))


@app.get("/api/compare")
def compare():
    """엔진별 보정 오차와 최근 정확도 (models/<엔진>/status.json)"""
    rows = []
    for d in sorted(os.listdir(MODELS)):
        st = read_json(os.path.join(MODELS, d, "status.json"), None)
        if st:
            rows.append({"key": d, "title": st.get("title", d), "current": face.engine.key == d,
                         "calib_err": st.get("calib_err"), "last_test": st.get("last_test"),
                         "last_bench": st.get("last_bench"), "bench_runs": st.get("bench_runs", 0),
                         "fps": st.get("fps")})
    return jsonify(rows)


@app.get("/api/engines")
def engine_list():
    """웹에서 고를 수 있는 엔진들: 쓸 수 있는지, 보정했는지, 지금 쓰는지."""
    cuda = bool(DEVICE.get("cuda"))
    rows = []
    for name, info in engines.ENGINE_INFO.items():
        ok, why = engines.engine_ok(name, cuda)
        dirs = [d for d in os.listdir(MODELS) if d == name or d.startswith(name + "_")] if os.path.isdir(MODELS) else []
        calibrated = any(os.path.exists(os.path.join(MODELS, d, "mapper.pkl")) for d in dirs)
        rows.append(dict(name=name, title=info["title"], gpu=info["gpu"], desc=info["desc"], lic=info["lic"], ok=ok, why=why,
                         calibrated=calibrated, current=getattr(face.engine, "reg_name", face.engine.key) == name))
    return jsonify(engines=rows, busy=SWITCH["busy"], error=SWITCH["error"], device=DEVICE.get("label"))


@app.post("/api/engine")
def engine_switch():
    name = (request.get_json(silent=True) or {}).get("name")
    if name not in engines.ENGINE_INFO:
        return jsonify(ok=False, msg="모르는 엔진이에요"), 400
    if SWITCH["busy"]:
        return jsonify(ok=False, msg=f"{SWITCH['busy']}(으)로 바꾸는 중이에요"), 409
    if getattr(face.engine, "reg_name", None) == name:
        return jsonify(ok=True, same=True)
    ok, why = engines.engine_ok(name, bool(DEVICE.get("cuda")))
    if not ok:
        return jsonify(ok=False, msg=why), 400
    SWITCH.update(busy=name, error=None)
    threading.Thread(target=switch_engine, args=(name,), daemon=True).start()   # 모델을 받는 데 오래 걸릴 수 있음
    return jsonify(ok=True)


@app.post("/api/items")
def save_items():
    items = [{"name": str(i["name"]).strip() or f"물건{n+1}",
              **{k: min(1.0, max(0.0, float(i[k]))) for k in ("x", "y", "w", "h")}}
             for n, i in enumerate(request.get_json())]
    write_json(ITEMS, items)
    return jsonify(ok=True, items=items)


@app.post("/api/calib/start")
def calib_start():
    d = request.get_json(silent=True) or {}
    calib["groups"] = []
    calib["view"] = (float(d.get("w", 1920)), float(d.get("h", 1080)))     # 화면 크기 (CSS px)
    return jsonify(ok=True)


@app.post("/api/calib/collect")
def calib_collect():
    """화면의 (x, y) 점을 보는 동안 ms 만큼 데이터를 모은다. round: 보정 단계(0 = 편한 자세)."""
    d = request.get_json()
    buf = []
    face.collect = buf
    time.sleep(min(3000, int(d.get("ms", 1000))) / 1000)
    face.collect = None
    calib["groups"].append({"xy": (float(d["x"]), float(d["y"])), "round": int(d.get("round", 0)),
                            "samples": [s for s, _ in buf], "heads": [h for _, h in buf]})
    return jsonify(ok=True, n=len(buf))


def calib_arrays(groups):
    """점마다 특징을 계산하고 튀는 값을 버려서 X(특징), Y(화면 좌표), H(자세)로 모은다."""
    X, Y, H = [], [], []
    for g in groups:
        if not g["samples"]:
            continue
        F = face.engine.features(g["samples"])
        F, Hh = drop_outliers(np.asarray(F, float), np.asarray(g["heads"], float))
        X.append(F)
        H.append(Hh)
        Y.append(np.tile(g["xy"], (len(F), 1)))
    if not X:
        return None, None, None
    return np.vstack(X), np.vstack(Y), np.vstack(H)


@app.post("/api/calib/reset")
def calib_reset():
    """보정 초기화: 이 엔진의 보정을 지우고 눈 깜빡임 기준도 새로 잡는다."""
    face.reset()
    st = status()
    for k in ("calibrated_at", "calib_err", "last_test", "last_bench", "adapted", "aligned_at"):   # bench.jsonl 기록은 남김
        st.pop(k, None)
    write_json(face.status_file, st)
    return jsonify(ok=True)


@app.post("/api/calib/finish")
def calib_finish():
    """kind=full: 전체 보정(여러 자세). kind=align: 위치 맞추기, 지금 자세 데이터를 더함."""
    kind = (request.get_json(silent=True) or {}).get("kind", "full")
    groups = [g for g in calib["groups"] if g["samples"]]
    if kind == "align":
        if not face.trained:
            return jsonify(ok=False, msg="먼저 시선 보정을 하세요")
        X, Y, H = calib_arrays(groups)
        if X is None or len(groups) < 3 or len(X) < 15:
            return jsonify(ok=False, msg="얼굴이 잘 안 잡혔어요. 밝은 곳에서 다시 해 주세요")
        before = face.error(X, Y)
        face.add_extra(X, Y, H)
        after = face.error(X, Y)
        save_status(aligned_at=time.strftime("%Y-%m-%d %H:%M"))
        return jsonify(ok=True, before=round(before * 100, 1), after=round(after * 100, 1))
    if len(groups) < 8:
        return jsonify(ok=False, msg=f"얼굴이 잘 안 잡혔어요 (점 {len(groups)}개). 밝은 곳에서 다시 해 주세요")
    try:
        # 보정 점을 직접 기억하는 엔진(kkrausse)은 첫 단계 점들로 기억을 먼저 만든다
        face.engine.fit_context([(g["xy"], g["samples"]) for g in groups if g["round"] == 0], calib["view"])
        X, Y, H = calib_arrays(groups)
    except Exception as e:
        return jsonify(ok=False, msg=f"보정 계산 실패: {e}")
    if X is None or len(X) < 60:
        return jsonify(ok=False, msg="얼굴이 잘 안 잡혔어요. 밝은 곳에서 다시 해 주세요")
    d = X.shape[1]
    face.fit(X, Y, H, np.empty((0, d)), np.empty((0, 2)), np.empty((0, H.shape[1])))
    err = face.error(X, Y)
    save_status(calibrated_at=time.strftime("%Y-%m-%d %H:%M"), calib_err=round(err * 100, 1),
                adapted=0, aligned_at=None, fps=round(face.fps, 1))
    calib["groups"] = []                                   # 큰 영상 데이터는 바로 비움
    return jsonify(ok=True, err_pct=round(err * 100, 1), points=len(groups))


@app.post("/api/adapt/mark")
def adapt_mark():
    """물건을 다 바라본 순간: 방금 sec초 동안의 데이터를 그 물건 위치와 묶어 둔다.
    뒤이어 "예"로 확정되면 학습에 더한다 (쓰면서 계속 보정)."""
    d = request.get_json()
    now, sec = time.time(), min(10.0, float(d.get("sec", 3)))
    rows = [(f, h) for t, f, h in list(face.recent) if now - sec + 0.4 <= t <= now and h is not None]
    face.pending = None
    if len(rows) >= 10:
        F, H = drop_outliers(np.array([f for f, _ in rows], float), np.array([h for _, h in rows], float))
        face.pending = (now, F, H, [float(d["x"]), float(d["y"])])
    return jsonify(ok=True, n=len(rows))


@app.post("/api/test")
def save_test():
    d = request.get_json()
    save_status(last_test={"hit": int(d["hit"]), "total": int(d["total"]), "cells": int(d.get("cells") or 4),
                           "sec": num(d.get("sec")), "at": time.strftime("%Y-%m-%d %H:%M")},
                fps=round(face.fps, 1))
    return jsonify(ok=True)


# 비교 테스트에서 받는 값 (숫자만. 시선 좌표 원본이나 영상은 받지 않는다)
BENCH_KEYS = ("err_pct", "err_px", "jit_pct", "jit_px", "grid_hit", "grid_n", "grid_lost",
              "blink_ms", "blink_jump_pct", "blink_ok", "blink_n", "blink_seen",
              "dwell_ok", "dwell_n", "dwell_s", "dwell_sec",
              "pose_err_pct", "pose_err_px", "pose_hit", "pose_n", "pose_lost", "smooth", "pad")


def num(v):
    """숫자면 그대로, 아니면 None (NaN·무한대도 None)"""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) == float("inf"):
        return None
    return v


@app.post("/api/bench")
def save_bench():
    """비교 테스트 결과. 엔진의 status.json에 마지막 값을, bench.jsonl에 모든 기록을 남긴다."""
    d = request.get_json(silent=True) or {}
    rec = {k: num(d.get(k)) for k in BENCH_KEYS}
    scr = d.get("screen")
    rec["screen"] = [num(v) for v in scr[:2]] if isinstance(scr, list) else None
    rec.update(at=time.strftime("%Y-%m-%d %H:%M"), engine=face.engine.key, fps=round(face.fps, 1),
               calibrated_at=status().get("calibrated_at"))
    os.makedirs(face.dir, exist_ok=True)
    with open(os.path.join(face.dir, "bench.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    save_status(last_bench=rec, bench_runs=status().get("bench_runs", 0) + 1, fps=rec["fps"])
    return jsonify(ok=True)


@app.post("/api/select")
def select():
    d = request.get_json()
    rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "name": str(d["name"]), "answer": str(d["answer"]),
           "engine": face.engine.key}
    out = None
    if rec["answer"] == "yes" and robot.enabled:     # 환자의 "예"만으로 출발 (로봇 쪽에서 안전 검사)
        out = robot.fetch(rec["name"])
        rec["robot"] = "accepted" if out["accepted"] else out.get("error", "?")
    with open(LOG, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(("선택:" if rec["answer"] == "yes" else "취소:"), rec["name"], ("→ 로봇 " + rec["robot"]) if out else "", flush=True)
    pending, face.pending = face.pending, None
    adapted = False
    if rec["answer"] == "yes" and pending and face.trained and time.time() - pending[0] < 30:
        _, F, H, xy = pending
        face.add_extra(F, np.tile(xy, (len(F), 1)), H)
        save_status(adapted=status().get("adapted", 0) + 1)
        adapted = True
    return jsonify(ok=True, adapted=adapted, robot=out)


@app.get("/api/robot/state")
def robot_state():
    if not robot.enabled:
        return jsonify(enabled=False, connected=False)
    return jsonify(enabled=True, **robot.state())


@app.get("/api/robot/camera.jpg")
def robot_camera():
    return jpeg(robot.camera(), "로봇")


@app.post("/api/robot/stop")
def robot_stop():
    out = robot.stop()                                   # 기록보다 멈춤이 먼저
    by = (request.get_json(silent=True) or {}).get("by")
    print(f"⛔ 환자 화면에서 멈춤 ({by if by in ('시선', '클릭', 'Space') else '모름'})", flush=True)
    return jsonify(out)


@app.get("/api/log")
def log():
    try:
        with open(LOG) as f:
            lines = f.readlines()[-30:]
    except OSError:
        lines = []
    return jsonify([json.loads(l) for l in reversed(lines) if l.strip()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="시선 선택 웹 앱")
    engines.add_args(p)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--port", type=int, default=int(os.environ.get("GAZE_PORT", 5000)))
    p.add_argument("--robot", default=os.environ.get("GAZE_ROBOT_URL", ""),
                   help="로봇 서버 주소 (예: http://127.0.0.1:8765). 토큰은 GAZE_ROBOT_TOKEN")
    args = p.parse_args()
    robot = RobotLink(args.robot, os.environ.get("GAZE_ROBOT_TOKEN", ""))
    print("로봇:", robot.url or "연결 안 함 (선택만 기록)", flush=True)
    setup(args)
    face.start()
    desk.start()
    url = f"http://127.0.0.1:{args.port}"
    print("열기:", url, flush=True)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    try:
        app.run(host="127.0.0.1", port=args.port, threaded=True)
    finally:                                         # 카메라를 놓고 조용히 종료
        STOP.set()
        face.join(2)
        desk.join(2)
        print("종료", flush=True)
        os._exit(0)
