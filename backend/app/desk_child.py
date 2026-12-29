"""책상 시선 자식 프로그램. backend가 시선 가상환경의 파이썬으로 띄운다 (gaze_proc.py). 로봇에 아무것도 보내지 않는다.

카메라, 물건 찾기, 시선, 보정은 gaze_ui/web/fetch_app.py의 것을 그대로 부른다 (화면 서버는 켜지 않는다).
  표준출력(한 줄에 JSON 하나): {"type":"gaze",...} (Worker.line) 또는 {"type":"reply","id",...}
  표준입력: {"id","cmd": "status"|"frame"|"desk"|"check"|"points"|"start"|"keep"|"cancel", "corners","grid","eye"}
좌표는 모두 책상 영상에 대한 비율(0~1). 표준입력이 닫히면 끝난다. 영상은 저장하지 않는다.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]

LIMIT = 8.0              # 시선이 대상에서 이 각도(도) 안이면 그것을 보는 것 (gaze_ui/web/flow.py LIMIT와 같음)
FACE_FRESH_S = 0.5       # 이보다 오래된 시선은 쓰지 않는다
DESK_FRESH_S = 1.0
ITEMS_FRESH_S = 3.0      # 이보다 오래전에 찾은 물건은 보이지도 고르지도 않는다 (임시값)
LOOK_S = 0.3             # 물건을 다시 찾는 간격
LINE_S = 0.05


def nearest(angle, things, apart, limit=LIMIT):
    """시선에서 limit도 안의 가장 가까운 것. things: [(이름, 각도)]. 없으면 None."""
    if angle is None or not things:
        return None
    off, name = min(((apart(angle, a), n) for n, a in things), key=lambda p: p[0])
    return name if off < limit else None


class Worker:
    """지금 상태에서 내보낼 줄을 만든다. 카메라와 fetch_app을 모른다."""

    def __init__(self, apart, card_apart):
        self.apart, self.card_apart = apart, card_apart

    def line(self, now, face_ok, gaze, desk_ok, size, ready, items, items_at, cards, spot, skipped=()) -> dict:
        """gaze: FaceLoop.gaze. items: [{"label","name","box","angle"}] (화소). cards: [(화소, 각도)] 예, 아니오. spot: 시선이 닿는 화소.
        skipped: 찾았지만 고를 수 없는 것 [{"label","why"}] (책상 점 밖, 예·아니오 점 옆)."""
        w, h = size
        fresh = face_ok and now - gaze["t"] < FACE_FRESH_S
        blink = fresh and gaze["state"] == "blink"
        angle = gaze.get("angle") if fresh and ready and not blink else None
        if not desk_ok or now - items_at > ITEMS_FRESH_S:
            items, skipped = [], []
        if len(cards) != 2 or self.apart(cards[0][1], cards[1][1]) <= self.card_apart:      # 너무 가까우면 예와 아니오를 헷갈린다
            cards = []
        boxes = [{"n": n, "label": i["label"], "name": i["name"], "x": i["box"][0] / w, "y": i["box"][1] / h,
                  "w": (i["box"][2] - i["box"][0]) / w, "h": (i["box"][3] - i["box"][1]) / h} for n, i in enumerate(items)]
        seen = angle if desk_ok else None
        return {"type": "gaze", "t": now, "cam": bool(face_ok), "face": bool(fresh and gaze["state"] != "noface"), "blink": bool(blink),
                "desk": bool(desk_ok), "aspect": round(w / h, 4), "ready": bool(ready), "boxes": boxes,
                "skipped": [{"label": i["label"], "why": i["why"]} for i in skipped],
                "spot": [spot[0] / w, spot[1] / h] if seen is not None and spot else None,
                "cards": [[p[0] / w, p[1] / h] for p, _ in cards],
                "target": nearest(seen, [(n, i["angle"]) for n, i in enumerate(items)], self.apart),
                "card": nearest(seen, list(zip(("yes", "no"), [a for _, a in cards])), self.apart)}


def latest_table(saved, made):
    """다시 맞출 때 쓸 점. 방금 맞췄지만 오차가 커서 저장하지 않은 것(calib.made)이 있으면 그 점이다.
    저장된 것을 쓰면 새로 찍은 점이 말없이 옛것으로 돌아간다 (2026-12-29)."""
    return made[0] if made else saved


def stricter(seg, min_conf):
    """물건 찾기에 이름별 최소 확신을 더한다. 검출기는 손목 카메라로만 배워 책상 카메라에서 다른 것을 휴지로 본다."""
    return lambda frame: [o for o in seg(frame) if o.conf >= min_conf.get(o.name, 0.0)]


def use_cards(env, apart: float, least: float) -> bool:
    """책상의 예·아니오 점을 쓸지. 묻지 않고 바로 가져오는 화면(main.py --eyes)은 GAZE_CARDS=0으로 끈다: 그 점 옆의 물건도 고를 수 있어야 한다.
    두 점이 너무 가까워도 쓰지 않는다."""
    return env.get("GAZE_CARDS") != "0" and apart > least


def to_pixels(corners, size):
    """화면이 보낸 비율 → 화소. 모양이 틀린 것은 그대로 넘겨 check_points가 거절하게 한다."""
    try:
        return [[float(x) * size[0], float(y) * size[1]] for x, y in corners]
    except (TypeError, ValueError):
        return None


class Desk:
    """fetch_app의 부품을 이어 붙인 것. main에서만 만든다 (카메라와 모델을 연다)."""

    def __init__(self, engine: str):
        sys.path.insert(0, str(ROOT / "gaze_ui" / "web"))
        import fetch_app as web
        self.web, self.gr, S = web, web.gr, web.S
        import yaml
        conf = yaml.safe_load((ROOT / "backend/config/backend.yaml").read_text(encoding="utf-8"))["gaze"].get("min_conf") or {}
        table = None
        try:
            with open(self.gr.SETUP) as f:
                table = web.make_table(**json.load(f))
        except (OSError, ValueError, TypeError) as e:
            print("책상 점이 없어요:", repr(e), flush=True)
        est = self.gr.EngineEstimator(engine)
        est.table = table
        calibrated = False
        try:
            est.load_model(self.gr.model_path(engine))
            calibrated = True
        except (OSError, ValueError, KeyError) as e:
            print("시선 보정이 없어요:", repr(e), flush=True)
        # 확인과 로봇은 manager가 하므로 fetch_app의 흐름(flow) 자리에는 물건 목록만 둔다
        flow = SimpleNamespace(items=[], skipped=[], lock=threading.RLock(), mode="gaze", align_at=None, state="idle")
        S.update(table=table, est=est, engine=engine, calibrated=calibrated, seg=stricter(web.desk_seg.make("", os.path.join(web.MODELS, "web_items.json"), None), conf),
                 mode="gaze", nod=False, voice_in=None, voice=None, want_cards=True, cards=None, other=True, snack=None, align=False,
                 flow=flow, setup_note="", face=web.FaceLoop(est, 0.5), desk=web.DeskLoop())
        S["calib"] = web.cb.Calib(self.gr.apart, web.say, self._use)
        self.S, self.items_at = S, 0.0
        self.worker = Worker(self.gr.apart, self.gr.APART)
        self._cards()
        for t in (S["face"], S["desk"], threading.Thread(target=self._look, daemon=True)):
            t.start()

    def _cards(self) -> None:
        """예·아니오 점을 쓰면 그 옆의 물건을 빼게 한다 (fetch_app._find)."""
        t = self.S["table"]
        self.S["cards"] = True if t and use_cards(os.environ, self.gr.apart(*(t.angle(*c, self.gr.CARD_HEIGHT) for c in t.cards)), self.gr.APART) else None

    def _use(self, table, est) -> None:
        self.S["cards"] = None                # use_table이 fetch_app의 확인 방법을 건드리지 않게
        self.web.use_calib(table, est)
        self._cards()

    def _look(self) -> None:
        while True:
            at, table = time.time(), self.S["table"]
            if table is not None and not self.S["calib"].active:
                try:
                    items, skipped, err = self.web._find()
                except Exception as e:                     # 한 장 실패로 멈추지 않는다
                    items, skipped, err = [], [], repr(e)
                if self.S["table"] is table:               # 찾는 사이에 점이 바뀌었으면 버린다
                    self.S["flow"].items = [] if err else items
                    self.S["flow"].skipped = [] if err else skipped
                    self.items_at = at
            time.sleep(LOOK_S)

    def size(self):
        f = self.S["desk"].frame
        return (640, 480) if f is None else (f.shape[1], f.shape[0])

    def line(self) -> dict:
        S, now = self.S, time.time()
        table, face, desk, busy = S["table"], S["face"], S["desk"], S["calib"].active
        g, items = face.gaze, list(S["flow"].items)
        ready = bool(table and S["calibrated"] and not busy)
        cards = [(table.px(*c), table.angle(*c, self.gr.CARD_HEIGHT)) for c in table.cards] if table and S["cards"] else []
        spot = self.web.seen_at(table, g["angle"], S["flow"]) if ready and g.get("angle") else None
        return self.worker.line(now, face.ok, g, desk.ok and now - desk.t < DESK_FRESH_S, self.size(), ready, items, self.items_at, cards, spot, list(S["flow"].skipped))

    def _clicked(self, c):
        """(Table, 오류, 주의). 점을 보내지 않았으면 저장된 점."""
        if c.get("corners") is None:
            table = latest_table(self.S["table"], self.S["calib"].made)
            return table, "" if table else "책상 점을 먼저 찍어 주세요", ""
        if not self.S["desk"].ok:
            return None, "책상 카메라 사진이 없어요", ""
        v, err, warn = self.web.cb.check_points(to_pixels(c["corners"], self.size()), c.get("grid"), c.get("eye"), self.size())
        return (None if err else self.web.make_table(**v)), err, warn

    def _ratios(self, points):
        w, h = self.size()
        return [[u / w, v / h] for u, v in points]

    def command(self, c: dict) -> dict:
        S, cmd = self.S, c.get("cmd")
        if cmd in ("frame", "desk"):
            src = S["face"] if cmd == "frame" else S["desk"]
            fresh = src.ok and (cmd == "frame" or time.time() - src.t < DESK_FRESH_S)
            return {"ok": True, "jpeg": base64.b64encode(src.jpg).decode()} if fresh and src.jpg else {"ok": False, "msg": "카메라 화면이 없어요"}
        if cmd == "status":
            t, k = latest_table(S["table"], S["calib"].made), S["calib"].snapshot()
            speech = self.web.SPEECH[-1] if self.web.SPEECH else None
            return {"ok": True, "calibrated": bool(S["table"] and S["calibrated"]), "grid": list(t.grid) if t else None, "eye": list(t.eye_arg) if t else None,
                    "points": self._ratios(t.px(*p) for p in t.points) if t else [], "speech": speech,
                    "calib": {**k, "dot": self._ratios([k["dot"]])[0] if k["dot"] else None}}
        if cmd == "cancel":
            S["calib"].cancel()
            return {"ok": True}
        if S["calib"].active:
            return {"ok": False, "msg": "이미 보정 중이에요"}
        if cmd == "keep":
            ok, why = S["calib"].keep()
            return {"ok": ok, "msg": why}
        if cmd not in ("check", "points", "start"):
            return {"ok": False, "msg": "모르는 명령"}
        table, err, warn = self._clicked(c)
        if err:
            return {"ok": False, "msg": err}
        if cmd == "check":
            return {"ok": True, "warn": warn, "points": self._ratios(table.px(*p) for p in table.points)}
        if cmd == "points":                   # 책상 카메라만 옮겼을 때: 점만 새로 저장
            old = S["table"]
            if old is None or not S["calibrated"]:
                return {"ok": False, "msg": "시선 맞추기까지 해 주세요"}
            if [*old.grid, *old.eye_arg] != [*table.grid, *table.eye_arg]:
                return {"ok": False, "msg": "거리가 바뀌면 시선도 다시 맞춰야 해요"}
            S["cards"] = None
            self.web.use_table(table)
            self._cards()
            return {"ok": True}
        if not S["face"].ok:
            return {"ok": False, "msg": "얼굴 카메라 영상이 없어요"}
        S["calib"].start(table, S["est"])
        return {"ok": True}


def main() -> None:
    out = os.fdopen(os.dup(1), "w", buffering=1)      # 규약용. 라이브러리와 fetch_app의 출력은 stderr로 보낸다
    os.dup2(2, 1)
    inbox: queue.Queue = queue.Queue()

    def read() -> None:                               # 모델을 읽는 동안 꺼도 바로 끝나게 먼저 켠다
        for line in sys.stdin:
            inbox.put(line)
        os._exit(0)

    threading.Thread(target=read, daemon=True).start()
    desk = Desk(sys.argv[1])

    def send(msg) -> None:
        out.write(json.dumps(msg, ensure_ascii=False) + "\n")

    sent = 0.0
    while True:
        try:
            c = json.loads(inbox.get(timeout=0.02))
            try:
                reply = desk.command(c)
            except Exception as e:
                print("명령 오류:", repr(e), flush=True)
                reply = {"ok": False, "msg": "처리하지 못했어요"}
            send({**reply, "type": "reply", "id": c.get("id")})
        except queue.Empty:
            pass
        try:
            desk.S["calib"].step()
        except Exception as e:
            print("보정 오류:", repr(e), flush=True)
            desk.S["calib"].cancel("보정 중 오류가 났어요. 전 보정은 그대로예요")
        if time.time() - sent >= LINE_S:
            sent = time.time()
            send(desk.line())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:          # 터미널 Ctrl+C는 자식에도 온다
        pass
