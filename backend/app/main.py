"""환자 화면 backend. 저장소 최상위에서 ROS를 source하고 실행한다.
보기만 한다. `--input`(모의 전용)일 때만 화면에서 누른 것을 말과 정지로 보낸다.

  venvs/bedside/bin/python backend/app/main.py [--input] [--store neo4j] [--patient demo-02]
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

import yaml
from fastapi import Request     # 경로 함수의 형 이름을 FastAPI가 풀 수 있게 모듈에 둔다

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_core"))

from backend.app.input import SAFE, allowed, answer_text, deliver, eyes_level, eyes_pick, named, own_origins, pin_mock_env, same_page  # noqa: E402
from backend.app.state import NAMES, State  # noqa: E402
from bedside_core.memory.tables import Tables, say_time  # noqa: E402

BODY_MAX, CALIB_MAX = 200, 600
NO_CACHE = {"Cache-Control": "no-cache"}
VOLUMES, SAVED_MOST = (0, 40, 100), 12          # 로봇 말소리: 끔, 작게, 크게. 목록에 보일 저장의 수


def saved_list(entries: list) -> list:
    """저장한 책상들 (bedside_core/memory/tables.py, 오래된 것부터) → 화면의 목록, 최근 것부터. 되돌릴 수 있는 컵과 병이 있는 것만."""
    out = []
    for e in reversed(entries):
        things = [{"id": o["label"], "name": o["name"], "x": round(o["spot"]["x"], 3), "y": round(o["spot"]["y"], 3)}
                  for o in e["objects"] if o.get("label") in ("cup", "bottle") and isinstance(o.get("spot"), dict)]
        if things:
            out.append({"id": e["id"], "when": say_time(e, datetime.now()), "name": e["name"], "things": things})
    return out[:SAVED_MOST]


def make_app(state, cfg: dict, mock: bool, sender=None, tracker=None, level: str = "all", eye_pick: bool = False, patients=None, saved=None):
    """sender: 화면 입력을 보내는 것 (ros_send.Sender). 없으면 보기만 한다.
    level: 누를 수 있는 범위 safe | all (input.py).
    tracker: 시선 자식 (gaze_proc.GazeProcess). 없으면 눌러서만 고른다. 눈으로 고르기 모드인 화면이 있는 동안만 켠다 (웹캠도 그때만).
    eye_pick: 눈으로 고른 물건과 "예"를 받는다. False면 연습.
    patients: 환자 고르기 (patients.Patients). 없으면 화면에 없다.
    saved: 저장한 책상들 (bedside_core.memory.tables.Tables). 통합 프로그램의 화면만."""
    from fastapi import FastAPI
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    web = ROOT / "frontend" / "patient"
    origins = own_origins(cfg["host"], cfg["port"])
    labels = (cfg.get("gaze") or {}).get("labels") or {}
    voice = {"listen": True, "volume": 100}       # 화면의 [음성], [소리]. 저장하지 않는다 (ros_send.py가 켤 때 같은 값을 보낸다)
    gaze_on, switching = True, asyncio.Lock()     # 화면의 시선 켬/끔. 저장하지 않는다

    @app.get("/api/state")
    def get_state():
        now = state.view()
        return {**now, "mock": mock, "input": sender is not None, "picks": allowed("" if not sender else "safe" if now["held"] else level, state.picks), "release": sender is not None, "gaze_url": "/events/gaze" if tracker else "", "eye_pick": eye_pick and sender is not None,
                "listen": voice["listen"], "volume": voice["volume"], "gaze_on": gaze_on, "gaze_toggle": sender is not None,
                "patient": patients.view() if patients else None, "patient_free": sender is not None and state.resting()}

    async def read_json(request: Request, most: int = BODY_MAX):
        """같은 화면의 작은 JSON만 받는다. (본문, None) 또는 (None, 거절 응답)."""
        if not same_page(request.headers.get("origin"), request.headers.get("content-type"), origins):
            return None, Response(status_code=403)
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > most:
                return None, Response(status_code=400)
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        return (data, None) if isinstance(data, dict) else (None, Response(status_code=400))

    watching, switch = set(), threading.Lock()

    def turn_off() -> None:
        with switch:
            if not watching:
                tracker.close()

    @app.get("/events/gaze")
    async def gaze_events(request: Request):
        if tracker is None:
            return Response(status_code=404)
        if request.headers.get("origin") not in (None, *origins):      # 다른 웹 페이지가 웹캠을 켜지 못하게
            return Response(status_code=403)

        async def lines():
            last, me = None, object()
            watching.add(me)
            try:
                while not await request.is_disconnected():
                    if not gaze_on:                        # 시선 끔: 자식을 다시 켜지 않는다
                        break
                    tracker.start()                        # 이미 켜져 있으면 그대로. 막 꺼지던 참이면 다시 켠다
                    g = tracker.latest()
                    if g and g["t"] != last:
                        last = g["t"]
                        yield f"data: {json.dumps(named(g, labels, state.picks, NAMES))}\n\n"
                    await asyncio.sleep(0.02)
            finally:
                watching.discard(me)                       # 마지막 화면이 모드를 껐거나 닫혔으면 끈다
                threading.Thread(target=turn_off, daemon=True).start()
        return StreamingResponse(lines(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    async def picture(cmd: str):
        got = await run_in_threadpool(tracker.request, cmd, 1.0) if tracker else {}
        if not got.get("jpeg"):
            return Response(status_code=404)
        return Response(base64.b64decode(got["jpeg"]), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"})

    @app.get("/api/face")
    async def face():
        """맞추기 화면의 웹캠 미리보기 한 장. 저장하지 않는다."""
        return await picture("frame")

    @app.get("/api/desk")
    async def desk():
        """책상 카메라 최신 한 장. 눈으로 고르기 모드인 동안만 있다. 저장하지 않는다."""
        return await picture("desk")

    @app.get("/api/calib")
    async def calib_status():
        if tracker is None:
            return Response(status_code=404)
        return JSONResponse(await run_in_threadpool(tracker.request, "status"))

    @app.post("/api/calib/{cmd}")
    async def calib(cmd: str, request: Request):
        """시선 맞추기 (desk_child.py). 값이 맞는지는 자식이 본다."""
        if tracker is None or cmd not in ("check", "points", "start", "keep", "cancel"):
            return Response(status_code=404)
        data, refused = await read_json(request, CALIB_MAX)
        if refused:
            return refused
        return JSONResponse(await run_in_threadpool(tracker.request, cmd, 10.0, **{k: data[k] for k in ("corners", "grid", "eye") if k in data}))

    @app.post("/pick")
    async def pick(request: Request):
        if sender is None:
            return Response(status_code=404)
        data, refused = await read_json(request)
        if refused:
            return refused
        if data.get("by") == "eyes" and not eye_pick and data.get("pick") not in SAFE:
            return Response(status_code=403)
        now = state.view()
        reach = eyes_level(level, data.get("pick"), state.picks, data.get("by") == "eyes", eye_pick)
        if now["held"]:                            # 쥔 것을 놓기 전에는 아무것도 시킬 수 없다 (눈으로도)
            reach = "safe"
        return Response(status_code=deliver(data.get("pick"), state.picks, sender.send, sender.stop,
                                            screen=now["screen"], level=reach, item=now["item"], on=data.get("item")))

    @app.post("/let-go")
    async def let_go(request: Request):
        """[멈춤] 뒤 쥐고 있는 것을 놓는다 (통합 프로그램만). 누르기만 된다: 눈으로 고르는 /pick에는 없다."""
        if sender is None or level != "all":
            return Response(status_code=404)
        _, refused = await read_json(request)
        if refused:
            return refused
        if not state.view()["held"]:
            return Response(status_code=409)
        sender.send("놓기")
        return Response(status_code=200)

    def table_text(text: str) -> int:
        """저장과 되돌리기 (통합 프로그램만). 첫 화면에서, 쥔 것이 없을 때만 보낸다."""
        now = state.view()
        if not now["restore"] or now["held"] or now["screen"] not in ("idle", "done"):
            return 409
        sender.send(text)
        return 200

    @app.get("/api/saved")
    def saved_tables():
        """저장한 책상들, 최근 것부터. 이 PC의 data/tables를 읽기만 한다."""
        return JSONResponse(saved_list(saved.all() if saved else []))

    @app.post("/save")
    async def save(request: Request):
        """지금 컵과 병의 자리를 저장한다. 누르기만 된다 (눈으로는 고를 수 없다)."""
        if sender is None or level != "all":
            return Response(status_code=404)
        _, refused = await read_json(request)
        return refused or Response(status_code=table_text("저장"))

    @app.post("/restore")
    async def restore(request: Request):
        """목록에서 고른 저장으로 되돌린다. 팔이 움직인다. 누르기만 된다."""
        if sender is None or level != "all":
            return Response(status_code=404)
        data, refused = await read_json(request)
        if refused:
            return refused
        if data.get("id") not in [e["id"] for e in saved_list(saved.all() if saved else [])]:
            return Response(status_code=400)
        return Response(status_code=table_text(f"되돌리기 {data['id']}"))

    @app.post("/voice-setting")
    async def voice_setting(request: Request):
        """음성 명령 켬/끔과 로봇 말소리 크기. 팔을 움직이지 않는다. 꺼도 "멈춰"와 "아파"는 듣는다."""
        if sender is None:
            return Response(status_code=404)
        data, refused = await read_json(request)
        if refused:
            return refused
        listen, volume = data.get("listen"), data.get("volume")
        if not isinstance(listen, bool) or type(volume) is not int or volume not in VOLUMES:
            return Response(status_code=400)
        voice.update(listen=listen, volume=volume)
        sender.voice(listen, volume)
        return Response(status_code=200)

    @app.post("/gaze-say")
    async def gaze_say(request: Request):
        """시선 안내 한 줄을 로봇 목소리로 읽는다. 팔을 움직이지 않는다. 로봇이 일하거나 묻는 중이면 읽지 않는다 (물은 말의 대답을 놓치지 않게)."""
        if sender is None or tracker is None:
            return Response(status_code=404)
        data, refused = await read_json(request, CALIB_MAX)
        if refused:
            return refused
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            return Response(status_code=400)
        if not state.resting():
            return Response(status_code=409)
        sender.say(text[:120])
        return Response(status_code=200)

    @app.post("/answer")
    async def answer(request: Request):
        """로봇 옆 사람의 확인 (통합 프로그램만). 팔이 움직인다. 누르기만 된다: 눈으로 고르는 /pick에는 없다. 지금 묻는 질문의 번호가 아니면 409."""
        if sender is None or level != "all":
            return Response(status_code=404)
        data, refused = await read_json(request)
        if refused:
            return refused
        text = answer_text(data, state.view()["ask"])
        if not text:
            return Response(status_code=409)
        sender.send(text)
        return Response(status_code=200)

    @app.post("/patient")
    async def choose_patient(request: Request):
        """환자 고르기. 팔을 움직이지 않으므로 safe에서도 된다. 로봇이 쉴 때만."""
        if sender is None or patients is None:
            return Response(status_code=404)
        data, refused = await read_json(request)
        if refused:
            return refused
        return Response(status_code=patients.choose(data.get("id"), state.resting()))

    @app.post("/gaze-mode")
    async def gaze_mode(request: Request):
        """음성+시선 ↔ 음성만. 팔을 움직이지 않으므로 safe에서도 된다. 끄면 눈으로 고르기도 끝나고 웹캠을 놓는다."""
        nonlocal gaze_on
        if sender is None:
            return Response(status_code=404)
        data, refused = await read_json(request)
        if refused:
            return refused
        on = data.get("on")
        if not isinstance(on, bool):
            return Response(status_code=400)
        async with switching:                       # 빨리 두 번 눌러도 차례로
            gaze_on = on
            sender.gaze(on)
            if tracker and not on:
                await run_in_threadpool(tracker.close)
        return Response(status_code=200)

    @app.post("/release")
    async def release(request: Request):
        """정지 해제. 번호를 받지 않는다 (2026-12-26 사용자 결정): 화면에 닿는 누구나 풀 수 있다. 팔은 움직이지 않고, 원인이 남아 있으면 robot이 거부한다."""
        if sender is None:
            return Response(status_code=404)
        _, refused = await read_json(request)
        if refused:
            return refused
        if state.view()["screen"] != "stopped":
            return Response(status_code=409)
        ok, why = await run_in_threadpool(sender.release)
        return JSONResponse({"ok": ok, "reason": why})

    @app.get("/api/camera")
    def get_camera():
        image = state.frame()
        if image is None:
            return Response(status_code=404)
        kind = "image/png" if image[:4] == b"\x89PNG" else "image/jpeg"
        return Response(image, media_type=kind, headers={"Cache-Control": "no-store"})

    # 간호사 알림. 보기만 하는 backend도 받는다. 로그인은 없다 (환자 화면과 같이 닿는 누구나)
    @app.get("/nurse")
    def nurse():
        return FileResponse(web / "nurse.html", headers=NO_CACHE)

    @app.get("/api/calls")
    def get_calls(sound: int = 0):
        return state.nurse_poll(sound == 1)

    @app.post("/calls/ack")
    async def ack_call(request: Request):
        data, refused = await read_json(request)
        if refused:
            return refused
        return Response(status_code=200 if state.ack(str(data.get("call_id"))) else 404)

    @app.get("/")
    def index():
        return FileResponse(web / "index.html", headers=NO_CACHE)

    class Screen(StaticFiles):
        # 예전 js가 새 화면과 섞이지 않게, 브라우저가 매번 바뀌었는지 물어보게 한다
        def file_response(self, *args, **kw):
            response = super().file_response(*args, **kw)
            response.headers.update(NO_CACHE)
            return response

    app.mount("/static", Screen(directory=web), name="static")
    return app


def main() -> None:
    import rclpy
    import uvicorn

    from backend.app.ros_bridge import Bridge
    from bedside_core.config import config_path, load_config
    from backend.app.patients import Patients
    from bedside_core.store import make_store
    from bedside_core.store.who import make_who
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="file")
    ap.add_argument("--patient", default="")
    ap.add_argument("--input", action="store_true", help="화면에서 누른 것을 보낸다 (모의 전용, 도메인 77 고정)")
    ap.add_argument("--host", default="", help="여는 주소. 비우면 backend.yaml의 host (이 PC 안에서만)")
    ap.add_argument("--touch", choices=["safe", "all"], default="", help="실제 로봇에서 누르기. safe: 취소·아니오·멈춤, all: 물건과 예까지 (input.py)")
    ap.add_argument("--eyes", action="store_true", help="--touch safe여도 눈으로 고른 물건은 받는다. 팔이 출발한다 (통합 프로그램의 화면에서만 쓴다)")
    ap.add_argument("--plug", action="store_true", help="[충전기 꽂기] 칸. 누르면 옆 사람 확인을 거쳐 팔이 움직인다 (통합 프로그램의 화면에서만 쓴다)")
    ap.add_argument("--feed", action="store_true", help="[과자] 먹여주기 칸 (--plug와 같다)")
    a, _ = ap.parse_known_args()
    if a.input and a.touch:
        ap.error("--input(모의)과 --touch(실제)는 같이 못 쓴다")
    if a.eyes and not a.touch:
        ap.error("--eyes는 --touch와 같이 쓴다")
    if a.input:
        pin_mock_env(os.environ)          # rclpy.init 전에 해야 한다
    cfg = yaml.safe_load((ROOT / "backend/config/backend.yaml").read_text(encoding="utf-8"))
    cfg["host"] = a.host or cfg["host"]
    mock = os.environ.get("ROS_DOMAIN_ID") == "77"
    core = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml" if mock else "real.yaml"))
    store = make_store(core, ROOT, a.store, a.patient, local=a.plug)          # 물건 목록과, 고른 환자에게 카드가 있는지만 읽는다. 통합 프로그램의 화면(--plug)은 통합 프로그램처럼 DB가 끊기면 저장한 것을 쓴다
    voice = yaml.safe_load((ROOT / "ros2_ws/src/bedside_voice/config/voice.yaml").read_text(encoding="utf-8"))["voice_id"]
    who = make_who(core, ROOT)
    patients = Patients(who, store, ROOT / voice["voiceprint"], core["card_max_age_h"]) if who else None
    state = State(cfg, {k: v.names for k, v in store.items().items()}, plug=a.plug, feed=a.feed)
    rclpy.init()
    node = Bridge(state, cfg.get("camera_topic", ""))
    sender = None
    if a.input or a.touch:
        from backend.app.ros_send import Sender
        sender = Sender(node)
    tracker, gaze = None, cfg.get("gaze") or {}
    python = ROOT / os.path.expanduser(gaze.get("python") or "none")
    if python.exists():
        from backend.app.gaze_proc import GazeProcess
        env = {k: str(gaze[v]) for k, v in (("GAZE_FACE_CAM", "camera"), ("GAZE_DESK_CAM", "desk_camera")) if str(gaze.get(v, ""))}
        if a.eyes:
            env["GAZE_CARDS"] = "0"          # 묻지 않으므로 예·아니오 점이 필요 없다. 켜 두면 그 옆의 컵과 병이 빠진다 (2026-12-29)
        if a.plug:
            env["GAZE_STRIP"] = "1"          # 멀티탭도 찾는다: 보면 충전기 꽂기
        tracker = GazeProcess([str(python), str(ROOT / "backend/app/desk_child.py"), gaze["engine"]], env, gaze["restart_s"])
        perception = yaml.safe_load((ROOT / "ros2_ws/src/bedside_perception/config/perception.yaml").read_text(encoding="utf-8"))
        gaze["labels"] = perception["node"]["labels"]
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print(f"환자 화면: http://{cfg['host']}:{cfg['port']}  (ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')})", flush=True)
    try:
        uvicorn.run(make_app(state, cfg, mock, sender, tracker, a.touch or "all", a.eyes or eyes_pick(a.input, a.touch, gaze), patients, Tables(ROOT / "data") if a.plug else None), host=cfg["host"], port=cfg["port"], log_level="warning",
                    timeout_graceful_shutdown=1)     # 열려 있는 시선 연결 때문에 안 꺼지지 않게
    finally:
        if tracker:
            tracker.close()


if __name__ == "__main__":
    main()
