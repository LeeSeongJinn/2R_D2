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
from pathlib import Path

import yaml
from fastapi import Request     # 경로 함수의 형 이름을 FastAPI가 풀 수 있게 모듈에 둔다

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_core"))

from backend.app.input import allowed, deliver, pin_mock_env, same_page  # noqa: E402
from backend.app.state import State  # noqa: E402

BODY_MAX = 200
NO_CACHE = {"Cache-Control": "no-cache"}


def make_app(state, cfg: dict, mock: bool, sender=None, tracker=None, level: str = "all"):
    """sender: 화면 입력을 보내는 것 (ros_send.Sender). 없으면 보기만 한다.
    level: 누를 수 있는 범위 safe | all (input.py).
    tracker: 시선 자식 (gaze_proc.GazeProcess). 없으면 눌러서만 고른다."""
    from fastapi import FastAPI
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    web = ROOT / "frontend" / "patient"
    origin = f"http://{cfg['host']}:{cfg['port']}"
    gaze_on, switching = True, asyncio.Lock()     # 화면의 시선 켬/끔. 저장하지 않는다

    @app.get("/api/state")
    def get_state():
        return {**state.view(), "mock": mock, "input": sender is not None, "picks": allowed(level if sender else "", state.items), "release": sender is not None, "gaze_url": "/events/gaze" if tracker else "",
                "gaze_on": gaze_on, "gaze_toggle": sender is not None,
                "relock_s": (cfg.get("gaze") or {}).get("relock_s", 20)}

    async def read_json(request: Request):
        """같은 화면의 작은 JSON만 받는다. (본문, None) 또는 (None, 거절 응답)."""
        if not same_page(request.headers.get("origin"), request.headers.get("content-type"), origin):
            return None, Response(status_code=403)
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > BODY_MAX:
                return None, Response(status_code=400)
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        return (data, None) if isinstance(data, dict) else (None, Response(status_code=400))

    @app.get("/events/gaze")
    async def gaze_events(request: Request):
        if tracker is None:
            return Response(status_code=404)

        async def lines():
            last = None
            while not await request.is_disconnected():
                g = tracker.latest()
                if g and g["t"] != last:
                    last = g["t"]
                    yield f"data: {json.dumps(g)}\n\n"
                await asyncio.sleep(0.02)
        return StreamingResponse(lines(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/face")
    async def face():
        """맞추기 화면의 웹캠 미리보기 한 장. 저장하지 않는다."""
        got = await run_in_threadpool(tracker.request, "frame", 1.0) if tracker else {}
        if not got.get("jpeg"):
            return Response(status_code=404)
        return Response(base64.b64decode(got["jpeg"]), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"})

    @app.get("/api/calib")
    async def calib_status():
        if tracker is None:
            return Response(status_code=404)
        return JSONResponse(await run_in_threadpool(tracker.request, "status"))

    @app.post("/api/calib/{cmd}")
    async def calib(cmd: str, request: Request):
        if tracker is None or cmd not in ("start", "collect", "finish", "reset"):
            return Response(status_code=404)
        data, refused = await read_json(request)
        if refused:
            return refused
        kw, timeout = {}, 10.0
        if cmd == "collect":
            try:
                kw = {"x": float(data["x"]), "y": float(data["y"]), "ms": min(3000, int(data["ms"]))}
            except (KeyError, TypeError, ValueError):
                return Response(status_code=400)
            timeout = kw["ms"] / 1000 + 3
        return JSONResponse(await run_in_threadpool(tracker.request, cmd, timeout, **kw))

    @app.post("/pick")
    async def pick(request: Request):
        if sender is None:
            return Response(status_code=404)
        data, refused = await read_json(request)
        if refused:
            return refused
        now = state.view()
        return Response(status_code=deliver(data.get("pick"), state.items, sender.send, sender.stop,
                                            screen=now["screen"], level=level, item=now["item"], on=data.get("item")))

    @app.post("/gaze-mode")
    async def gaze_mode(request: Request):
        """음성+시선 ↔ 음성만. 팔을 움직이지 않으므로 safe에서도 된다."""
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
            if tracker:
                await run_in_threadpool(tracker.set_enabled, on)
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
    from bedside_core.store import make_store
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="file")
    ap.add_argument("--patient", default="")
    ap.add_argument("--input", action="store_true", help="화면에서 누른 것을 보낸다 (모의 전용, 도메인 77 고정)")
    ap.add_argument("--host", default="", help="여는 주소. 비우면 backend.yaml의 host (이 PC 안에서만)")
    ap.add_argument("--touch", choices=["safe", "all"], default="", help="실제 로봇에서 누르기. safe: 취소·아니오·멈춤·간호사, all: 물건과 예까지 (input.py)")
    a, _ = ap.parse_known_args()
    if a.input and a.touch:
        ap.error("--input(모의)과 --touch(실제)는 같이 못 쓴다")
    if a.input:
        pin_mock_env(os.environ)          # rclpy.init 전에 해야 한다
    cfg = yaml.safe_load((ROOT / "backend/config/backend.yaml").read_text(encoding="utf-8"))
    cfg["host"] = a.host or cfg["host"]
    core = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))
    store = make_store(core, ROOT, a.store, a.patient)          # 물건 목록만 읽는다
    state = State(cfg, {k: v.names for k, v in store.items().items()})
    rclpy.init()
    node = Bridge(state, cfg.get("camera_topic", ""))
    sender = None
    if a.input or a.touch:
        from backend.app.ros_send import Sender
        sender = Sender(node)
    # 시선은 입력을 켤 때만 (보기 전용 backend가 gaze_ui가 쓸 웹캠을 잡지 않게)
    tracker, gaze = None, cfg.get("gaze") or {}
    if (a.input or a.touch == "all") and gaze.get("enabled"):      # 눈으로는 물건을 고르므로 all일 때만
        from backend.app.gaze_proc import GazeProcess
        env = {"GAZE_FACE_CAM": str(gaze["camera"])} if str(gaze.get("camera", "")) else {}
        tracker = GazeProcess([str(ROOT / gaze["python"]), str(ROOT / "backend/app/gaze_child.py")], env, gaze["restart_s"])
        tracker.start()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    mock = os.environ.get("ROS_DOMAIN_ID") == "77"
    print(f"환자 화면: http://{cfg['host']}:{cfg['port']}  (ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')})", flush=True)
    try:
        uvicorn.run(make_app(state, cfg, mock, sender, tracker, a.touch or "all"), host=cfg["host"], port=cfg["port"], log_level="warning",
                    timeout_graceful_shutdown=1)     # 열려 있는 시선 연결 때문에 안 꺼지지 않게
    finally:
        if tracker:
            tracker.close()


if __name__ == "__main__":
    main()
