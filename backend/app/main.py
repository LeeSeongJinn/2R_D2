"""환자 화면 backend. 저장소 최상위에서 ROS를 source하고 실행한다.
보기만 한다. `--input`(모의 전용)일 때만 화면에서 누른 것을 말과 정지로 보낸다.

  venvs/bedside/bin/python backend/app/main.py [--input] [--store neo4j] [--patient demo-02]
"""
from __future__ import annotations

import argparse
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

from backend.app.input import deliver, pin_mock_env, same_page  # noqa: E402
from backend.app.state import State  # noqa: E402

BODY_MAX = 200


def make_app(state, cfg: dict, mock: bool, sender=None):
    """sender: 화면 입력을 보내는 것 (ros_send.Sender). 없으면 보기만 한다."""
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, Response
    from fastapi.staticfiles import StaticFiles
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    web = ROOT / "frontend" / "patient"
    origin = f"http://{cfg['host']}:{cfg['port']}"

    @app.get("/api/state")
    def get_state():
        return {**state.view(), "mock": mock, "input": sender is not None, "gaze_url": cfg.get("gaze_url", "")}

    @app.post("/pick")
    async def pick(request: Request):
        if sender is None:
            return Response(status_code=404)
        if not same_page(request.headers.get("origin"), request.headers.get("content-type"), origin):
            return Response(status_code=403)
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > BODY_MAX:
                return Response(status_code=400)
        try:
            picked = json.loads(body).get("pick")
        except (ValueError, AttributeError):
            picked = None
        return Response(status_code=deliver(picked, state.items, sender.send, sender.stop))

    @app.get("/api/camera")
    def get_camera():
        image = state.frame()
        if image is None:
            return Response(status_code=404)
        kind = "image/png" if image[:4] == b"\x89PNG" else "image/jpeg"
        return Response(image, media_type=kind, headers={"Cache-Control": "no-store"})

    @app.get("/")
    def index():
        return FileResponse(web / "index.html")

    app.mount("/static", StaticFiles(directory=web), name="static")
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
    a, _ = ap.parse_known_args()
    if a.input:
        pin_mock_env(os.environ)          # rclpy.init 전에 해야 한다
    cfg = yaml.safe_load((ROOT / "backend/config/backend.yaml").read_text(encoding="utf-8"))
    core = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))
    store = make_store(core, ROOT, a.store, a.patient)          # 물건 목록만 읽는다
    state = State(cfg, {k: v.names for k, v in store.items().items()})
    rclpy.init()
    node = Bridge(state, cfg.get("camera_topic", ""))
    sender = None
    if a.input:
        from backend.app.ros_send import Sender
        sender = Sender(node)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    mock = os.environ.get("ROS_DOMAIN_ID") == "77"
    print(f"환자 화면: http://{cfg['host']}:{cfg['port']}  (ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')})", flush=True)
    uvicorn.run(make_app(state, cfg, mock, sender), host=cfg["host"], port=cfg["port"], log_level="warning")


if __name__ == "__main__":
    main()
