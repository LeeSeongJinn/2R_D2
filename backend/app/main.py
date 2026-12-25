"""환자 화면 backend. 저장소 최상위에서 ROS를 source하고 실행한다. 로봇에 아무것도 보내지 않는다.

  venvs/bedside/bin/python backend/app/main.py [--store neo4j] [--patient demo-02]
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_core"))

from backend.app.state import State  # noqa: E402


def make_app(state, cfg: dict, mock: bool):
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, Response
    from fastapi.staticfiles import StaticFiles
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    web = ROOT / "frontend" / "patient"

    @app.get("/api/state")
    def get_state():
        return {**state.view(), "mock": mock, "input_url": cfg["input_url"], "gaze_url": cfg["gaze_url"]}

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
    a, _ = ap.parse_known_args()
    cfg = yaml.safe_load((ROOT / "backend/config/backend.yaml").read_text(encoding="utf-8"))
    core = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))
    store = make_store(core, ROOT, a.store, a.patient)          # 물건 목록만 읽는다
    state = State(cfg, {k: v.names for k, v in store.items().items()})
    rclpy.init()
    node = Bridge(state, cfg.get("camera_topic", ""))
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    mock = os.environ.get("ROS_DOMAIN_ID") == "77"
    print(f"환자 화면: http://{cfg['host']}:{cfg['port']}  (ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')})", flush=True)
    uvicorn.run(make_app(state, cfg, mock), host=cfg["host"], port=cfg["port"], log_level="warning")


if __name__ == "__main__":
    main()
