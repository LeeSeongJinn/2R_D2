"""간호사 화면 서버. 저장소 최상위에서 실행한다. 로봇 이동 명령은 보내지 않는다 (예외: 정지 해제 요청).

  python -m backend.app.nurse_main                 # 모의: 도메인 77, 카드는 logs/mock/
  python -m backend.app.nurse_main --mode real     # 도메인은 셸의 ROS_DOMAIN_ID(60), 카드는 data/patient/

.env의 NURSE_PASSWORD가 있어야 켜진다. 화면은 frontend/nurse.py.
이 서버가 꺼져도 로봇의 정지는 그대로 된다. 꺼진 동안의 호출은 manager가 켜져 있으면 다시 켤 때 받는다 (최근 10개).

HTTP (JSON). /alerts 말고는 모두 머리글 X-Nurse-Password가 맞아야 한다:
  GET  /state             → card, history, used_ml, calls, robot, links
  PUT  /card              {"form": {...}, "by": "이름", "seen": 읽었을 때의 updated_at} → 200 / 409 {"error"}
  POST /calls/{id}/ack    {"by"}
  POST /release           {"by"} → 정지 해제. 원인이 남아 있으면 로봇이 거부한다
  POST /alerts            {"kind", "reason"} 표정 프로그램과 로봇 서버가 보낸다. 이 PC에서만, 다른 PC면 X-Alert-Token (.env의 ALERT_TOKEN)
"""
from __future__ import annotations

import argparse
import hmac
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_core"))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.env import load_env  # noqa: E402
from bedside_core.store import make_store  # noqa: E402
from bedside_core.store.card_book import CardBook  # noqa: E402

from .calls import Calls  # noqa: E402

LOOPBACK = ("127.0.0.1", "::1")


class Save(BaseModel):
    form: dict
    by: str = Field(max_length=40)
    seen: str


class By(BaseModel):
    by: str = Field(min_length=1, max_length=40)


class Alert(BaseModel):
    kind: str = Field(min_length=1, max_length=20)
    reason: str = Field(min_length=1, max_length=200)


def same(header: str, secret: str) -> bool:
    return hmac.compare_digest(header.encode("latin-1", "replace"), secret.encode())          # 머리글은 latin-1로 풀려 온다 (한글 비밀번호)


def make_app(book: CardBook, store, calls: Calls, bridge, password: str, alert_token: str = "") -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def nurse(x_nurse_password: str = Header("")) -> None:
        if not password or not same(x_nurse_password, password):
            time.sleep(0.3)                              # 마구 넣어 보는 것을 늦춘다
            raise HTTPException(401, "비밀번호가 달라요")

    @app.get("/state", dependencies=[Depends(nurse)])
    def state() -> dict:
        return {"card": book.read(), "history": book.history(), "used_ml": store.used_ml(datetime.now()), "calls": calls.list(),
                "calls_error": calls.lost, **bridge.snapshot()}

    @app.put("/card", dependencies=[Depends(nurse)])
    def save(b: Save) -> dict:
        why = book.save(b.form, b.by, b.seen)
        if why:
            raise HTTPException(409, why)
        return {"ok": True, "card": book.read()}

    @app.post("/calls/{i}/ack", dependencies=[Depends(nurse)])
    def ack(i: str, b: By) -> dict:
        if not calls.ack(i, b.by):
            raise HTTPException(404, "없는 호출이에요")
        return {"ok": True}

    @app.post("/release", dependencies=[Depends(nurse)])
    def release(b: By) -> dict:
        ok, why = bridge.release(b.by)
        return {"ok": ok, "reason": why}

    @app.post("/alerts")
    def alert(b: Alert, request: Request, x_alert_token: str = Header("")) -> dict:
        if not (request.client and request.client.host in LOOPBACK) and not (alert_token and same(x_alert_token, alert_token)):
            raise HTTPException(401, "ALERT_TOKEN이 필요해요")
        return {"ok": True, "id": calls.add(f"{b.kind}: {b.reason}", False, merge=True)}
    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["mock", "real"], default="mock")
    ap.add_argument("--root", type=Path, default=ROOT, help="환자 카드와 기록을 둔 저장소 최상위")
    ap.add_argument("--host", default="")
    ap.add_argument("--port", type=int, default=0)
    a = ap.parse_args()
    load_env(a.root / ".env")
    password = os.environ.get("NURSE_PASSWORD", "")
    if not password:
        print(".env에 NURSE_PASSWORD를 적어 주세요 (간호사만 카드를 고칠 수 있게)")
        return 2
    cfg = load_config(config_path(a.root, "common.yaml"), config_path(a.root, f"{a.mode}.yaml"))
    if a.mode == "mock":                                 # mock launch와 같은 도메인
        os.environ["ROS_DOMAIN_ID"] = os.environ.get("BEDSIDE_MOCK_DOMAIN", "77")
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    import uvicorn

    from .nurse_bridge import Bridge
    f, b = cfg["files"], cfg["backend"]
    calls = Calls(a.root / f["calls"], b["calls_keep"])
    bridge = Bridge(calls, b["stale_s"])
    app = make_app(CardBook(a.root / f["card"], a.root / f["history"]), make_store(cfg, a.root), calls, bridge, password, os.environ.get("ALERT_TOKEN", ""))
    try:
        uvicorn.run(app, host=a.host or b["host"], port=a.port or b["port"], log_level="warning")
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
