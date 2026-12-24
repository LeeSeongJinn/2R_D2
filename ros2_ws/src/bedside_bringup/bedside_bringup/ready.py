"""실제 로봇을 켜기 전에 무엇이 빠졌는지 본다. 이 스크립트는 로봇을 움직이지 않는다 (파일과 로봇 서버의 상태만 읽는다).

  python -m bedside_bringup.ready            저장소 최상위에서. 빠진 것이 있으면 끝날 때 1
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

from bedside_core.config import config_path, load_config
from bedside_core.env import load_env
from bedside_core.store import make_store

VALUES = {("workspace", "min"): "손끝이 다녀도 되는 가장 작은 [x, y, z]", ("workspace", "max"): "가장 큰 [x, y, z]",
          ("forbidden_boxes",): "환자 몸(침대), 줄, 기기의 상자. {name, min, max}의 목록",
          ("motion", "vel"): "손끝 속도 m/s. 사람과의 여유를 정한다. act.yaml speed.tip_max(0.2) 이상으로",
          ("safety", "head_radius"): "머리 크기의 절반 m. 제안 0.12", ("safety", "body_radius"): "몸통 두께의 절반 m. 제안 0.20"}


def server(url: str):
    """로봇 서버의 상태. 없으면 None."""
    req = urllib.request.Request(url + "/state", headers={"X-Robot-Token": os.environ.get("ROBOT_TOKEN", "")})
    try:
        with urllib.request.urlopen(req, timeout=1.0) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return None


def check(root: Path, ask=server) -> list:
    """[(되었는지, 무엇, 할 일)]. 되었는지가 None이면 없어도 켜지지만 알아야 하는 것."""
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, "real.yaml"))
    out = []
    for keys, what in VALUES.items():
        v = cfg
        for k in keys:
            v = v[k]
        out.append((v is not None, "common.yaml " + ".".join(keys), what))
    out.append(((root / cfg["human"]["file"]).is_file(), "고정 카메라 자리", "python tools/probe/fixed_camera.py --camera 번호 --lens"))
    out.append((True if (root / "logs/gaze/desk_to_robot.json").is_file() else None, "책상 자리 (\"저거\")", "python tools/probe/desk_to_robot.py"))
    card = make_store(cfg, root, "file").card()
    old = card is not None and (datetime.now() - card.updated_at).total_seconds() > cfg["card_max_age_h"] * 3600
    out.append((card is not None and not old, "환자 카드", "오래됐어요. 간호사 화면에서 다시 확인하고 [저장]" if old else "간호사 화면에서 적기"))
    out.append((bool(os.environ.get("NURSE_PASSWORD")), "NURSE_PASSWORD", ".env에 적기"))
    out.append((True if os.environ.get("ANTHROPIC_API_KEY") else None, "ANTHROPIC_API_KEY", "없으면 짧은 말만 알아듣는다"))
    for f in ("side.yaml", "top.yaml"):
        for label, t in load_config(config_path(root, f))["things"].items():
            out.append((True if t.get("approved") is True else None, f"{f} {label} 승인", "사람이 값을 보고 approved: true로. 전에는 실제 팔이 이 물건을 거부한다"))
    st = ask(cfg["fetch_link"]["url"])
    out.append((bool(st) and st.get("mode") == "real" and st.get("state") == "idle", "로봇 서버",
                "python tools/act/fetch_server.py --real" if not st else f"mode={st.get('mode')}, state={st.get('state')} (real, idle이어야 함)"))
    return out


def main() -> int:
    root = Path.cwd()
    load_env(root / ".env")
    rows = check(root)
    for ok, what, todo in rows:
        print(f"{'✅' if ok else '⚠ ' if ok is None else '❌'} {what}" + ("" if ok else f": {todo}"))
    bad = sum(ok is False for ok, _, _ in rows)
    print(f"\n{'빠진 것이 ' + str(bad) + '개 있습니다. 로봇은 전달을 거부합니다' if bad else '파일로 볼 수 있는 것은 모두 있습니다'}. "
          "비상정지 버튼, 티치펜던트 안전 설정, 툴 무게는 이 프로그램이 볼 수 없습니다 (docs/HW_SETUP.md 1장)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
