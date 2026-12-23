"""실시간 지도 그림 — 파이프라인에 덧씌워(기존 파일 수정 없이) logs/topdown.png를 주기적으로 그린다.

- 인식 결과를 가로채 마지막 장면을 기억 (카메라를 한 번 더 찍지 않음)
- 게이트 2 결과를 가로채 원래 경로·고친 경로를 기억
- 로봇 감시 루프(spin_once)에서 refresh_s마다 그림 갱신, 명령이 끝나면 한 번 더
- 그림은 임시 파일에 쓴 뒤 이름을 바꿔(원자적) 대시보드가 반쯤 쓰인 그림을 읽지 않게 한다
그림 실패는 로봇 제어에 영향을 주지 않는다 (경고만).
"""
from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import cv2

from .topdown import MapView


def write_png_atomic(img, path) -> None:
    path = Path(path)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError("PNG 인코딩 실패")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".map", suffix=".png")
    with os.fdopen(fd, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp, path)


def install_live_view(pipeline, out_path, dcfg: dict) -> dict:
    view = MapView(pipeline.cfg, dcfg)
    st = {"scene": None, "before": None, "after": None, "decision": "", "renders": 0, "last_t": -1e9,
          "errors": 0, "command": "", "n": 0}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    def render():
        try:
            if st["scene"] is None:
                return
            held = pipeline.world.held.id if getattr(pipeline, "world", None) is not None and pipeline.world.held else None
            title = f"#{st['n']}  {st['decision']}"                 # 명령 문장은 한글이라 대시보드에서 보여 준다
            img = view.render(st["scene"], tcp=pipeline.robot.current_xyz(), before=st["before"], after=st["after"],
                              title=_ascii(title), held=held)
            write_png_atomic(img, out_path)
            st["renders"] += 1
        except Exception as e:                      # 그림이 실패해도 로봇 제어는 계속
            st["errors"] += 1
            if st["errors"] == 1:
                warnings.warn(f"지도 그림 실패: {e}", stacklevel=2)

    per = pipeline.per
    orig_sense = per.sense

    def sense():
        s = orig_sense()
        if s.ok:
            st["scene"] = s
        return s
    per.sense = sense

    ag = pipeline.ag
    orig_check = ag.check

    def check(plan, scene, start_xyz=None):
        g = orig_check(plan, scene, start_xyz=start_xyz)
        st["before"] = list(plan.keyposes)
        st["after"] = list(g.plan.keyposes) if g.plan is not None else None
        st["decision"] = {"실행": "EXECUTE", "바꿔 실행": "MODIFY", "거부": "REFUSE"}.get(g.decision.value, "")
        render()
        return g
    ag.check = check

    robot = pipeline.robot
    orig_spin = robot.spin_once

    def spin_once(dt=0.0):
        orig_spin(dt)
        now = robot.now()
        if now - st["last_t"] >= dcfg["refresh_s"]:
            st["last_t"] = now
            render()
    robot.spin_once = spin_once

    orig_handle = pipeline.handle

    def handle(text):
        st["command"], st["before"], st["after"], st["decision"] = text, None, None, ""
        st["n"] += 1
        ep = orig_handle(text)
        st["decision"] = {"실행": "DONE", "바꿔 실행": "DONE (modified)", "되묻기": "ASK", "거부": "REFUSE",
                          "정지": "HALT", "취소": "CANCEL"}.get(ep.decision.value, "")
        render()
        return ep
    pipeline.handle = handle
    return st


def _ascii(s: str) -> str:
    """그림 제목: cv2 글꼴이 한글을 못 그리므로 한글은 빼고 영어·숫자·기호만."""
    return "".join(ch if ord(ch) < 128 else "" for ch in s).strip() or "-"
