"""대시보드 (Streamlit) — 읽기만 한다. 로봇을 움직이는 버튼은 두지 않는다.
  streamlit run dashboard/app.py -- --log-dir logs
왼쪽: 카메라 화면(logs/latest.jpg, 카메라 연결 후) 또는 위에서 본 지도(logs/topdown.png)
오른쪽: 명령, 판정, 게이트 3개 카드, 최근 사건 / 아래: 누적 수치, 최근 명령
"""
import argparse
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leash_arm.dash import build_view, count_all, load_dash_config, read_episodes, read_json  # noqa: E402


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=os.environ.get("LEASH_LOG_DIR", "logs"))
    a, _ = ap.parse_known_args()
    return a


A = args()
LOG = Path(A.log_dir)
D = load_dash_config()
st.set_page_config(page_title="거부할 줄 아는 로봇팔", layout="wide")


def card(title: str, decision, color: str, risk: float, reasons: list) -> None:
    bar = int(max(0.0, min(1.0, risk)) * 100)
    items = "".join(f"<li>{r}</li>" for r in reasons[:3])
    st.markdown(
        f"""<div style="border-left:6px solid {color};padding:8px 12px;margin-bottom:8px;background:rgba(0,0,0,0.03);border-radius:6px">
        <div style="display:flex;justify-content:space-between"><b>{title}</b><b style="color:{color}">{decision or "—"}</b></div>
        <div style="height:6px;background:#ddd;border-radius:3px;margin:6px 0"><div style="width:{bar}%;height:6px;background:{color};border-radius:3px"></div></div>
        <div style="font-size:12px;opacity:.7">위험도 {risk:.2f}</div><ul style="margin:4px 0 0 16px;font-size:13px">{items}</ul></div>""",
        unsafe_allow_html=True)


@st.fragment(run_every=D["refresh_s"])
def live() -> None:
    v = build_view(read_json(LOG / "state.json"), read_episodes(LOG / "episodes.jsonl"), D,
                   totals=count_all(LOG / "episodes.jsonl"))
    left, right = st.columns([3, 2])
    with left:
        cam, mp = LOG / "latest.jpg", LOG / "topdown.png"
        img = cam if cam.exists() else mp if mp.exists() else None
        if img is not None:
            st.image(str(img), caption="카메라" if img == cam else "위에서 본 지도", use_container_width=True)
        else:
            st.info("화면 없음 — 파이프라인이 아직 그림을 쓰지 않았어요")
    with right:
        st.caption(f"단계: {v['stage']}")
        st.markdown(f"### 🗣 {v['command']}")
        st.markdown(f"<h2 style='color:{v['decision_color']};margin:0'>{v['decision'] or '대기'}</h2>"
                    f"<p style='font-size:18px'>🔊 {v['message']}</p>", unsafe_allow_html=True)
        for g in v["gates"]:
            card(g["name"], g["decision"], g["color"], g["risk"], g["reasons"])
        if v["events"]:
            st.markdown("**최근 사건**")
            for e in reversed(v["events"]):
                st.markdown(f"- `{e['t']}s` **{e['kind']}** {e['msg']}")
    st.divider()
    m = v["metrics"]
    cols = st.columns(len(m))
    for c, (k, val) in zip(cols, m.items(), strict=True):
        c.metric(k, "—" if val is None else val)
    if v["history"]:
        st.markdown("**최근 명령**")
        for h in v["history"]:
            st.markdown(f"<span style='color:{h['color']}'>●</span> {h['command']} → **{h['decision']}** · {h['message']}",
                        unsafe_allow_html=True)
    if not v["ok"]:
        st.caption(f"{LOG / 'state.json'}을(를) 기다리는 중")


st.title("거부할 줄 아는 로봇팔")
live()
