"""간호사 화면. 환자 상태 카드를 고치고 호출과 로봇 상태를 본다. 서버는 backend/app/nurse_main.py.

  ./frontend/run_nurse.sh                                            # http://localhost:8501
  NURSE_BACKEND=http://192.168.1.10:8775 ./frontend/run_nurse.sh     # 서버가 다른 PC일 때

비밀번호는 이 화면에서 한 번 넣고, 새로 고치면 다시 묻는다.
"""
import io
import json
import math
import os
import struct
import urllib.error
import urllib.request
import wave
import zlib

import streamlit as st

BACKEND = os.environ.get("NURSE_BACKEND", "http://127.0.0.1:8775").rstrip("/")
UNKNOWN = "모름"
YESNO = {UNKNOWN: None, "아니오": False, "예": True}
SWALLOW = {UNKNOWN: None, "정상": "normal", "삼키기 어려움": "impaired"}
FIELDS = {"patient": "환자", "npo": "금식", "swallow": "삼킴", "head_up": "상체 세움", "fluid_limit_ml": "수분 한도", "allergies": "알레르기"}


def call(method: str, path: str, body=None) -> tuple:
    """(됐는지, 답 또는 이유)."""
    req = urllib.request.Request(BACKEND + path, None if body is None else json.dumps(body).encode(), method=method,
                                 headers={"Content-Type": "application/json", "X-Nurse-Password": st.session_state.get("password", "").encode().decode("latin-1")})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return True, json.load(r)
    except urllib.error.HTTPError as e:
        try:
            return False, json.load(e)["detail"]
        except (ValueError, KeyError):
            return False, f"서버 오류 {e.code}"
    except OSError:
        return False, "간호사 화면 서버와 연결이 끊겼어요. 호출이 와도 여기에 뜨지 않습니다"


@st.cache_data
def beep(newest: str) -> bytes:
    """newest: 가장 새 호출의 id. 소리 파일이 달라야 새 호출이 왔을 때 브라우저가 다시 울린다 (끝에 붙는 조용한 부분의 길이만 다르다)."""
    rate, out = 16000, io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 880 * k / rate)) if k % rate < rate // 3 else 0) for k in range(2 * rate + zlib.crc32(newest.encode()) % 997)))
    return out.getvalue()


def show(v) -> str:
    if isinstance(v, bool):
        return "예" if v else "아니오"
    if isinstance(v, list):
        return ", ".join(v) or "없음"
    return "모름" if v is None else {"normal": "정상", "impaired": "삼키기 어려움", "unlimited": "제한 없음"}.get(v, str(v))


def login() -> None:
    st.title("간호사 화면")
    with st.form("login"):
        name = st.text_input("이름", max_chars=40)
        password = st.text_input("비밀번호", type="password")
        if st.form_submit_button("들어가기", type="primary"):
            st.session_state.password = password
            ok, d = call("GET", "/state")
            if ok and name.strip():
                st.session_state.name = name.strip()
                st.rerun()
            st.error("이름을 적어 주세요" if ok else d)


@st.fragment(run_every=1.0)
def live() -> None:
    ok, d = call("GET", "/state")
    if not ok:
        st.error(d, icon="🚨")
        return
    if d["calls_error"]:
        st.warning(d["calls_error"])
    new = [c for c in d["calls"] if not c["acked"]]
    st.subheader(f"호출 {len(new)}건" if new else "호출 없음")
    if new:
        st.audio(beep(max(new, key=lambda c: c["t"])["id"]), format="audio/wav", autoplay=True, loop=any(c["urgent"] for c in new))
    for c in new:
        left, right = st.columns([5, 1], vertical_alignment="center")
        text = f"**{c['reason']}**" + (f" ({c['n']}번)" if c["n"] > 1 else "") + f"  \n{c['t']}" + (f" · 환자: “{c['said']}”" if c["said"] else "")
        (left.error if c["urgent"] else left.warning)(text)
        if right.button("확인", key=c["id"], width="stretch"):
            call("POST", f"/calls/{c['id']}/ack", {"by": st.session_state.name})
            st.rerun(scope="fragment")

    st.subheader("로봇")
    st.markdown("  ".join(f":{'green' if on else 'red'}-badge[{n} {'연결됨' if on else '끊김'}]" for n, on in d["links"].items()))
    r = d["robot"]
    if r is None:
        st.warning("로봇 상태를 알 수 없어요")
    else:
        st.markdown(f"**{r['state']}**" + (f" · {r['phase']}" if r["phase"] else "") + (" · 물건을 쥐고 있어요" if r["holding"] else ""))
        if r["needs_release"]:
            st.error(f"멈춘 이유: {r['reason']}")
            sure = st.checkbox("로봇과 환자 옆을 눈으로 확인했어요. 원인이 없어졌어요")
            if st.button("정지 해제 (로봇은 움직이지 않습니다)", disabled=not sure):
                ok, a = call("POST", "/release", {"by": st.session_state.name})
                if ok and a["ok"]:
                    st.success("해제했어요")
                else:
                    st.error(a if not ok else f"해제하지 못했어요: {a['reason']}")
    old = [c for c in d["calls"] if c["acked"]]
    if old:
        with st.expander(f"확인한 호출 {len(old)}건"):
            for c in old[:20]:
                st.write(f"{c['t']} {c['reason']} → {c['acked']} {c['by']}")


def card() -> None:
    if "seen" not in st.session_state:                   # 고치는 동안 값이 저절로 바뀌지 않게 한 번 읽은 것을 쓴다
        ok, d = call("GET", "/state")
        if not ok:
            return
        st.session_state.seen, st.session_state.history, st.session_state.used = d["card"], d["history"], d["used_ml"]
    c, used = st.session_state.seen, st.session_state.used
    st.subheader("환자 상태 카드")
    if c["updated_at"]:
        st.caption(f"마지막 확인 {c['updated_at']} {c['updated_by']} · 12시간이 지나면 전달을 거부합니다 · 오늘 드린 양 {'모름' if used is None else f'{used:.0f}ml'}")
    else:
        st.warning("카드가 없어요. 저장하기 전에는 로봇이 아무것도 가져다주지 않습니다")
    pick = lambda name, table, key: table[st.radio(name, list(table), index=list(table.values()).index(c[key]), horizontal=True)]  # noqa: E731
    with st.form("card"):
        form = {"patient": st.text_input("환자 (가명)", c["patient"] or "", max_chars=40)}
        form["npo"] = pick("금식 중", YESNO, "npo")
        form["swallow"] = pick("삼킴", SWALLOW, "swallow")
        form["head_up"] = pick("상체를 세웠음", YESNO, "head_up")
        kinds = [UNKNOWN, "제한 없음", "한도 있음"]
        limit = c["fluid_limit_ml"]
        kind = st.radio("하루 수분", kinds, index=0 if limit is None else 1 if limit == "unlimited" else 2, horizontal=True)
        ml = st.number_input("한도 (ml, '한도 있음'일 때)", 0, 10000, int(limit) if isinstance(limit, (int, float)) else 1500, 50)
        form["fluid_limit_ml"] = {kinds[0]: None, kinds[1]: "unlimited", kinds[2]: ml}[kind]
        known = st.radio("알레르기", [UNKNOWN, "확인함"], index=0 if c["allergies"] is None else 1, horizontal=True)
        names = st.text_input("알레르기 성분 (쉼표로 나눔. '확인함'인데 비우면 없음)", ", ".join(c["allergies"] or []))
        form["allergies"] = None if known == UNKNOWN else [x.strip() for x in names.split(",") if x.strip()]
        st.caption("'모름'이 있으면 마실 것을 드리지 않습니다. 바뀐 것이 없어도 저장하면 지금 확인한 것으로 기록됩니다")
        left, right = st.columns(2)
        save = left.form_submit_button("저장", type="primary", width="stretch")
        again = right.form_submit_button("다시 읽기", width="stretch")
    if save:
        ok, d = call("PUT", "/card", {"form": form, "by": st.session_state.name, "seen": c["updated_at"]})
        if ok:
            del st.session_state.seen
            st.toast("저장했어요")
            st.rerun()
        st.error(d)
    if again:
        del st.session_state.seen
        st.rerun()
    with st.expander("바뀐 기록"):
        for h in st.session_state.history:
            st.write(f"{h['t']} {h['by']}: " + (", ".join(f"{FIELDS[k]} {show(a)} → {show(b)}" for k, (a, b) in h["changed"].items()) or "바뀐 것 없이 확인"))


st.set_page_config("간호사 화면", "🏥", layout="wide")
if "name" not in st.session_state:
    login()
else:
    a, b = st.columns(2, gap="large")
    with a:
        live()
    with b:
        card()
