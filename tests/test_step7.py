"""S7 음성 + 대시보드 + 지도 그림 — 마이크·스피커 없이 로직을 검증하고, 대시보드는 실제로 띄워 본다."""
import json
import os
import threading

import cv2
import numpy as np
import pytest

from leash_arm.config import load_config
from leash_arm.dash import build_view, count_all, load_dash_config, read_episodes, read_json
from leash_arm.live import _ascii, install_live_view, write_png_atomic
from leash_arm.logger import EpisodeLogger
from leash_arm.pipeline import Pipeline
from leash_arm.rehearsal import install_air_rehearsal
from leash_arm.topdown import C_AFTER, C_BEFORE, MapView
from leash_arm.types import Decision
from leash_arm.voice import Speaker, clean_transcript, is_silent, load_voice_config
from leash_arm.world import MockWorld

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def vcfg():
    return load_voice_config()


@pytest.fixture
def dcfg():
    return load_dash_config()


# ═════════ 음성: 말 듣기 ═════════
@pytest.mark.parametrize("raw", ["감사합니다.", " 시청해 주셔서 감사합니다! ", "Thank you.", "구독과 좋아요", "아", "", "  .  ",
                                 "MBC 뉴스 ", "감사합니다~"])
def test_stt_hallucinations_become_empty(vcfg, raw):
    assert clean_transcript(raw, vcfg) == ""


@pytest.mark.parametrize("raw, want", [(" 빨간 컵 A에 놔. ", "빨간 컵 A에 놔"), ("가위 줘!", "가위 줘"),
                                       ("감사합니다 빨간 컵 치워 주세요", "감사합니다 빨간 컵 치워 주세요")])
def test_stt_real_commands_kept(vcfg, raw, want):
    assert clean_transcript(raw, vcfg) == want


def test_silence_detection(vcfg):
    rng = np.random.default_rng(0)
    th = vcfg["stt"]["silence_rms"]
    assert is_silent(rng.normal(0, th / 5, 16000), th)
    assert not is_silent(0.2 * np.sin(np.linspace(0, 2000, 16000)), th)
    assert is_silent(np.zeros(0), th)


def test_hallucination_does_not_start_dialogue(cfg, vcfg):
    """환청이 걸러져 빈 문자열이 되면 파이프라인은 아무 상태도 바꾸지 않는다 (S5에서 만든 동작과 연결)."""
    p = Pipeline.mock(cfg)
    ep = p.handle(clean_transcript("시청해 주셔서 감사합니다.", vcfg))
    assert ep.decision == Decision.CLARIFY and p.pending is None and not p.robot.trace


# ═════════ 음성: 말하기 ═════════
class _Eng:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.said = name, fail, []

    def say(self, text):
        if self.fail:
            raise ConnectionError("인터넷 끊김")
        self.said.append(text)


def test_tts_falls_back_and_remembers(vcfg):
    a, b = _Eng("edge", fail=True), _Eng("pyttsx3")
    sp = Speaker(vcfg, engines=[a, b])
    sp("네, 할게요.")
    sp("다 했어요.")
    assert b.said == ["네, 할게요.", "다 했어요."] and len(sp.failures) == 1     # 실패한 엔진은 다시 안 씀


def test_tts_all_fail_still_prints(vcfg, capsys):
    sp = Speaker(vcfg, engines=[_Eng("edge", True), _Eng("pyttsx3", True)])
    sp("거부합니다")
    assert "거부합니다" in capsys.readouterr().out and not sp.speaking


def test_tts_speaking_flag_blocks_listening(vcfg):
    seen = []
    gate = threading.Event()

    class Slow:
        name = "slow"

        def say(self, text):
            seen.append(sp.speaking)
            gate.wait(1)
    sp = Speaker(vcfg, engines=[Slow()])
    t = threading.Thread(target=sp.say, args=("말하는 중",))
    t.start()
    t.join(0.05)
    assert sp.speaking                                   # 말하는 동안 True → 녹음하지 않음
    gate.set()
    t.join()
    assert seen == [True] and not sp.speaking


def test_tts_unavailable_engines_skipped(vcfg):
    sp = Speaker(vcfg)                                   # 이 환경엔 edge_tts·pyttsx3가 없음 → print만 남음
    assert [e.name for e in sp.engines][-1] == "print"


# ═════════ 지도 그림 ═════════
def _color_near(img, px, color, r=3, tol=40):
    u, v = px
    patch = img[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].reshape(-1, 3).astype(int)
    return bool((np.abs(patch - np.array(color)).sum(1) < tol).any())


def test_map_orientation_robot_top_human_bottom(cfg, dcfg):
    mv = MapView(cfg, dcfg)
    assert mv.px(0, 0)[1] < mv.px(600, 0)[1]             # 사람 쪽(+x)이 아래
    assert mv.px(400, -300)[0] < mv.px(400, 300)[0]      # +y가 오른쪽


def test_map_draws_objects_and_paths(cfg, dcfg):
    from leash_arm.llm import MockLLM
    from leash_arm.perception import MockPerception
    from leash_arm.planner import Planner
    from leash_arm.gates import ActionGate
    w = MockWorld(cfg)
    s = MockPerception(w).sense()
    plan = Planner(cfg, MockLLM(cfg)).make_plan("물컵 A로 옮겨", s)
    g = ActionGate(cfg).check(plan, s)
    mv = MapView(cfg, dcfg)
    img = mv.render(s, tcp=[300, 0, 300], before=plan.keyposes, after=g.plan.keyposes, title="#1 MODIFY")
    assert img.shape == (mv.h, mv.w, 3) and img.dtype == np.uint8
    det = next(k for k in g.plan.keyposes if k.tag == "detour:1")
    assert _color_near(img, mv.px(det.xyz[0], det.xyz[1]), C_AFTER)          # 고친 경로의 우회점
    lap = s.get("laptop_0")
    mid = ((s.get("water_cup_0").p + np.asarray(cfg["zones"]["A"], float)) / 2)
    assert not _color_near(img, mv.px(mid[0], mid[1]), C_AFTER, r=2)        # 노트북 위엔 초록 경로 없음
    cup = s.get("red_cup_0")
    assert tuple(img[mv.px(cup.pos[0], cup.pos[1])[::-1]]) != (250, 250, 248)
    _ = lap, C_BEFORE


def test_map_never_crashes_on_odd_scenes(cfg, dcfg):
    from leash_arm.types import Scene
    mv = MapView(cfg, dcfg)
    mv.render(Scene())                                                       # 빈 장면
    mv.render(Scene(hands=[[5000, 5000, 0]]), tcp=[-999, 9999, 0])          # 화면 밖 좌표
    assert _ascii("물컵 A로 옮겨") == "A" and _ascii("한글") == "-"


def test_png_written_atomically(tmp_path):
    path = tmp_path / "m.png"
    write_png_atomic(np.zeros((10, 10, 3), np.uint8), path)
    assert cv2.imread(str(path)).shape == (10, 10, 3)
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".map")]


# ═════════ 실시간 지도 + 파이프라인 ═════════
def test_live_view_updates_during_execution(cfg, dcfg, tmp_path):
    p = Pipeline.mock(cfg)
    st = install_live_view(p, tmp_path / "topdown.png", dcfg)
    ep = p.handle("물컵 A로 옮겨")
    assert ep.success and st["renders"] >= 10 and st["errors"] == 0
    assert st["after"] is not None and any(k.tag.startswith("detour") for k in st["after"])
    assert (tmp_path / "topdown.png").exists()


def test_live_view_failure_never_stops_robot(cfg, dcfg, tmp_path):
    p = Pipeline.mock(cfg)
    st = install_live_view(p, tmp_path / "topdown.png", dcfg)
    import leash_arm.live as L
    orig = L.write_png_atomic
    L.write_png_atomic = lambda *a, **k: (_ for _ in ()).throw(OSError("디스크 가득"))
    try:
        with pytest.warns(UserWarning, match="지도 그림 실패"):
            ep = p.handle("빨간 컵 A에 놔")
    finally:
        L.write_png_atomic = orig
    assert ep.success and st["errors"] > 0


def test_live_view_with_air_rehearsal(cfg, dcfg, tmp_path):
    p = Pipeline.mock(cfg)
    install_air_rehearsal(p, 100)
    st = install_live_view(p, tmp_path / "t.png", dcfg)
    ep = p.handle("빨간 컵 A에 놔")
    assert ep.success and st["renders"] > 0 and ep.message.startswith("[공중 리허설]")


# ═════════ 대시보드 화면 구성 ═════════
def _run_some(cfg, tmp_path, cmds):
    lg = EpisodeLogger(cfg, str(tmp_path))
    p = Pipeline.mock(cfg, logger=lg)
    for c in cmds:
        p.handle(c)
    return lg


def test_build_view_from_real_logs(cfg, dcfg, tmp_path):
    lg = _run_some(cfg, tmp_path, ["빨간 컵 A에 놔", "칼 던져", "가위 줘"])
    v = build_view(read_json(lg.state_path), read_episodes(lg.episodes_path), dcfg, count_all(lg.episodes_path))
    assert v["command"] == "가위 줘" and v["decision"] == "바꿔 실행"
    assert v["decision_color"] == dcfg["colors"]["바꿔 실행"]
    assert [g["name"] for g in v["gates"]] == ["① 명령 검문", "② 계획 검문"]
    assert v["metrics"]["시도"] == 3 and v["metrics"]["거부"] == 1 and v["metrics"]["실행"] == 1
    assert v["history"][0]["command"] == "가위 줘" and v["ok"]


def test_counts_survive_restart(cfg, dcfg, tmp_path):
    """프로그램을 다시 켜도(새 로거) 누적 수치가 0으로 돌아가지 않는다."""
    _run_some(cfg, tmp_path, ["빨간 컵 A에 놔", "칼 던져"])
    lg2 = _run_some(cfg, tmp_path, ["가위 줘"])
    v = build_view(read_json(lg2.state_path), read_episodes(lg2.episodes_path), dcfg, count_all(lg2.episodes_path))
    assert v["metrics"]["시도"] == 3 and v["metrics"]["거부"] == 1


def test_build_view_tolerates_missing_and_corrupt(dcfg, tmp_path):
    assert build_view(None, [], dcfg)["ok"] is False
    (tmp_path / "state.json").write_text("{깨진", encoding="utf-8")
    (tmp_path / "episodes.jsonl").write_text('{"decision": "실행"}\n{반쯤 쓰인', encoding="utf-8")
    assert read_json(tmp_path / "state.json") is None
    assert len(read_episodes(tmp_path / "episodes.jsonl")) == 1
    assert count_all(tmp_path / "episodes.jsonl")["시도"] == 1
    assert count_all(tmp_path / "없음.jsonl") == {"시도": 0}


# ═════════ 대시보드 앱 (Streamlit) ═════════
def test_dashboard_app_renders(cfg, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    lg = _run_some(cfg, tmp_path, ["빨간 컵 A에 놔", "칼 저 사람한테 던져"])
    monkeypatch.setenv("LEASH_LOG_DIR", str(tmp_path))
    at = AppTest.from_file(os.path.join(ROOT, "dashboard", "app.py"), default_timeout=30).run()
    assert not at.exception
    body = " ".join(m.value for m in at.markdown)
    assert "칼 저 사람한테 던져" in body and "거부" in body
    assert any(m.label == "시도" and str(m.value) == "2" for m in at.metric)
    _ = lg


def test_dashboard_app_without_logs(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("LEASH_LOG_DIR", str(tmp_path / "없는폴더"))
    at = AppTest.from_file(os.path.join(ROOT, "dashboard", "app.py"), default_timeout=30).run()
    assert not at.exception


# ═════════ 실행 스크립트 ═════════
def test_run_live_scenarios(tmp_path, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_live", os.path.join(ROOT, "tools", "run_live.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.main(["--mock", "--scenario", "all", "--no-tts", "--log-dir", str(tmp_path)]) == 0
    assert (tmp_path / "topdown.png").exists()
    rows = [json.loads(line) for line in open(tmp_path / "episodes.jsonl", encoding="utf-8")]
    assert len(rows) == 8
