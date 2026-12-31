"""tools/integrated의 충전기 꽂기: 말 가르기, 순서, 화면에 알리는 단계. 가짜 팔만 쓴다. 로봇을 움직이지 않는다."""
import sys
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from integrated import plugging, session, voice  # noqa: E402
from bedside_core.safety import body  # noqa: E402

pl, pp = plugging.pl, plugging.pp


class Watch:
    why = ""
    __call__ = lambda self: self.why  # noqa: E731
    __enter__ = lambda self: self  # noqa: E731
    __exit__ = lambda self, *a: None  # noqa: E731


@pytest.fixture
def bench(monkeypatch, tmp_path):
    """고정대의 충전기와 빈 멀티탭. 누르기의 가짜 팔은 따로 있다 (plug_push.mock_top)."""
    monkeypatch.setattr(pp, "PLACE", tmp_path / "place.json")
    monkeypatch.setattr(pp, "OUT", tmp_path / "push")
    monkeypatch.setattr(pl, "LOG", tmp_path / "trials.jsonl")
    monkeypatch.setattr(pp, "HIGH", 0.170)                        # 누르기의 가짜 팔은 175mm에서 시작한다. 실제 순서는 plug_trial.hover가 HIGH보다 3mm 위에 세운다

    def make(answer=lambda t: True, need=37.0, seen=None):
        cfg, arm, _ = pl.table()
        arm.jam, arm.speed = 0.0056, None                       # speed: 실제 팔(ActArm)에는 늘 있다
        m = pp.mock_top(need=need)
        monkeypatch.setattr(pl, "last_full", lambda: m.arm.arm.full)
        asked, steps, watch = [], [], Watch()
        table = N(fixed=[], got=seen or {}, survey=lambda *a, **k: [])
        p = plugging.Plugger(arm, cfg, table, watch, lambda t: None, steps.append, lambda t: asked.append(t) or answer(t), lambda t: "모의")
        p.pusher = lambda run: m
        return N(p=p, arm=arm, cfg=cfg, press=m, asked=asked, steps=steps, watch=watch, table=table)
    return make


def test_it_plugs_all_the_way_and_the_screen_follows(bench):
    b = bench()
    assert b.p.do() == ("done", "충전기를 끝까지 꽂았어요")
    order = [s for i, s in enumerate(b.steps) if s != "plug_check" and s not in b.steps[:i]]
    assert order == ["find", "grasp", "plug", "press"] and "plug_check" in b.steps
    assert b.arm.bodies[0].y == pytest.approx(-0.10, abs=0.004) and pp.at_home(b.press)
    assert b.asked == list(plugging.START) and "40N" in b.asked[0]      # 한 번만 묻는다
    assert [p.name for p in b.table.fixed].count("멀티탭") == 1


@pytest.mark.parametrize("n", [0])
def test_nothing_moves_until_a_person_says_yes(bench, n):
    b = bench(answer=lambda t: t != plugging.START[n])
    assert b.p.do() == ("refused", plugging.QUIT) and b.arm.log == [] and b.arm.grips == [] and b.table.fixed == []


def test_a_stop_while_it_asks_is_not_undone_by_enter(bench):
    b = bench()
    b.p.human = lambda t: setattr(b.watch, "why", "사람이 말로 멈춤") or True
    assert b.p.do()[0] == "refused" and b.arm.log == []


def test_a_stop_after_picking_leaves_the_arm_where_it_is(bench):
    b = bench()
    b.p.say = lambda t: setattr(b.watch, "why", "사람이 말로 멈춤")      # 꽂았다고 알리는 때
    result, why = b.p.do()
    assert result == "halted" and why == "사람이 말로 멈춤" and b.press.arm.arm.log == []


def test_a_cup_in_the_way_keeps_it_from_starting(bench):
    b = bench(seen={"cup": [body.Post("컵", 0.45, -0.10, 0.04, 0.0, 0.10, round=True)]})
    result, why = b.p.do()
    assert result == "refused" and "컵" in why and b.arm.log == [] and b.asked == []


def test_a_cup_beside_the_strip_is_not_excused_but_the_charger_itself_is(bench):
    post = lambda name: body.Post(name, 0.43, 0.17, 0.02, 0.0, 0.07)  # noqa: E731
    assert bench(seen={"charger": [post("충전기")]}).p.do()[0] == "done"
    assert bench(seen={"cup": [post("컵")]}).p.do()[0] == "refused"


def test_unapproved_or_unmeasured_never_asks_nor_moves(bench, monkeypatch):
    b = bench()
    b.cfg["blocked"] = "승인 전이에요"
    assert b.p.do() == ("refused", "승인 전이에요") and b.arm.log == [] and b.asked == []
    b = bench()
    b.cfg["things"]["adapter"]["plug"]["socket"] = None
    assert b.p.do()[0] == "refused" and b.arm.log == []
    b = bench()
    monkeypatch.setattr(pl, "last_full", lambda: None)
    assert b.p.do()[0] == "refused" and b.arm.log == []


def test_not_all_the_way_in_is_not_called_done(bench):
    b = bench(need=60.0)                                          # 40N으로는 덮개가 안 열린다
    result, why = b.p.do()
    assert result == "missed" and "덜 들어갔어요" in why


def test_a_charger_that_is_not_seated_is_not_pressed(bench, monkeypatch):
    b = bench()
    full = b.press.arm.arm.full
    monkeypatch.setattr(pl, "last_full", lambda: full - 0.030)      # 닿은 윗면이 있을 높이보다 훨씬 높다
    result, why = b.p.do()
    assert result == "missed" and "곧게" in why and pp.at_home(b.press)


def test_soft_start_and_speed_are_only_for_plugging(bench):
    b = bench()
    real = {"joint_acc": 0.3491}
    b.arm.arm, b.arm.speed, seen = N(a=real), "전 속도", []
    b.p.human = lambda t: seen.append(real["joint_acc"]) or True
    b.p.do()
    assert min(seen) == b.cfg["things"]["adapter"]["plug"]["acc"] and real["joint_acc"] == 0.3491 and b.arm.speed == "전 속도"


# --- 말 ---
@pytest.mark.parametrize("said", ["충전기 꽂아 줘", "충전기 꽂아주세요", "충전기 좀 콘센트에 꽂아 줄래?", "충전기 꽂아", "충전기를 멀티탭에 꽂아 줘.", "꽂기", "충전기 꽂기", "충전기 꼽아 줘", "충전기 연결해줘", "충전기 연결해 주세요", "충전기 좀 콘센트에 연결해 줘"])
def test_asking_to_plug_is_not_asking_to_bring(said):
    assert voice.plugs(said) and voice.wanted(said) == []


@pytest.mark.parametrize("said", ["충전기 꽂지 마", "충전기 꽂았어?", "충전기 꽂아 놨어", "충전기 꽂혀 있어?", "충전기 꽂아 주지 마", "충전기 연결하지 마", "충전기 연결했어?", "충전기 연결 끊어 줘", "충전기 줘", "컵 꽂아 줘", "충전기 뽑아 줘", "점심 뭐 먹지", ""])
def test_other_words_do_not_plug(said):
    assert not voice.plugs(said)


@pytest.mark.parametrize("said,want", [("충전기 뽑아 줘", []), ("충전기 좀 빼 줘", []), ("충전기 꽂아 놓은 거 줘", []), ("충전기 연결하지 마", []), ("충전기 연결했어?", []), ("충전기 연결 끊어 줘", []), ("휴대폰 연결하게 충전기 줘", ["충전기"]), ("휴지 뽑아 주고 충전기 줘", ["휴지", "충전기"]), ("충전기 줘", ["충전기"])])
def test_unplugging_is_not_bringing(said, want):
    assert voice.wanted(said) == want


# --- 대화와 화면 ---
class Seen:
    def __init__(self):
        self.shown, self.stop = [], ""
        self.speak = self.aloud = lambda text: None
        self.why = lambda: self.stop
        self.soon = lambda text, s: not self.stop
        self.reply = True
        self.sure = lambda text, names=(): self.reply

    def show(self, item="", step="", result="idle", reason=""):
        self.shown.append((item, step, result))


def talk(result, spoken_link=True):
    v, told, did = Seen(), [], []
    watch = Watch()
    s = session.Session(N(width=lambda: 0.1), {"gripper": {"open_min": 0.08}}, {}, None, N(home=lambda: "", _use=lambda *a: None), watch, told.append, lambda t: "", 20,
                        v if spoken_link else None, screen=None if spoken_link else v, card=None)
    s.tell = told.append
    s.plugger = N(step="plug", do=lambda: did.append(1) or result)
    return N(s=s, v=v, told=told, did=did, watch=watch)


@pytest.mark.parametrize("spoken", [True, False])
@pytest.mark.parametrize("result,again,last", [(("done", ""), True, ("plug", "done", "done")), (("missed", "2.0mm 덜 들어갔어요"), True, ("plug", "plug", "failed")), (("refused", "보이는 것: 컵"), True, ("plug", "find", "refused")),
                                               (("refused", plugging.QUIT), True, ("plug", "find", "cancelled")), (("halted", "막힘"), False, ("plug", "plug", "stopped"))])
def test_typed_and_spoken_both_plug_and_show(spoken, result, again, last):
    t = talk(result, spoken)
    assert t.s.once("충전기 꽂아 줘", spoken) is again
    assert t.did == [1] and t.v.shown[0] == ("plug", "find", "running") and t.v.shown[-1] == last


def test_spoken_plugging_is_asked_about_first():
    t = talk(("done", ""))
    t.v.reply = False
    assert t.s.once("충전기 꽂아 줘", True) is True and t.did == []


@pytest.mark.parametrize("said,want", [(("점심 뭐 먹지", "응"), True), (("컵 줘", "아니"), False), (("취소",), False)])
def test_the_question_waits_for_a_real_answer(ear, monkeypatch, said, want):
    """진짜 음성 쪽 물음: 상관없는 말은 넘기고 기다린다. LLM은 부르지 않는다."""
    import threading
    monkeypatch.setattr(voice.understand, "agree", lambda *a: pytest.fail("LLM에 보냄"))
    v = object.__new__(voice.Voice)
    v.__dict__.update(ear.s.__dict__, child=N(poll=lambda: None), speak=lambda text: None)
    for i, text in enumerate(said):
        threading.Timer(0.1 + 0.2 * i, v._hear, [text]).start()
    assert v.sure("휴지 드릴까요?", ["휴지"]) is want


def test_typed_mode_reaches_the_screen_and_its_stop():
    """진짜 ROS로: 마이크 없이 켜도 단계가 나가고, 화면의 [멈춤]은 온다. 앞 일의 멈춤은 다음 일에 남지 않는다. 로봇은 없다."""
    rclpy = pytest.importorskip("rclpy")
    msg = pytest.importorskip("bedside_interfaces.msg")
    import time
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    ctx = Context()
    rclpy.init(context=ctx)
    s, got = voice.Screen(), []
    try:
        s.watch = watch = Watch()
        node = rclpy.create_node("page", context=ctx, namespace=voice.NAMESPACE)
        node.create_subscription(msg.TaskStatus, "task_status", lambda m: got.append((m.item, m.step, m.result)), 10)
        stop = node.create_publisher(msg.Emergency, "emergency", 10)
        ex = SingleThreadedExecutor(context=ctx)
        ex.add_node(node)

        def until(ok):
            end = time.monotonic() + 8
            while not ok() and time.monotonic() < end:
                ex.spin_once(timeout_sec=0.05)
            assert ok()
        s.mark()
        s.busy = True
        s.show("plug", "press", "running")
        until(lambda: ("plug", "press", "running") in got and stop.get_subscription_count() > 0)
        stop.publish(msg.Emergency(kind=msg.Emergency.STOP, source="screen"))
        until(lambda: watch.why == "사람이 화면에서 멈춤")
        s.mark()
        assert s.why() == ""
    finally:
        s.close()
        ctx.shutdown()


def test_with_another_thing_it_does_neither():
    t = talk(("done", ""))
    assert t.s.once("휴지 주고 충전기 꽂아 줘", True) is True and t.did == [] and any("따로" in x for x in t.told)


def test_a_stop_before_it_starts():
    t = talk(("done", ""))
    t.v.stop = "사람이 말로 멈춤"
    assert t.s.once("꽂기", False) is True and t.did == [] and t.v.shown[-1] == ("plug", "find", "cancelled")


def test_every_step_it_tells_has_its_own_words_on_the_patient_screen(bench):
    """프로그램이 보내는 단계 이름과 화면(backend/app/state.py)이 아는 이름이 같다."""
    import yaml
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from backend.app.state import State
    state = State(yaml.safe_load((root / "backend/config/backend.yaml").read_text(encoding="utf-8")), {"charger": ["충전기"]}, plug=True)
    b = bench()
    b.p.do()
    titles = set()
    for step in b.steps:
        state.on_task(request_id="1", step=step, result="running", item="plug", reason="")
        state.on_robot(False, False, "")
        v = state.view()
        titles.add(v["title"])
        assert v["screen"] == ("busy" if step == "find" else "moving") and "물건" not in v["title"], step
    assert len(titles) == 5


# --- 눈으로 고르기 ---
@pytest.fixture
def ear(monkeypatch):
    """ROS 없이, 글로 켰을 때의 환자 화면."""
    import os
    import queue
    s = object.__new__(voice.Screen)
    s.heard, s.busy, s.stopped, s.marked, s.by_screen, s.watch = queue.Queue(), False, float("-inf"), float("-inf"), False, None
    s.task = {"step": ""}
    r, w = os.pipe()
    monkeypatch.setattr(sys, "stdin", os.fdopen(r))
    yield N(s=s, type=lambda text: os.write(w, text.encode()))
    os.close(w)


def test_a_thing_picked_by_eye_is_heard_without_a_microphone(ear):
    import threading
    for text in ("아니", "응", "물통 줘"):                            # 물건만 받는다
        threading.Timer(0.1, ear.s._hear, [text, "screen"]).start()
    assert ear.s.hear("") == ("물통 줘", "screen") and ear.s.busy
    ear.s._hear("컵 줘")                                            # 움직이는 동안 고른 것으로 또 움직이지 않는다
    ear.type("휴지\n")
    assert ear.s.hear("") == ("휴지", False)


def test_stop_before_a_picked_thing_starts(ear):
    ear.s.mark()
    assert ear.s.soon("컵 가져다드릴게요", 0.05) is True
    ear.s._stop(N(source="screen", kind=1, EMERGENCY=2))
    assert ear.s.soon("컵 가져다드릴게요", 5) is False


@pytest.mark.parametrize("spoken_link", [True, False])
def test_a_picked_thing_is_told_first_then_brought(spoken_link):
    """말로 켜든 글로 켜든 같다. 알리는 동안 멈추면 가지 않는다."""
    for stop, brought in (("", [["컵"]]), ("사람이 화면에서 멈춤", [])):
        t, went = talk(("done", ""), spoken_link), []
        t.s.allowed, t.s.fetch, t.v.stop = lambda names: names, lambda names: went.append(names) or True, stop
        assert t.s.once("컵 줘", "screen") is True and went == brought
