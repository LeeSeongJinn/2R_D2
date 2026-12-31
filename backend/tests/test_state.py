import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.state import State, josa  # noqa: E402
from backend.app.input import phrase  # noqa: E402

CFG = {"tiles": ["water", "tissue", "milk"], "fresh_s": 1.5, "result_show_s": 8.0, "call_show_s": 15.0}
ITEMS = {"water": ("물", "물통"), "tissue": ("곽티슈",)}


def make():
    t = [100.0]
    s = State(CFG, ITEMS, lambda: t[0])

    def task(step="", result="idle", item="", reason="", req="r1"):
        s.on_task(request_id=req, step=step, result=result, item=item, reason=reason)
        s.on_robot(False, False, "")
        s.on_voice()
    return s, t, task


def test_offline_until_manager_and_robot_are_fresh():
    s, t, task = make()
    assert s.view()["screen"] == "offline"
    task()
    assert s.view()["screen"] == "idle" and s.view()["voice"]
    t[0] += 2
    assert s.view()["screen"] == "offline" and not s.view()["voice"]


def test_tiles_skip_unknown_items():
    s, _, _ = make()
    assert [x["id"] for x in s.view()["tiles"]] == ["water", "tissue"]


def test_steps_follow_the_request():
    s, _, task = make()
    task("confirm", "running", "water")
    v = s.view()
    assert (v["screen"], v["title"], v["done"]) == ("confirm", "물통을 드릴까요?", 2)
    task("grasp", "running", "water")
    assert s.view()["done"] == 4
    s.on_robot(False, False, "이동")
    assert s.view()["done"] == 5


def test_result_stays_then_goes_back_to_idle():
    s, t, task = make()
    task("safety", "refused", "water", "지금은 금식 중이에요")
    assert (s.view()["screen"], s.view()["sub"]) == ("refused", "지금은 금식 중이에요")
    for _ in range(9):
        t[0] += 1
        task("safety", "refused", "water", "지금은 금식 중이에요")       # 다시 보내도 시간이 늘지 않는다
    assert s.view()["screen"] == "idle"


def test_stop_does_not_claim_a_call():
    s, _, task = make()
    task("confirm", "stopped", "water", "멈춰")
    v = s.view()
    assert v["screen"] == "stopped" and not v["called"]
    s.on_call()
    assert s.view()["called"]


def test_josa():
    assert josa("휴지", "을", "를") == "휴지를" and josa("물통", "을", "를") == "물통을"


def test_screen_input_only_sends_known_phrases():
    assert phrase("water", ITEMS) == "물 줘" and phrase("yes", ITEMS) == "응" and phrase("nurse", ITEMS) == ""
    assert phrase("멈춰", ITEMS) == "" and phrase(["water"], ITEMS) == "" and phrase(None, ITEMS) == ""


def test_camera_frame_is_given_only_while_fresh():
    s, t, _ = make()
    assert s.frame() is None
    s.on_frame(b"jpg-bytes")
    assert s.frame() == b"jpg-bytes"
    t[0] += CFG["fresh_s"] + 0.1
    assert s.frame() is None                    # 끊긴 뒤의 옛 화면을 지금 화면처럼 보이지 않는다


WAITS = "직원이 확인할 때까지 움직이지 않아요"


def _stopped_sub(reason):
    s, _, task = make()
    task()
    s.on_robot(True, True, "", reason)
    return s.view()["sub"]


def test_stopped_screen_says_why():
    for reason, why in (("voice 생존 신호 끊김", "마이크 신호가 끊겼어요"),
                        ("voice 생존 신호 끊김, 사람 감시 끊김", "마이크 신호가 끊겼어요"),
                        ("사람 감시 끊김", "사람 감시가 끊겼어요"), ("gaze 생존 신호 끊김", "사람 감시가 끊겼어요"),
                        ("가까이에 사람이 있어요", "가까이에 사람이 있어요"), ("음성 정지", "멈춰 달라고 하셔서 섰어요"),
                        ("화면 정지", "화면에서 멈춤을 눌렀어요"), ("긴급 호출", "긴급 호출로 멈췄어요")):
        assert _stopped_sub(reason) == f"{why} · {WAITS}", reason


def test_unknown_stop_reason_is_not_shown():
    assert _stopped_sub("RuntimeError: x") == WAITS and _stopped_sub("") == WAITS


def test_choose_screen_shows_boxes_over_a_fresh_picture():
    s, t, task = make()
    task("choose", "running")
    s.on_boxes([("water", 0.1, 0.2, 0.3, 0.4), ("water", 0.5, 0.2, 0.1, 0.1), ("spoon", 0, 0, 1, 1)])
    assert s.view()["screen"] == "choose" and s.view()["boxes"] == []          # 사진이 없으면 상자도 없다
    s.on_frame(b"jpeg")
    assert s.view()["boxes"] == [{"id": "water", "name": "물통", "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}]
    s.on_boxes([])                                                              # 한 번 놓친 것은 잠깐 남긴다
    assert len(s.view()["boxes"]) == 1
    t[0] += 2
    task("choose", "running")
    s.on_frame(b"jpeg")
    assert s.view()["boxes"] == []


@pytest.mark.parametrize("result", ["idle", "done"])
def test_waiting_screen_has_the_camera_and_boxes(result):
    """시선을 켠 대기 화면은 타일 대신 로봇 카메라에서 고른다 (2026-12-27 사용자 요청)."""
    s, t, task = make()
    task(result=result, item="water")
    s.on_boxes([("water", 0.1, 0.2, 0.3, 0.4)])
    v = s.view()
    assert v["screen"] == result and v["camera"] is False and v["boxes"] == []
    s.on_frame(b"jpg")
    v = s.view()
    assert v["camera"] is True and [b["id"] for b in v["boxes"]] == ["water"]


def test_nurse_calls_are_listed_until_acknowledged():
    s, t, task = make()
    s.on_call("a1", "환자 요청", False)
    s.on_call("e1", "긴급 호출", True)
    s.on_call("e1", "긴급 호출", True)                     # 긴급은 Emergency와 NurseCall로 두 번 온다
    calls = s.nurse_poll(False)["calls"]
    assert [(c["id"], c["urgent"]) for c in calls] == [("e1", True), ("a1", False)]       # 긴급이 먼저
    assert s.ack("e1") and not s.ack("없는 것")
    assert [c["id"] for c in s.nurse_poll(False)["calls"]] == ["a1"]
    s.on_call("e1", "긴급 호출", True)                     # 확인한 것이 늦게 다시 와도 되살아나지 않는다
    assert [c["id"] for c in s.nurse_poll(False)["calls"]] == ["a1"]


def test_patient_screen_knows_whether_anyone_is_watching_for_calls():
    """받는 사람이 없는데 '호출을 보냈어요'라고 했다 (2026-12-27)."""
    s, t, task = make()
    task()
    assert s.view()["nurse_watching"] is False
    s.nurse_poll(False)                                    # 소리를 켜지 않은 화면은 보는 것으로 치지 않는다
    assert s.view()["nurse_watching"] is False
    s.nurse_poll(True)
    assert s.view()["nurse_watching"] is True
    t[0] += 11
    task()
    assert s.view()["nurse_watching"] is False


def test_nurse_page_hears_that_the_robot_side_is_gone():
    s, t, task = make()
    task()
    assert s.nurse_poll(True)["alive"] is True
    t[0] += 5
    assert s.nurse_poll(True)["alive"] is False


def test_a_replayed_old_call_keeps_its_time_and_does_not_mark_the_patient_screen():
    """backend를 다시 켜면 manager가 들고 있던 호출이 다시 온다."""
    import time as wall
    s, t, task = make()
    task()
    old = wall.time() - 3600
    s.on_call("a1", "환자 요청", False, old)
    assert s.view()["called"] is False
    assert s.nurse_poll(False)["calls"][0]["at"] == wall.strftime("%H:%M:%S", wall.localtime(old))
    s.on_call("a2", "환자 요청", False, wall.time())
    assert s.view()["called"] is True


def test_eye_mode_gets_boxes_on_the_idle_screen_too():
    s, _, task = make()
    task()
    s.on_frame(b"jpeg")
    s.on_boxes([("water", 0.1, 0.2, 0.3, 0.4)])
    assert s.view()["screen"] == "idle" and [b["id"] for b in s.view()["boxes"]] == ["water"]


# --- 충전기 꽂기 (통합 프로그램의 화면에만, main.py --plug) ---
def make_plug():
    s, t, _ = make()
    s = State(CFG, ITEMS, lambda: t[0], plug=True)

    def task(step="", result="running", reason="", req="r1"):
        s.on_task(request_id=req, step=step, result=result, item="plug", reason=reason)
        s.on_robot(result == "stopped", False, "")
        s.on_voice()
        return s.view()
    return s, t, task


def test_plug_tile_only_when_asked():
    assert "plug" not in [x["id"] for x in make()[0].view()["tiles"]]
    assert make_plug()[0].view()["tiles"][-1] == {"id": "plug", "name": "충전기 꽂기", "card": "plug"}
    assert "charger" not in [x["id"] for x in make_plug()[0].view()["tiles"]]      # 충전기 칸은 꽂기 하나만


def test_plug_steps_have_their_own_words():
    _, _, task = make_plug()
    for step, screen, title in (("find", "busy", "충전기 자리를 보고 있어요"), ("plug_check", "moving", "옆 사람이 확인하고 있어요"),
                                ("grasp", "moving", "충전기를 잡고 있어요"), ("plug", "moving", "충전기를 꽂고 있어요"),
                                ("press", "moving", "충전기를 끝까지 누르고 있어요")):
        v = task(step)
        assert (v["screen"], v["title"], v["mark"]) == (screen, title, "now"), step
    v = task("done", "done")
    assert (v["screen"], v["title"], v["done"]) == ("done", "충전기를 꽂았어요", len(v["steps"]))


def test_plug_progress_does_not_go_back_while_a_person_checks():
    _, _, task = make_plug()
    seen = [task(s)["done"] for s in ("find", "plug_check", "grasp", "plug_check", "plug", "press", "plug_check", "press")]
    assert seen == [1, 1, 2, 2, 3, 4, 4, 4]
    assert task("find", req="r2")["done"] == 1                       # 새로 시키면 처음부터


@pytest.mark.parametrize("result, screen, title", [("failed", "failed", "충전기를 꽂지 못했어요"), ("refused", "refused", "지금은 충전기를 꽂을 수 없어요")])
def test_plug_that_did_not_work_says_why(result, screen, title):
    _, _, task = make_plug()
    task("plug")
    v = task("plug", result, "2.0mm 덜 들어갔어요")
    assert (v["screen"], v["title"], v["sub"], v["done"], v["mark"]) == (screen, title, "2.0mm 덜 들어갔어요", 3, "fail")


def test_plug_stopped_keeps_where_it_was():
    _, _, task = make_plug()
    task("press")
    v = task("plug_check", "stopped")
    assert (v["screen"], v["done"], v["mark"]) == ("stopped", 4, "fail")


def test_other_items_keep_their_steps_on_the_plug_screen():
    s, _, _ = make_plug()
    s.on_task(request_id="r1", step="grasp", result="running", item="water", reason="")
    s.on_robot(False, False, "")
    assert s.view()["title"] == "물통을 가져가고 있어요" and len(s.view()["steps"]) == 6


# --- 화면의 [멈춤] 뒤 첫 화면으로 (2026-12-30 사용자) ---
def test_after_the_stop_the_main_screen_comes_back():
    s, t, task = make()
    task("", "cancelled", "", "화면 정지")
    v = s.view()
    assert (v["screen"], v["title"], v["held"]) == ("idle", "멈추고 취소했어요", False)
    t[0] += CFG["result_show_s"] + 1
    task("", "cancelled", "", "화면 정지")
    assert s.view()["title"] == "무엇을 가져다 드릴까요?"


def test_a_held_thing_is_told_until_it_is_let_go():
    s, t, task = make()
    task("", "cancelled", "", "화면 정지")
    t[0] += CFG["result_show_s"] + 1
    task("", "cancelled", "", "화면 정지")
    s.on_robot(False, False, "쥐고 섬")
    v = s.view()
    assert v["screen"] == "idle" and v["held"] and "놓기" in v["sub"] and not s.resting()


def test_feeding_has_its_own_screen_while_it_waits_at_the_mouth():
    s = State(CFG, ITEMS, lambda: 100.0, feed=True)

    def task(step, result="running", reason=""):
        s.on_task(request_id="r", step=step, result=result, item="feed", reason=reason)
        s.on_robot(False, False, "")
        return s.view()
    assert [task(k)["screen"] for k in ("find", "feed_check", "pick", "face", "eat", "back", "back_check")] == ["busy", "moving", "moving", "moving", "eating", "moving", "moving"]
    assert task("back_check", reason="7\n비켜났습니까?")["ask"]["id"] == 7 and task("pick", reason="7\n옛 질문")["ask"] is None
    assert task("find", "refused", "승인 전이에요")["sub"] == "승인 전이에요"
