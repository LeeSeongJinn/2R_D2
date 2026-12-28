"""시선 → 확인 → 로봇 흐름 (web/flow.py). 카메라·모델 없이 시각과 시선을 직접 넣는다. 장비를 안 움직인다.
실행: cd gaze_ui && ~/gaze_env/bin/python -m pytest -q tests
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web"))
import flow as fl  # noqa: E402
from confirm import GazeCards  # noqa: E402
from mock_robot import MockRobot  # noqa: E402

TISSUE, CUP = [-10.0, -40.0], [15.0, -40.0]       # 물건 두 개의 시선 각도 (도)
YES, NO = [-25.0, -25.0], [25.0, -25.0]            # 예/아니오 카드
AWAY = [0.0, 10.0]                                 # 아무것도 아닌 곳


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class CountingRobot(MockRobot):
    """보낸 명령을 센다 (fetch는 받은 것만, stop은 모두)."""
    def __init__(self):
        super().__init__(speed=50.0)
        self.calls = []

    def fetch(self, item):
        self.calls.append(("fetch", item))
        return super().fetch(item)

    def stop(self):
        self.calls.append(("stop",))
        return super().stop()


def make(items=None, err=""):
    clock, robot = Clock(), CountingRobot()
    items = [{"label": "휴지", "angle": TISSUE, "poly": [], "box": [0, 0, 1, 1]},
             {"label": "컵", "angle": CUP, "poly": [], "box": [0, 0, 1, 1]}] if items is None else items
    look = lambda: (items, [], err)  # noqa: E731
    f = fl.Flow(robot, look, GazeCards(fl.Dwell, [YES, NO], fl.CONFIRM_HOLD, fl.LIMIT), clock=clock)
    return f, robot, clock


def look_at(f, clock, ang, seconds, face_ok=True, desk_ok=True, state="ok"):
    for _ in range(int(seconds / 0.05)):
        clock.t += 0.05
        f.tick({"state": state, "angle": ang}, face_ok, desk_ok)


def test_yes_sends_one_fetch_and_finishes():
    f, robot, clock = make()
    assert f.start()[0] and f.state == fl.SELECT
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    assert f.state == fl.CONFIRM and robot.calls == []          # 고르기만 했다: 아직 아무것도 안 보냄
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    assert f.state == fl.RUN and robot.calls == [("fetch", "휴지")]
    end = time.monotonic() + 5
    while f.state == fl.RUN and time.monotonic() < end:
        clock.t += 0.5
        f.tick({"state": "ok", "angle": AWAY}, True, True)
        time.sleep(0.02)
    assert f.state == fl.DONE and robot.calls == [("fetch", "휴지")]
    clock.t += fl.SHOW_S + 1
    f.tick({"state": "ok", "angle": AWAY}, True, True)
    assert f.state == fl.IDLE


def test_no_sends_nothing_and_goes_back_to_select():
    f, robot, clock = make()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    look_at(f, clock, NO, fl.CONFIRM_HOLD + 0.2)
    assert f.state == fl.SELECT and robot.calls == []


def three():
    return make([{"label": n, "angle": a, "poly": [], "box": [0, 0, 1, 1]} for n, a in
                 (("휴지", [-10.0, -40.0]), ("컵", [3.0, -40.0]), ("물통", [15.0, -40.0]))])


def test_no_asks_the_next_nearest_then_the_name():
    f, robot, clock = three()
    said = []
    f.say = said.append
    f.start()
    look_at(f, clock, [-8.0, -40.0], fl.HOLD + 0.2)
    assert f.items[f.target]["label"] == "휴지"
    look_at(f, clock, NO, fl.CONFIRM_HOLD + 0.2)
    assert f.state == fl.CONFIRM and f.items[f.target]["label"] == "컵"
    look_at(f, clock, NO, fl.CONFIRM_HOLD * 2)                   # 카드에서 눈을 떼지 않았다: 두 번째 답이 아니다
    assert f.state == fl.CONFIRM and f.items[f.target]["label"] == "컵"
    look_at(f, clock, AWAY, 0.3)
    look_at(f, clock, NO, fl.CONFIRM_HOLD + 0.2)
    assert f.state == fl.SELECT and robot.calls == [] and any("이름을 말씀해 주세요" in s for s in said)
    look_at(f, clock, [15.0, -40.0], fl.HOLD + 0.2)              # 다시 고를 수 있고, 답도 다시 받는다
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    assert robot.calls == [("fetch", "물통")]


def test_yes_to_the_next_candidate_is_sent():
    f, robot, clock = three()
    f.start()
    look_at(f, clock, [-8.0, -40.0], fl.HOLD + 0.2)
    look_at(f, clock, NO, fl.CONFIRM_HOLD + 0.2)
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    assert robot.calls == [("fetch", "컵")]


def test_no_answer_sends_nothing():
    f, robot, clock = make()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    look_at(f, clock, AWAY, fl.CONFIRM_TIMEOUT + 1)
    assert f.state == fl.SELECT and robot.calls == []


def test_staring_at_item_is_not_yes():
    f, robot, clock = make()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    look_at(f, clock, TISSUE, fl.CONFIRM_TIMEOUT - 1)
    assert f.state == fl.CONFIRM and robot.calls == []


def test_stop_during_select_or_confirm_sends_nothing():
    f, robot, clock = make()
    f.start()
    look_at(f, clock, TISSUE, 1.0)
    f.stop()
    assert f.state == fl.IDLE and robot.calls == []
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    f.stop()
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.5)               # 중지 뒤에 예 카드를 봐도 보내지 않는다
    assert f.state == fl.IDLE and robot.calls == []


def test_stop_during_run_sends_stop_at_once():
    f, robot, clock = make()
    robot.speed = 0.5                                          # 오래 걸리게
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    assert f.state == fl.RUN
    f.stop()
    assert f.state == fl.STOPPED and robot.calls == [("fetch", "휴지"), ("stop",)]


def test_no_items_sends_nothing():
    f, robot, clock = make(items=[])
    f.start()
    assert f.state == fl.FAIL and "찾지 못했어요" in f.message and robot.calls == []


def test_desk_camera_error_sends_nothing():
    f, robot, clock = make(err="책상 카메라 사진이 없어요")
    f.start()
    assert f.state == fl.FAIL and robot.calls == []


def test_camera_lost_while_selecting_sends_nothing():
    for face_ok, desk_ok in ((False, True), (True, False)):
        f, robot, clock = make()
        f.start()
        look_at(f, clock, TISSUE, fl.HOLD - 0.5)
        look_at(f, clock, TISSUE, fl.LOST_S + 0.5, face_ok=face_ok, desk_ok=desk_ok)
        assert f.state == fl.FAIL and "끊겼어요" in f.message and robot.calls == []


def test_camera_lost_while_confirming_sends_nothing():
    f, robot, clock = make()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    look_at(f, clock, YES, fl.LOST_S + 0.5, face_ok=False)
    assert f.state == fl.FAIL and robot.calls == []


def test_no_face_does_not_fill():
    f, robot, clock = make()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 1, state="noface")
    assert f.state == fl.SELECT and robot.calls == []


def test_item_without_model_is_refused_by_robot():
    f, robot, clock = make()
    f.start()
    look_at(f, clock, CUP, fl.HOLD + 0.2)
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    assert f.state == fl.FAIL and "가져올 수 없어요" in f.message and robot.fetches == []


def test_robot_link_lost_marks_failure():
    f, robot, clock = make()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    robot.state = lambda: {"connected": False}
    look_at(f, clock, AWAY, fl.ROBOT_LOST_S + 1)
    assert f.state == fl.FAIL and "연결이 끊겼어요" in f.message


def test_robot_that_came_home_empty_handed_ends_the_wait():
    """두 번 못 집고 빈손으로 돌아온 결과(missed)를 모르면 화면이 끝없이 '가져오는 중'에 머문다."""
    f, robot, clock = make()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    robot.fetch = lambda item: robot.calls.append(("fetch", item)) or {"ok": True, "accepted": True}
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    assert f.state == fl.RUN
    robot._set(state="idle", result="missed", message="직원을 불러 주세요")
    look_at(f, clock, AWAY, 1.0)
    assert f.state == fl.FAIL and "직원" in f.message


class UndoRobot(CountingRobot):
    """되돌릴 일이 하나 있는 로봇."""
    def undo(self, i=""):
        self.calls.append(("undo", i))
        self._set(state="working", result="", message="원래 자리로 옮겨요")
        return {"accepted": True}


def test_undo_button_follows_the_robot_to_the_end():
    f, _, clock = make()
    f.robot = robot = UndoRobot()
    assert f.undo("e1") == (True, "") and f.state == fl.RUN and robot.calls == [("undo", "e1")]
    look_at(f, clock, AWAY, 0.5)
    assert f.undo("e1")[0] is False and f.start()[0] is False                # 하는 중에는 새로 받지 않는다
    robot._set(state="idle", result="returned", message="제자리에 돌려놓았어요 (차이 1mm)")
    look_at(f, clock, AWAY, 0.5)
    assert f.state == fl.DONE and "제자리" in f.message


def test_undo_can_be_stopped_and_refused():
    f, robot, clock = make()
    assert f.undo("e1") == (False, "되돌릴 것이 없어요") and f.state == fl.IDLE
    f.robot = robot = UndoRobot()
    f.undo("e1")
    f.stop()
    assert f.state == fl.STOPPED and robot.calls[-1] == ("stop",)
    f, robot, clock = make()
    f.start()
    assert not f.undo("e1")[0] and robot.calls == []


# ───────── 시작할 때 가운데 점으로 시선 맞추기 ─────────

CENTER = [0.0, -38.0]
TISSUE_NEAR = [-6.0, -40.0]


def aligned(items=None):
    f, robot, clock = make(items)
    f.align_at = CENTER
    return f, robot, clock


def off(ang, by):
    return [ang[0] + by[0], ang[1] + by[1]]


def near():
    return [{"label": n, "angle": a, "poly": [], "box": [0, 0, 1, 1]} for n, a in (("휴지", [-6.0, -40.0]), ("컵", [4.0, -40.0]))]


BIAS = [7.0, -2.0]                                              # 이 사람은 늘 이만큼 어긋나게 나온다


def test_without_align_a_biased_gaze_picks_the_neighbour():
    f, robot, clock = make(near())
    f.start()
    look_at(f, clock, off(TISSUE_NEAR, BIAS), fl.HOLD + 0.2)
    assert f.state == fl.CONFIRM and f.items[f.target]["label"] == "컵"       # 휴지를 봤는데 컵


def test_align_fixes_the_same_gaze_then_selects_and_sends():
    f, robot, clock = aligned(near())
    assert f.start()[0] and f.state == fl.ALIGN and not f.start()[0]
    look_at(f, clock, off(CENTER, BIAS), fl.ALIGN_WAIT + fl.ALIGN_HOLD + 0.2)
    assert f.state == fl.SELECT and robot.calls == []
    assert abs(f.shift[0] + BIAS[0]) < 0.1 and abs(f.shift[1] + BIAS[1]) < 0.1
    look_at(f, clock, off(TISSUE_NEAR, BIAS), fl.HOLD + 0.2)
    assert f.state == fl.CONFIRM and f.items[f.target]["label"] == "휴지"
    look_at(f, clock, off(YES, BIAS), fl.CONFIRM_HOLD + 0.2)
    assert robot.calls == [("fetch", "휴지")]


def test_align_does_not_start_when_the_center_dot_is_hidden():
    items = near()
    items[0]["on_center"] = True
    f, robot, clock = aligned(items)
    ok, why = f.start()
    assert not ok and "휴지에 가려져" in why and f.state == fl.IDLE and f.message == why       # 화면에 이유가 남는다


def test_align_ignores_gaze_during_the_guide():
    f, robot, clock = aligned()
    f.start()
    look_at(f, clock, off(CENTER, [5.0, 0.0]), fl.ALIGN_WAIT - 0.2)     # 안내를 듣는 동안 옆을 봄
    look_at(f, clock, CENTER, fl.ALIGN_HOLD + 0.4)
    assert f.state == fl.SELECT and abs(f.shift[0]) < 0.1


def test_align_refuses_far_or_moving_gaze():
    for ang, word in ((off(CENTER, [15.0, 0.0]), "직원이 확인"), (None, "다시 시작")):
        f, robot, clock = aligned()
        f.start()
        for i in range(int((fl.ALIGN_TIMEOUT + 1) / 0.05)):
            clock.t += 0.05
            f.tick({"state": "ok", "angle": ang or off(CENTER, [6.0 if i // 10 % 2 else -6.0, 0.0])}, True, True)
        assert f.state == fl.FAIL and word in f.message and robot.calls == [] and not f.shift.any()


def test_align_blink_ok_but_lost_face_starts_over():
    f, robot, clock = aligned()
    f.start()
    look_at(f, clock, CENTER, fl.ALIGN_WAIT + 1.0)
    look_at(f, clock, None, 0.2, state="blink")
    look_at(f, clock, CENTER, 1.0)
    assert f.state == fl.SELECT                                 # 짧은 깜빡임은 이어서 센다
    f, robot, clock = aligned()
    f.start()
    look_at(f, clock, CENTER, fl.ALIGN_WAIT + 1.0)
    look_at(f, clock, None, 0.2, state="noface")
    look_at(f, clock, CENTER, 1.0)
    assert f.state == fl.ALIGN                                  # 얼굴이 사라지면 처음부터


def test_align_stop_and_camera_loss_send_nothing():
    f, robot, clock = aligned()
    f.start()
    look_at(f, clock, CENTER, 1.0)
    f.stop()
    assert f.state == fl.IDLE and robot.calls == []
    f.start()
    look_at(f, clock, CENTER, fl.LOST_S + 0.3, face_ok=False)
    assert f.state == fl.FAIL and robot.calls == []


def test_each_start_forgets_the_last_person():
    f, robot, clock = aligned()
    f.start()
    look_at(f, clock, off(CENTER, [6.0, 0.0]), fl.ALIGN_WAIT + fl.ALIGN_HOLD + 0.2)
    assert f.shift.any()
    f.stop()
    f.start()
    assert f.state == fl.ALIGN and not f.shift.any()


def test_align_desk_camera_loss_sends_nothing():
    f, robot, clock = aligned()
    f.start()
    look_at(f, clock, CENTER, fl.LOST_S + 0.3, desk_ok=False)
    assert f.state == fl.FAIL and "책상 카메라" in f.message and robot.calls == [] and not f.shift.any()


def test_align_works_at_10_frames_per_second_but_not_at_3():
    """맞추려면 1.8초 안에 시선 8장 이상이 필요하다. GPU(30장/초)·초당 10장은 되고, CPU의 큰 모델(초당 3~4장)은 못 맞춘다."""
    for fps, ok in ((10, True), (3, False)):
        f, robot, clock = aligned()
        f.start()
        for _ in range(int((fl.ALIGN_WAIT + fl.ALIGN_HOLD + 1.0) * fps)):
            clock.t += 1 / fps
            f.tick({"state": "ok", "angle": off(CENTER, [4.0, 1.0])}, True, True)
        assert (f.state == fl.SELECT) is ok and robot.calls == []


# ───────── 물건을 옮겨도 따라가기 (2026-12-28 사용자) ─────────

def tracked():
    """seen으로 다시 본 책상을 넣는 흐름. now는 그 장면을 찍은 때를 정한다."""
    clock, robot = Clock(), CountingRobot()
    desk = {"items": [{"label": "휴지", "angle": TISSUE, "poly": [], "box": [0, 0, 1, 1]},
                      {"label": "컵", "angle": CUP, "poly": [], "box": [0, 0, 1, 1]}]}
    latest = []

    def put(items):
        desk["items"] = items
        latest[:] = [(list(items), [], "", clock.t)]
    f = fl.Flow(robot, lambda: (list(desk["items"]), [], ""), GazeCards(fl.Dwell, [YES, NO], fl.CONFIRM_HOLD, fl.LIMIT), clock=clock,
                seen=lambda: latest[0] if latest else None)
    return f, robot, clock, put


MOVED = [-10.0, -20.0]                                 # 휴지를 옮긴 자리 (시선으로 20도)


def test_a_moved_item_is_chosen_where_it_is_now():
    f, robot, clock, put = tracked()
    f.start()
    clock.t += 0.1
    put([{"label": "휴지", "angle": MOVED, "poly": [], "box": [0, 0, 1, 1]}, {"label": "컵", "angle": CUP, "poly": [], "box": [0, 0, 1, 1]}])
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    assert f.state == fl.SELECT                                   # 옛 자리를 봐도 고르지 않는다
    look_at(f, clock, MOVED, fl.HOLD + 0.2)
    assert f.state == fl.CONFIRM and f.items[f.target]["label"] == "휴지" and f.items[f.target]["angle"] == MOVED


def test_looking_carries_on_while_the_item_moves_a_little():
    f, robot, clock, put = tracked()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD * 0.7)
    near = [TISSUE[0] + 2.0, TISSUE[1]]
    put([{"label": "휴지", "angle": near, "poly": [], "box": [0, 0, 1, 1]}, {"label": "컵", "angle": CUP, "poly": [], "box": [0, 0, 1, 1]}])
    look_at(f, clock, near, fl.HOLD * 0.4)
    assert f.state == fl.CONFIRM                                  # 처음부터 다시 세지 않는다


def test_confirm_is_dropped_when_the_item_is_taken_away_or_moved():
    for after in ([{"label": "컵", "angle": CUP, "poly": [], "box": [0, 0, 1, 1]}],
                  [{"label": "휴지", "angle": [TISSUE[0] + 12.0, TISSUE[1]], "poly": [], "box": [0, 0, 1, 1]}]):
        f, robot, clock, put = tracked()
        f.start()
        look_at(f, clock, TISSUE, fl.HOLD + 0.2)
        assert f.state == fl.CONFIRM
        put(after)
        look_at(f, clock, YES, fl.GONE_S + 0.3)
        put(after)
        look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
        assert robot.calls == [] and f.state in (fl.SELECT, fl.CONFIRM) and (f.state == fl.SELECT or f.items[f.target]["label"] != "휴지" or f.items[f.target]["angle"] != TISSUE)


def test_one_missed_picture_does_not_drop_the_item():
    f, robot, clock, put = tracked()
    f.start()
    look_at(f, clock, TISSUE, fl.HOLD + 0.2)
    put([{"label": "컵", "angle": CUP, "poly": [], "box": [0, 0, 1, 1]}])       # 한 장 못 찾음
    look_at(f, clock, YES, 0.3)
    put([{"label": "휴지", "angle": TISSUE, "poly": [], "box": [0, 0, 1, 1]}, {"label": "컵", "angle": CUP, "poly": [], "box": [0, 0, 1, 1]}])
    look_at(f, clock, YES, fl.CONFIRM_HOLD + 0.2)
    assert robot.calls == [("fetch", "휴지")]
