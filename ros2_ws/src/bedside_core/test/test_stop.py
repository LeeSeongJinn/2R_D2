from bedside_core.safety.stop import StopLatch, Watch, precheck

CFG = {"frames": {"base": "base_link"}, "places": {"delivery": [0.4, 0.3, 0.2]},
       "workspace": {"min": [0, -0.8, 0], "max": [0.9, 0.8, 0.8]}, "forbidden_boxes": [],
       "motion": {"travel_z": 0.25, "approach_dz": 0.1}, "safety": {"min_z": 0.005}}
OBJ = {"1": ("water", (0.5, -0.2, 0.1))}


def healthy(now=0.0):
    w = Watch(1.0, 0.5)
    w.beat("voice", now)
    w.beat("gaze", now)
    w.human(True, now)
    return w


def test_faults_before_any_signal():
    assert len(Watch(1.0, 0.5).faults(0.0)) == 3


def test_faults_when_stale_or_invalid():
    w = healthy()
    assert w.faults(0.4) == []
    assert w.faults(0.6) and w.faults(1.1)
    w.human(False, 0.4)
    assert w.faults(0.4)


def test_latch_release():
    latch = StopLatch()
    latch.trip(4, "신호 끊김")
    assert latch.release(["voice 끊김"])[0] is False and latch.stopped
    assert latch.release([])[0] and not latch.stopped


def test_emergency_is_not_downgraded():
    latch = StopLatch()
    latch.trip(2, "긴급")
    latch.trip(1, "음성 정지")
    assert latch.cause == 2


def check(object_id="1", label="water", dest="delivery", objs=OBJ, frame="base_link", cfg=CFG):
    return precheck(object_id, label, dest, objs, frame, cfg)[0]


def test_precheck():
    assert check()
    assert not check(label="tissue")
    assert not check(object_id="9")
    assert not check(dest="nowhere")
    assert not check(frame="camera")
    assert not check(cfg={**CFG, "places": {"delivery": None}})
    assert not check(cfg={**CFG, "workspace": {"min": None, "max": None}})
    assert not check(cfg={**CFG, "forbidden_boxes": None})
    assert not check(objs={"1": ("water", (2.0, 0, 0.1))})
    assert not check(cfg={**CFG, "forbidden_boxes": [{"min": [0.4, -0.3, 0], "max": [0.6, 0, 0.3]}]})


def test_first_cause_stays_and_only_an_emergency_replaces_it():
    latch = StopLatch()
    latch.trip(1, "음성 정지")
    latch.trip(4, "신호 끊김")
    assert (latch.cause, latch.reason) == (1, "음성 정지")
    latch.trip(2, "숨차")
    assert (latch.cause, latch.reason) == (2, "숨차")
    latch.trip(2, "아파")
    assert latch.reason == "숨차"
    latch.release([])
    latch.trip(4, "신호 끊김")
    assert latch.stopped and latch.cause == 4


def test_each_heartbeat_is_watched_by_itself():
    for quiet, name in (("voice", "음성"), ("gaze", "시선")):
        w = healthy()
        w.beat("gaze" if quiet == "voice" else "voice", 5.0)
        w.human(True, 5.0)
        got = w.faults(5.0)
        assert len(got) == 1 and name in got[0]


def test_precheck_refuses_when_any_setting_is_missing():
    for k in ("travel_z", "approach_dz"):
        assert precheck("1", "water", "delivery", OBJ, "base_link", {**CFG, "motion": {**CFG["motion"], k: None}}) == (False, "설정값이 없어요")
    for k in ("motion", "places"):
        assert precheck("1", "water", "delivery", OBJ, "base_link", {**CFG, k: None}) == (False, "설정값이 없어요")


def test_without_people_watch_only_the_voice_signal_counts():
    """2026-12-26 사용자 결정: 사람 감시 없이 휴지를 뽑는 시험. "멈춰"를 듣는 음성 신호는 그대로 있어야 한다."""
    w = Watch(1.0, 0.5, people=False)
    assert w.faults(0.0) == ["음성(마이크) 생존 신호 끊김"]
    w.beat("voice", 0.0)
    assert w.faults(0.5) == [] and w.faults(1.5) == ["음성(마이크) 생존 신호 끊김"]
