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
