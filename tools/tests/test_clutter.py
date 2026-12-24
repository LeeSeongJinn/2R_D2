"""테이블에 물건 여럿을 함께 두고 하나를 가져다주기. 가짜 팔과 만들어 낸 그림만 쓴다. 장비를 안 움직인다."""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import fake_episodes as fe  # noqa: E402
import fake_scene as sc  # noqa: E402
import fetch_server as fs  # noqa: E402
import fetch_thing as ft  # noqa: E402

from bedside_core.safety import body  # noqa: E402

TABLE = {"bottle": (0.68, -0.10, 0.4), "cup": (0.60, 0.16), "tissue_box": (0.42, 0.15, 0.1), "charger": (0.44, -0.12, 0.4)}


def station(label, table, mode="fetch"):
    cfg = fs.thing_config(label, moves=False)
    for v in (cfg["speed"], cfg["speed"]["low"], cfg["give"]):
        v["tip_max"] = 1e9                                  # 가짜 팔이 실제보다 훨씬 빨리 움직인다
    cfg["loop"].update(settle_s=0.0, poll_s=0.002, start_wait_s=0.01)
    cfg["give"].update(after_open_s=0.01)
    links = cfg["limits"]["links"]
    w = sc.FakeWorld(cfg["start_joints"], links, [fe.MAKE[n](*x) for n, x in table.items()], fast=2000)
    pose = ft.rp.eye_of(links)
    return ft.rp.Station(w, sc.FakeCamera(w, pose, w.scene), sc.FakeEyes(w, pose, w.scene), cfg, label, None, fs.ROOT / "logs/mock", mode), w, cfg


def bring(label, table):
    st, w, cfg = station(label, table)
    up = np.array([0, 0, (cfg["give"]["lift_n"] + 1) * cfg["give"]["up_sign"]], float)
    return ft.fetch(st, lambda: "", lambda s: None, lambda s: None, waiting=lambda: threading.Timer(0.3, lambda: setattr(w, "push", up)).start()), w, cfg


def test_other_things_are_measured_where_they_stand():
    st, _, cfg = station("bottle", TABLE)
    st.measure()
    near = {o.name: o for o in cfg["others"]}
    assert set(near) == {"컵", "티슈 갑", "충전기"}
    for name, label in (("컵", "cup"), ("티슈 갑", "tissue_box"), ("충전기", "charger")):
        assert np.hypot(near[name].x - TABLE[label][0], near[name].y - TABLE[label][1]) < 0.008
    assert near["컵"].half >= cfg["things"]["cup"]["half"]         # 뚜껑보다 넓은 몸통까지


def test_recording_still_wants_one_thing_only():
    st, _, _ = station("bottle", TABLE, mode="mock")
    with pytest.raises(ft.rp.sp.NotYet, match="만 두세요"):
        st.measure()


@pytest.mark.parametrize("label", ["bottle", "cup", "charger"])
def test_one_thing_is_handed_over_and_the_rest_stay(label):
    (state, text), w, cfg = bring(label, TABLE)
    assert state == "handed", text
    for b in w.scene():
        if b.label != label:
            assert (b.x, b.y) == pytest.approx(TABLE[b.label][:2])


def test_nothing_starts_when_the_way_is_blocked():
    """병 바로 앞에 컵이 있으면 손이 들어갈 틈이 없다. 무엇이 막는지 말하고 움직이지 않는다."""
    (state, text), w, _ = bring("bottle", {"bottle": (0.68, 0.0, 0.4), "cup": (0.55, 0.0)})
    assert state == "refused" and "컵이 있어요" in text and not w.log
