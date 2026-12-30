"""한 일의 기록과 되돌릴 순서 (memory/episodes.py)."""
import json

from bedside_core.memory.episodes import ALREADY, HANDED, RETURNED, Episodes

AT = {"x": 0.6, "y": 0.1, "z": 0.09, "yaw": 0.3, "top": 0.19, "table": -0.005}


class Clock:
    t = 1_000_000.0

    def __call__(self):
        return self.t


def do(e, name, result=HANDED, undo_of=""):
    i = e.begin(name, name, name, AT, [{"label": name, "x": 0.6}], undo_of)
    e.end(i, result, "patient" if result == HANDED else AT)
    return i


def book(tmp_path, clock=None, **kw):
    return Episodes(tmp_path, **{"max_age_s": 3600, "most": 10, **kw}, clock=clock or Clock())


def test_scene_is_on_disk_before_the_move_and_the_end_is_one_line(tmp_path):
    e = book(tmp_path)
    i = e.begin("물통", "bottle", "병", AT, [{"label": "bottle", "x": 0.6}, {"label": "cup", "x": 0.5}])
    scene = json.loads((tmp_path / f"scenes/{i}.json").read_text(encoding="utf-8"))
    assert [o["label"] for o in scene["objects"]] == ["bottle", "cup"] and not (tmp_path / "episodes.jsonl").exists()
    assert e.last() is None                                    # 끝나지 않은 일은 되돌리지 않는다
    e.end(i, HANDED, "patient")
    line = json.loads((tmp_path / "episodes.jsonl").read_text(encoding="utf-8"))
    assert line["from"] == AT and line["to"] == "patient" and line["scene"] == f"scenes/{i}.json" and e.last()["id"] == i


def test_scene_keeps_relations_and_reads_back(tmp_path):
    e = book(tmp_path, rel=lambda things: [("a", "왼쪽", "b")])
    do(e, "bottle")
    assert json.loads((tmp_path / e.last()["scene"]).read_text(encoding="utf-8"))["relations"] == [["a", "왼쪽", "b"]]
    assert e.scene(e.last()) == [{"label": "bottle", "x": 0.6}]
    for bad in ("{", "[]", '{"objects": [1]}'):
        (tmp_path / e.last()["scene"]).write_text(bad, encoding="utf-8")
        assert e.scene(e.last()) is None
    (tmp_path / e.last()["scene"]).unlink()
    assert e.scene(e.last()) is None


def test_undo_goes_back_one_by_one_from_the_newest(tmp_path):
    e = book(tmp_path)
    a, b = do(e, "bottle"), do(e, "cup")
    assert e.last()["id"] == b
    do(e, "cup", RETURNED, b)
    assert e.last()["id"] == a
    do(e, "bottle", ALREADY, a)
    assert e.last() is None
    c = do(e, "cup")                                           # 새 일을 하면 다시 쌓인다
    assert [x["id"] for x in e.stack()] == [c]


def test_failed_jobs_and_failed_undos(tmp_path):
    e = book(tmp_path)
    a = do(e, "bottle")
    for result in ("halted", "missed", "refused"):
        do(e, "cup", result)
        do(e, "bottle", result, a)                             # 되돌리다가 안 된 것은 다시 할 수 있다
    assert e.last()["id"] == a


def test_survives_a_restart_and_a_cut_line(tmp_path):
    a = do(book(tmp_path), "bottle")
    with (tmp_path / "episodes.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "x", "t": 12')
    e = book(tmp_path)
    assert e.last()["id"] == a


def test_old_ones_and_too_many_are_left_out(tmp_path):
    clock = Clock()
    e = book(tmp_path, clock, most=2)
    ids = [do(e, n) for n in ("a", "b", "c")]
    assert [x["id"] for x in e.stack()] == ids[1:]
    clock.t += 3601
    assert e.last() is None
