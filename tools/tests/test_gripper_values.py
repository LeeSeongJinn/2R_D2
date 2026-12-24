"""그리퍼 폭 내보내기: 읽기만 하는지, 읽지 못하면 값을 내지 않는지. ROS와 그리퍼 없이 돈다."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/robot"), str(ROOT / "ros2_ws/src/bedside_robot")]
import gripper_values as gv  # noqa: E402

from bedside_robot.rg2 import Rg2  # noqa: E402

G = {"ip": "x", "port": 502, "unit": 65}


class ReadOnly:
    """쓰기를 부르면 시험이 실패하는 가짜 그리퍼."""
    def __init__(self, raw=1006, error=False):
        self.raw, self.error, self.closed = raw, error, False

    def read_holding_registers(self, reg, count=1, slave=0):
        return SimpleNamespace(isError=lambda: self.error, registers=[self.raw])

    def write_register(self, *a, **k):
        raise AssertionError("그리퍼에 쓰면 안 된다")

    def close(self):
        self.closed = True


def test_width_is_read_in_metres_without_writing():
    r = gv.Reader(lambda: Rg2(G, ReadOnly(1006)))
    assert abs(r.width() - 0.1006) < 1e-9


def test_a_failed_read_gives_nothing_and_connects_again():
    bad, good = ReadOnly(error=True), ReadOnly(500)
    clients = iter([bad, good])
    r = gv.Reader(lambda: Rg2(G, next(clients)))
    assert r.width() is None and bad.closed          # 예전 값을 다시 내지 않는다
    assert abs(r.width() - 0.05) < 1e-9


def test_a_missing_gripper_gives_nothing():
    def fail():
        raise OSError("no route")
    assert gv.Reader(fail).width() is None
