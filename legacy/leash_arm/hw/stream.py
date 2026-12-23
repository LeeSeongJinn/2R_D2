"""로봇 값을 끊김 없이 받아 적는다. 로봇을 움직이지 않는다 (토픽 구독과 읽기 서비스 3개만).

이동 함수와 다른 노드·스레드라서, 그리퍼를 여닫거나 다른 명령을 기다리는 동안에도 값이 비지 않는다.
확인함: 2026-12-23, joint_states 100Hz(도착까지 0.2ms, get_current_posj와 차이 0도), 읽기 서비스 한 번에 0.3ms.
시각은 모두 time.monotonic() 기준 초.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

import numpy as np

JOINTS = [f"joint_{i}" for i in range(1, 7)]
READS = {"force": ("get_tool_force", "GetToolForce", "tool_force"),
         "joint_torque": ("get_joint_torque", "GetJointTorque", "jts"),
         "ext_torque": ("get_external_torque", "GetExternalTorque", "ext_torque")}


def to_mono(epoch_s: float) -> float:
    """유닉스 시각(ROS 헤더, 카메라) → 이 프로그램의 단조 시계."""
    return time.monotonic() - (time.time() - epoch_s)


class RobotStream:
    def __init__(self, ns: str = "dsr01", hz: float = 30.0, keep_s: float = 300.0, wait_s: float = 5.0):
        import dsr_msgs2.srv as srv
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import JointState
        self.joints, self.forces = deque(maxlen=int(keep_s * 100)), deque(maxlen=int(keep_s * hz))
        self._lock, self._busy, self._run = threading.Lock(), None, True
        self._ctx = rclpy.Context()
        rclpy.init(context=self._ctx, signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
        self._node = rclpy.create_node("leash_vla_stream", context=self._ctx)
        self._node.create_subscription(JointState, f"/{ns}/joint_states", self._joint, 100)
        self._cli = {k: (self._node.create_client(getattr(srv, t), f"/{ns}/dsr_controller2/aux_control/{f}"), getattr(srv, t), a)
                     for k, (f, t, a) in READS.items()}
        self._node.create_timer(1.0 / hz, self._ask)
        self._ex = SingleThreadedExecutor(context=self._ctx)
        self._ex.add_node(self._node)
        self._th = threading.Thread(target=self._spin, daemon=True)
        self._th.start()
        t0 = time.monotonic()
        while not (self.joints and self.forces):
            if time.monotonic() - t0 > wait_s:
                self.close()
                raise RuntimeError("로봇 값(joint_states, 힘)이 오지 않습니다. 드라이버와 ROS 도메인을 확인하세요")
            time.sleep(0.02)

    def _spin(self) -> None:
        while self._run:
            self._ex.spin_once(timeout_sec=0.1)

    def _joint(self, m) -> None:
        t = to_mono(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        p = dict(zip(m.name, m.position, strict=False))
        q = [float(np.degrees(p[j])) for j in JOINTS]
        with self._lock:
            self.joints.append((t, q))

    def _ask(self) -> None:
        """힘과 토크를 한 번 묻는다. 앞의 답이 아직이면 건너뛴다 (드라이버에 요청을 쌓지 않는다)."""
        now = time.monotonic()
        if self._busy is not None and now - self._busy["t"] < 0.5:
            return
        one = self._busy = {"t": now}
        for k, (cli, typ, attr) in self._cli.items():
            cli.call_async(typ.Request()).add_done_callback(lambda f, k=k, a=attr: self._got(one, k, f, a))

    def _got(self, one, k, fut, attr) -> None:
        r = fut.result()
        if r is None or not r.success:
            one["bad"] = True
        else:
            one[k] = [float(v) for v in getattr(r, attr)]
        if all(x in one for x in READS):
            with self._lock:
                self.forces.append(((one["t"] + time.monotonic()) / 2, {x: one[x] for x in READS}))
        if (all(x in one for x in READS) or "bad" in one) and self._busy is one:
            self._busy = None

    def between(self, t0: float, t1: float, wait_s: float = 0.5) -> tuple:
        """[t0, t1]과 앞뒤 한 칸씩의 (관절, 힘). t1 뒤의 값이 올 때까지 잠깐 기다린다."""
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            with self._lock:
                if self.joints and self.forces and min(self.joints[-1][0], self.forces[-1][0]) > t1:
                    break
            time.sleep(0.01)
        with self._lock:
            return tuple([r for r in d if t0 - 0.2 <= r[0] <= t1 + 0.2] for d in (self.joints, self.forces))

    def close(self) -> None:
        self._run = False
        self._th.join(1.0)
        self._node.destroy_node()
        self._ctx.try_shutdown()


def at(t: float, ts: np.ndarray, vs: np.ndarray, max_gap: float) -> Optional[np.ndarray]:
    """시각 t의 값 (앞뒤 두 값 사이를 비율대로). 앞뒤 값이 max_gap보다 벌어져 있거나 범위 밖이면 None."""
    i = int(np.searchsorted(ts, t))
    if i < len(ts) and ts[i] == t:
        return vs[i]
    if i == 0 or i == len(ts) or ts[i] - ts[i - 1] > max_gap:
        return None
    r = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
    return vs[i - 1] + r * (vs[i] - vs[i - 1])
