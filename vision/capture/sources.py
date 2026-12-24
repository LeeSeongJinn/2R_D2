"""이 모듈은 로봇을 움직이지 않는다. 카메라 영상과 로봇 자세를 읽기만 한다.

- RosSource: 이미 켜진 realsense2_camera 노드의 토픽을 받는다 (카메라는 한 프로그램만 직접 열 수 있다)
- RealSenseSource: 노드가 없을 때 pyrealsense2로 직접 연다
- DsrPose: 두산 드라이버의 읽기 함수만 쓴다 (get_current_tool_flange_posx, get_current_posx)
ROS, pyrealsense2, 팀 코드는 실제로 열 때만 import한다. 단위 테스트는 이 함수들을 부르지 않는다.
"""
from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np


class SourceError(RuntimeError):
    pass


def stamp_s(sec: int, nanosec: int) -> float:
    return sec + nanosec * 1e-9


def pair_nearest(colors: dict, t: float, tol_s: float):
    """시각 → 컬러. 컬러·깊이 시각은 똑같지 않으므로 tol_s 안의 가장 가까운 것. 없으면 None."""
    if not colors:
        return None
    k = min(colors, key=lambda s: abs(s - t))
    return colors[k] if abs(k - t) <= tol_s else None


def ros_image(msg, channels: int, dtype) -> np.ndarray:
    """sensor_msgs/Image → numpy. 행 끝의 채우기(step)를 잘라낸다."""
    item = np.dtype(dtype).itemsize
    a = np.frombuffer(msg.data, dtype).reshape(msg.height, msg.step // item)[:, : msg.width * channels]
    return a.reshape(msg.height, msg.width, channels) if channels > 1 else a


class RosSource:
    kind = "ros"

    def __init__(self, cfg: dict):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import CameraInfo, Image

        self.c = cfg
        self._cv = threading.Condition()
        self._colors, self._pair, self._info = {}, None, None
        self._ctx = rclpy.Context()
        rclpy.init(context=self._ctx, domain_id=int(cfg["domain"]),
                   signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
        self._node = rclpy.create_node("vision_capture", context=self._ctx)
        self._node.create_subscription(Image, cfg["color"], self._on_color, qos)
        self._node.create_subscription(Image, cfg["depth"], self._on_depth, qos)
        self._node.create_subscription(CameraInfo, cfg["info"], self._on_info, qos)
        self._ex = SingleThreadedExecutor(context=self._ctx)
        self._ex.add_node(self._node)
        self._run = True
        self._th = threading.Thread(target=self._spin, daemon=True)
        self._th.start()
        try:
            self.read(float(cfg["wait_s"]))
        except SourceError:
            self.close()
            raise

    def _spin(self):
        while self._run:
            self._ex.spin_once(timeout_sec=0.1)

    def _on_info(self, m):
        self._info = {"K": np.asarray(m.k, float).reshape(3, 3), "dist": [float(v) for v in m.d],
                      "model": m.distortion_model, "frame_id": m.header.frame_id}

    def _on_color(self, m):
        if m.encoding not in ("rgb8", "bgr8"):
            return
        a = ros_image(m, 3, np.uint8)
        self._colors[stamp_s(m.header.stamp.sec, m.header.stamp.nanosec)] = (
            a[:, :, ::-1].copy() if m.encoding == "rgb8" else a.copy())
        while len(self._colors) > 10:
            self._colors.pop(next(iter(self._colors)))

    def _on_depth(self, m):
        if m.encoding not in ("16UC1", "mono16"):
            return
        t = stamp_s(m.header.stamp.sec, m.header.stamp.nanosec)
        c = pair_nearest(self._colors, t, float(self.c["sync_s"]))
        if c is None or c.shape[:2] != (m.height, m.width):
            return
        with self._cv:
            self._pair = (c, ros_image(m, 1, np.uint16).copy(), t)
            self._cv.notify_all()

    def read(self, timeout: float = 2.0):
        """(컬러 BGR uint8, 정렬된 깊이 uint16 원본 단위). 새 짝이 올 때까지 기다린다."""
        end = time.monotonic() + timeout
        with self._cv:
            while self._pair is None or self._info is None:
                left = end - time.monotonic()
                if left <= 0:
                    raise SourceError(f"도메인 {self.c['domain']}의 카메라 노드에서 컬러·깊이 짝이 오지 않음")
                self._cv.wait(left)
            pair, self._pair = self._pair, None
        return pair[0], pair[1]

    def camera(self) -> dict:
        i = self._info
        return {"source": "ros", "K": i["K"], "dist": i["dist"], "dist_model": i["model"],
                "depth_scale_m": float(self.c["depth_scale_m"]), "frame_id": i["frame_id"],
                "topics": {k: self.c[k] for k in ("color", "depth", "info")}, "ros_domain": int(self.c["domain"])}

    def close(self):
        self._run = False
        self._th.join(1.0)
        self._node.destroy_node()
        self._ctx.try_shutdown()


class RealSenseSource:
    kind = "realsense"

    def __init__(self, cfg: dict):
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise SourceError("pyrealsense2가 없음 (로봇 PC의 팀 환경에서 실행)") from e
        self.pipe = rs.pipeline()
        conf = rs.config()
        w, h, fps = int(cfg["width"]), int(cfg["height"]), int(cfg["fps"])
        conf.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        conf.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        try:
            prof = self.pipe.start(conf)
        except RuntimeError as e:
            raise SourceError(f"카메라를 열 수 없음 (다른 프로그램이 쓰는 중일 수 있음): {e}") from e
        self.align = rs.align(rs.stream.color)
        dev = prof.get_device()
        ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        di = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        info = rs.camera_info
        self._cam = {
            "source": "realsense",
            "K": np.array([[ci.fx, 0, ci.ppx], [0, ci.fy, ci.ppy], [0, 0, 1]], float),
            "dist": [float(v) for v in ci.coeffs], "dist_model": str(ci.model),
            "depth_scale_m": float(dev.first_depth_sensor().get_depth_scale()),
            "depth_sensor_K": [[di.fx, 0, di.ppx], [0, di.fy, di.ppy], [0, 0, 1]],
            "device": {k: dev.get_info(getattr(info, k)) for k in ("name", "serial_number", "firmware_version")
                       if dev.supports(getattr(info, k))},
            "fps": fps,
        }
        for _ in range(int(cfg["warmup"])):
            self.pipe.wait_for_frames()

    def read(self, timeout: float = 2.0):
        fr = self.align.process(self.pipe.wait_for_frames(int(timeout * 1000)))
        cf, df = fr.get_color_frame(), fr.get_depth_frame()
        if not cf or not df:
            raise SourceError("카메라 프레임 없음")
        return np.asanyarray(cf.get_data()).copy(), np.asanyarray(df.get_data()).copy()

    def camera(self) -> dict:
        return dict(self._cam)

    def close(self):
        self.pipe.stop()


def open_source(cap: dict, kind: str):
    """auto: 켜진 카메라 노드를 먼저, 안 되면 직접. 고른 쪽과 실패 이유를 돌려준다."""
    if kind not in ("auto", "ros", "realsense"):
        raise ValueError(f"source는 auto | ros | realsense: {kind}")
    notes = []
    if kind in ("auto", "ros"):
        try:
            return RosSource(cap["ros"]), notes
        except (SourceError, ImportError) as e:
            if kind == "ros":
                raise SourceError(str(e)) from e
            notes.append(f"ROS 노드 없음 → 직접 연다 ({e})")
    return RealSenseSource(cap["realsense"]), notes


class DsrPose:
    """두산 드라이버에서 플랜지·TCP 자세를 읽는다. 읽기 서비스 두 개만 만든다 (이동·정지·출력 서비스는 없다).
    도메인은 환경 변수 ROS_DOMAIN_ID(로봇은 60)를 따른다."""

    def __init__(self, robot_ns: str = "dsr01", timeout_s: float = 5.0):
        try:
            import rclpy
            from dsr_msgs2.srv import GetCurrentPosx, GetCurrentToolFlangePosx
        except ImportError as e:
            raise SourceError(f"ROS 2와 doosan-robot2 작업 공간을 source해야 해요: {e}") from e
        self._rclpy, self._timeout = rclpy, timeout_s
        self._ctx = rclpy.Context()
        rclpy.init(context=self._ctx)
        self._node = rclpy.create_node("vision_capture_pose", context=self._ctx)
        self._ex = rclpy.executors.SingleThreadedExecutor(context=self._ctx)
        self._ex.add_node(self._node)
        base = f"/{robot_ns}/dsr_controller2/aux_control/"
        self._flange = self._node.create_client(GetCurrentToolFlangePosx, base + "get_current_tool_flange_posx")
        self._posx = self._node.create_client(GetCurrentPosx, base + "get_current_posx")
        for cli in (self._flange, self._posx):
            if not cli.wait_for_service(timeout_sec=timeout_s):
                name = cli.srv_name
                self.close()
                raise SourceError(f"로봇 서비스가 없어요 (드라이버와 ROS_DOMAIN_ID 확인): {name}")

    def _call(self, cli, **fields):
        req = cli.srv_type.Request()
        for k, v in fields.items():
            setattr(req, k, v)
        fut = cli.call_async(req)
        self._ex.spin_until_future_complete(fut, timeout_sec=self._timeout)
        if not fut.done() or not fut.result().success:
            raise SourceError(f"자세를 읽지 못함: {cli.srv_name}")
        return fut.result()

    def read(self) -> dict:
        flange = self._call(self._flange).pos
        tcp = self._call(self._posx, ref=0).task_pos_info[0].data
        return {"flange_posx": [float(v) for v in flange[:6]],
                "tcp_posx": [float(v) for v in tcp[:6]],
                "unit": "mm, deg (ZYZ)"}

    def close(self):
        self._ex.shutdown()
        self._node.destroy_node()
        self._rclpy.shutdown(context=self._ctx)


def parse_posx(text: Optional[str]) -> Optional[list]:
    """"x,y,z,a,b,c" → 6개 실수. 손으로 펜던트 값을 옮겨 적을 때."""
    if text is None:
        return None
    v = [float(s) for s in text.replace(" ", "").split(",") if s]
    if len(v) != 6:
        raise ValueError("posx는 x,y,z,a,b,c 6개")
    return v
