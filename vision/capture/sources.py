"""이 모듈은 로봇을 움직이지 않는다. 카메라 영상과 로봇 자세를 읽기만 한다.

- RosSource: 이미 켜진 realsense2_camera 노드의 토픽을 받는다 (카메라는 한 프로그램만 직접 열 수 있다)
- NetSource: 다른 PC가 유선망으로 보내는 압축 토픽을 받는다 (tools/robot/camera_topic.sh)
- RealSenseSource: 노드가 없을 때 pyrealsense2로 직접 연다
- DsrPose: 두산 드라이버의 읽기 함수만 쓴다 (get_current_tool_flange_posx, get_current_posx)
- ViewPose: 관절 값 토픽만 받아 촬영 자세인지 본다. 서비스는 부르지 않는다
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


def decode_color(data) -> np.ndarray:
    """CompressedImage의 JPEG/PNG → BGR uint8."""
    import cv2
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError("컬러 압축을 풀 수 없음")
    return a


def decode_depth(data, fmt: str) -> np.ndarray:
    """compressedDepth(16UC1, PNG) → uint16 원본 값. 앞 12바이트는 image_transport의 머리말이다. PNG라서 값이 그대로다."""
    import cv2
    if not fmt.startswith("16UC1") or "compressedDepth" not in fmt or "rvl" in fmt:
        raise ValueError(f"16UC1 PNG 깊이가 아님: {fmt}")
    a = cv2.imdecode(np.frombuffer(data, np.uint8)[12:], cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint16 or a.ndim != 2:
        raise ValueError("깊이 압축을 풀 수 없음")
    return a


class RosSource:
    kind = "ros"

    def __init__(self, cfg: dict):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor

        self.c = cfg
        self._cv = threading.Condition()
        self._colors, self._pair, self._info, self._wait = {}, None, None, None
        self._ctx = rclpy.Context()
        rclpy.init(context=self._ctx, domain_id=int(cfg["domain"]),
                   signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
        self._node = rclpy.create_node("vision_capture", context=self._ctx)
        self._subscribe(cfg)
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

    def _subscribe(self, cfg):
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import CameraInfo, Image
        self._node.create_subscription(Image, cfg["color"], self._on_color, qos)
        self._node.create_subscription(Image, cfg["depth"], self._on_depth, qos)
        self._node.create_subscription(CameraInfo, cfg["info"], self._on_info, qos)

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
        self._add_color(m, a[:, :, ::-1].copy() if m.encoding == "rgb8" else a.copy())

    def _add_color(self, m, color):
        self._colors[stamp_s(m.header.stamp.sec, m.header.stamp.nanosec)] = color
        while len(self._colors) > 10:
            self._colors.pop(next(iter(self._colors)))
        if self._wait is not None:      # 깊이가 먼저 와서 짝을 못 찾은 것
            self._match(*self._wait)

    def _on_depth(self, m):
        if m.encoding not in ("16UC1", "mono16"):
            return
        self._add_depth(m, ros_image(m, 1, np.uint16).copy())

    def _add_depth(self, m, depth):
        self._match(depth, stamp_s(m.header.stamp.sec, m.header.stamp.nanosec))

    def _match(self, depth, t):
        """컬러와 깊이는 어느 쪽이 먼저 올지 모른다 (2026-12-24 유선망에서 깊이가 약 7ms 먼저 옴)."""
        c = pair_nearest(self._colors, t, float(self.c["sync_s"]))
        if c is None or c.shape[:2] != depth.shape:
            self._wait = (depth, t)
            return
        self._wait = None
        with self._cv:
            self._pair = (c, depth, t)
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
        return {"source": self.kind, "K": i["K"], "dist": i["dist"], "dist_model": i["model"],
                "depth_scale_m": float(self.c["depth_scale_m"]), "frame_id": i["frame_id"],
                "topics": {k: self.c[k] for k in ("color", "depth", "info")}, "ros_domain": int(self.c["domain"])}

    def close(self):
        self._run = False
        self._th.join(1.0)
        self._node.destroy_node()
        self._ctx.try_shutdown()


class NetSource(RosSource):
    """다른 PC가 보내는 압축 토픽. 원본 토픽은 구독하지 않는다: 약 245Mbps라 100Mbps 유선에서 거의 안 오고,
    로봇 제어기도 같은 망을 쓴다 (2026-12-24 확인).

    컬러와 깊이를 같이 받지 않는다. 평소에는 컬러만 받고 burst()에서만 깊이로 바꾼다.
    2026-12-26 확인: 따로 받으면 둘 다 초당 30장, 같이 받으면 0.5초 뒤 둘 다 끊김 (조각의 7~10%가 빠짐)."""
    kind = "net"

    def _subscribe(self, cfg):
        if not (cfg["color"].endswith("/compressed") and cfg["depth"].endswith("/compressedDepth")):
            raise SourceError("net은 압축 토픽만 받는다 (/compressed, /compressedDepth)")
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import CameraInfo
        self._color, self._depths, self._sub, self._todo = None, [], None, None
        self._node.create_subscription(CameraInfo, cfg["info"], self._on_info, qos)
        self._listen("color")

    def _listen(self, what: str):
        """컬러나 깊이 하나만 구독한다. 구독을 바꾸는 것은 받는 스레드에서만 한다."""
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import CompressedImage
        if self._sub is not None:
            self._node.destroy_subscription(self._sub)
        with self._cv:
            self._color, self._depths = None, []
        self._sub = self._node.create_subscription(CompressedImage, self.c[what],
                                                   self._on_jpeg if what == "color" else self._on_png, qos)

    def _spin(self):
        while self._run:
            what, self._todo = self._todo, None
            if what:
                self._listen(what)
            self._ex.spin_once(timeout_sec=0.05)

    def _on_jpeg(self, m):
        try:
            a = decode_color(m.data)
        except ValueError:
            return                      # 깨진 한 장은 버린다. 계속 안 오면 read()가 알린다
        with self._cv:
            self._color = a
            self._cv.notify_all()

    def _on_png(self, m):
        try:
            a = decode_depth(m.data, m.format)
        except ValueError:
            return
        with self._cv:
            self._depths.append(a)
            self._cv.notify_all()

    def _until(self, ready, timeout: float, what: str):
        with self._cv:
            if not self._cv.wait_for(ready, timeout):
                raise SourceError(f"도메인 {self.c['domain']}의 카메라에서 {what} 영상이 오지 않음")

    def read(self, timeout: float = 2.0):
        """(새 컬러, 빈 깊이). 깊이는 burst()로만 받는다."""
        self._until(lambda: self._color is not None and self._info is not None, timeout, "컬러")
        with self._cv:
            color, self._color = self._color, None
        return color, np.zeros(color.shape[:2], np.uint16)

    def burst(self, discard: int, n: int, timeout: float = 5.0) -> list:
        """멈춘 장면에서 깊이 n장을 받고 다시 컬러 한 장을 받는다: [(컬러, 깊이)] n개. 컬러는 깊이를 받은 뒤의 것이라
        그 사이 움직였는지는 부르는 쪽이 컬러로 확인한다 (AutoSession의 still)."""
        self._depths = []
        self._todo = "depth"
        try:
            self._until(lambda: len(self._depths) >= discard + n, timeout, "깊이")
            depths = self._depths[discard:discard + n]
        finally:
            self._color = None
            self._todo = "color"
        self._until(lambda: self._todo is None and self._color is not None, timeout, "컬러")
        color, _ = self.read(timeout)
        return [(color, d) for d in depths]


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
    if kind not in ("auto", "ros", "net", "realsense"):
        raise ValueError(f"source는 auto | ros | net | realsense: {kind}")
    notes = []
    if kind == "net":
        try:
            return NetSource(cap["net"]), notes
        except ImportError as e:
            raise SourceError(f"먼저 source tools/robot/camera_env.sh: {e}") from e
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


def check_view(names, rad, view_j, tol_deg: float) -> list:
    """관절 값(rad)이 촬영 자세인지. 맞으면 도로 돌려주고 아니면 SourceError."""
    got = dict(zip(names, np.degrees(np.asarray(rad, float))))
    try:
        j = [float(got[f"joint_{i}"]) for i in range(1, 7)]
    except KeyError as e:
        raise SourceError(f"관절 값에 {e}가 없음") from e
    off = float(np.abs(np.subtract(j, view_j)).max())
    if not off <= tol_deg:              # NaN도 거부
        raise SourceError(f"로봇이 촬영 자세가 아님 (관절 차이 최대 {off:.1f}도). 다른 사람이 쓰는 중이면 손을 넣지 말 것")
    return [round(v, 3) for v in j]


class ViewPose:
    """관절 값 토픽을 받기만 한다. 촬영 자세가 아니거나 값이 끊기면 SourceError라서 그 사진은 저장되지 않는다."""

    def __init__(self, cfg: dict, domain: int):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import JointState
        self.c, self._last = cfg, None
        self._ctx = rclpy.Context()
        rclpy.init(context=self._ctx, domain_id=domain, signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
        self._node = rclpy.create_node("vision_capture_view", context=self._ctx)
        self._node.create_subscription(JointState, cfg["topic"], self._got, qos)
        self._ex = SingleThreadedExecutor(context=self._ctx)
        self._ex.add_node(self._node)
        self._run = True
        self._th = threading.Thread(target=self._spin, daemon=True)
        self._th.start()

    def _spin(self):
        while self._run:
            self._ex.spin_once(timeout_sec=0.1)

    def _got(self, m):
        self._last = (time.monotonic(), list(m.name), list(m.position))

    def read(self) -> dict:
        end = time.monotonic() + float(self.c["wait_s"])
        while self._last is None and time.monotonic() < end:
            time.sleep(0.02)
        last = self._last
        if last is None or time.monotonic() - last[0] > float(self.c["fresh_s"]):
            raise SourceError(f"로봇 관절 값이 오지 않음 ({self.c['topic']}). 로봇 PC의 드라이버가 켜져 있는지 확인")
        j = check_view(last[1], last[2], self.c["view_j"], float(self.c["tol_deg"]))
        return {"flange_posx": list(self.c["flange_posx"]), "tcp_posx": None, "unit": "mm, deg (ZYZ)",
                "source": "view", "joints_deg": j}

    def close(self):
        self._run = False
        self._th.join(1.0)
        self._ex.shutdown()
        self._node.destroy_node()
        self._ctx.try_shutdown()


def parse_posx(text: Optional[str]) -> Optional[list]:
    """"x,y,z,a,b,c" → 6개 실수. 손으로 펜던트 값을 옮겨 적을 때."""
    if text is None:
        return None
    v = [float(s) for s in text.replace(" ", "").split(",") if s]
    if len(v) != 6:
        raise ValueError("posx는 x,y,z,a,b,c 6개")
    return v
