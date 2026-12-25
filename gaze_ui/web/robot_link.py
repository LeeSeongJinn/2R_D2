"""로봇 서버(tools/serve_robot.py)와 주고받기. 표준 라이브러리만 씁니다.

    GAZE_ROBOT_URL=http://127.0.0.1:8765 ./run_gpu.sh         # 같은 PC
    GAZE_ROBOT_URL=http://로봇PC주소:8765 GAZE_ROBOT_TOKEN=... ./run_gpu.sh   # 다른 PC
주소가 없으면 로봇 없이 선택만 기록합니다.
"""
import json
import urllib.error
import urllib.request


class RobotLink:
    def __init__(self, url="", token=""):
        self.url, self.token = (url or "").rstrip("/"), token or ""

    @property
    def enabled(self):
        return bool(self.url)

    def _call(self, path, body=None, timeout=3.0):
        """(HTTP 코드, JSON). 연결이 안 되면 (0, {"error": ...})."""
        if not self.enabled:
            return 0, {"ok": False, "error": "로봇 주소가 없어요 (GAZE_ROBOT_URL)"}
        h = {"Content-Type": "application/json"}
        if self.token:
            h["X-Robot-Token"] = self.token
        req = urllib.request.Request(self.url + path, headers=h,
                                     data=None if body is None else json.dumps(body, ensure_ascii=False).encode())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {"ok": False, "error": f"로봇 서버 응답 {e.code}"}
        except (OSError, ValueError) as e:
            return 0, {"ok": False, "error": f"로봇 서버에 연결이 안 돼요 ({type(e).__name__})"}

    def state(self):
        code, d = self._call("/state", timeout=1.5)
        d["connected"] = code == 200
        return d

    def camera(self):
        """로봇 손목 카메라의 최신 사진 (JPEG). 없으면 None."""
        if not self.enabled:
            return None
        h = {"X-Robot-Token": self.token} if self.token else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + "/camera.jpg", headers=h), timeout=1.5) as r:
                return r.read()
        except (OSError, ValueError):
            return None

    def _ask(self, path, body):
        code, d = self._call(path, body)
        d["accepted"] = code == 202
        if code == 0 and self.enabled:          # 답만 못 받았을 수 있다. 로봇이 출발했더라도 멈추게 한다
            self.stop()
        return d

    def fetch(self, item):
        return self._ask("/fetch", {"item": item})

    def undo(self, i=""):
        """마지막으로 건넨 물건을 원래 자리로 (i: 화면에 보이던 state의 undo.id)."""
        return self._ask("/undo", {"id": i})

    def stop(self):
        """멈춤은 한 번 실패하면 바로 다시 보낸다."""
        for _ in range(2):
            code, d = self._call("/stop", {}, timeout=1.5)
            if code == 200:
                return d
        return d
