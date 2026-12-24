"""화면 → 로봇 서버. 답을 못 받은 요청은 로봇이 이미 출발했을 수 있으므로 멈춤을 보낸다."""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))
from robot_link import RobotLink  # noqa: E402


@pytest.fixture
def server():
    got, slow = [], {"s": 0.0, "code": 202}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            got.append(self.path)
            code = 200
            if self.path != "/stop":
                time.sleep(slow["s"])
                code = slow["code"]
            b = json.dumps({"ok": code < 300}).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            except OSError:
                pass

        def log_message(self, *_):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield RobotLink(f"http://127.0.0.1:{s.server_port}"), got, slow
    s.shutdown()
    s.server_close()


@pytest.mark.parametrize("ask, path", ((lambda x: x.fetch("휴지"), "/fetch"), (lambda x: x.undo("7"), "/undo")))
def test_a_request_without_an_answer_is_followed_by_a_stop(server, monkeypatch, ask, path):
    link, got, slow = server
    call = link._call
    monkeypatch.setattr(link, "_call", lambda p, body=None, timeout=3.0: call(p, body, 0.3))
    assert ask(link)["accepted"] and got == [path]
    slow["code"] = 409                                       # 거부는 답이다. 멈춤을 보내지 않는다
    assert not ask(link)["accepted"] and got == [path] * 2
    slow["s"] = 1.0
    assert not ask(link)["accepted"] and got == [path] * 3 + ["/stop"]
