"""llm:=gpt로 노드를 띄워 "컵 옆에 있는 거 줘"가 가짜 팔까지 가는지 본다. OpenAI 서버만 가짜다."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import yaml

pytest.importorskip("rclpy")
pytest.importorskip("langchain_openai")
from test_mock_e2e import Stack, ROOT, config_path, prepare_mock, rclpy, shutil  # noqa: E402


class FakeGPT(HTTPServer):
    """"컵 옆"이라는 말을 도구로 바꾼다. 어느 물건인지는 manager가 찾는다."""
    def __init__(self):
        self.got = []
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.loads(r["messages"][1]["content"])
        self.server.got.append(body)
        beside = {"action": "hand", "side": "beside", "reference": "cup", "wanted": "none"}
        call = {"name": "next_to", "arguments": json.dumps(beside)} if body["환자의 말"].startswith("컵 옆") else {"name": "unclear", "arguments": "{}"}
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": call}]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_the_thing_next_to_the_cup(tmp_path, monkeypatch):
    shutil.copytree(config_path(ROOT, "mock.yaml").parent, config_path(tmp_path, "mock.yaml").parent)
    mock = config_path(tmp_path, "mock.yaml")
    d = yaml.safe_load(mock.read_text(encoding="utf-8"))
    water = next(o for o in d["mock"]["objects"] if o["label"] == "water")
    x, y, z = water["position"]
    d["mock"]["objects"] = [water, {"id": "77", "label": "cup", "position": [x, y + 0.12, z]}]
    mock.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    prepare_mock(tmp_path)
    gpt = FakeGPT()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_BASE", f"http://127.0.0.1:{gpt.server_port}/v1")
    rclpy.init()
    s = Stack(tmp_path, llm="gpt")
    try:
        assert s.wait(lambda: s.node.count_subscribers("utterance"), 30)         # langchain을 읽느라 manager가 2초쯤 늦게 켜진다. 그 전에 한 말은 사라진다
        s.spin(3.0)         # 늦게 켜진 manager를 다른 노드들도 찾을 시간. 1초일 때 말이 가끔 사라졌다 (2026-12-28, 40번쯤에 3번. 원인은 추정)
        s.say("컵 옆에 있는 거 줘")
        assert s.wait(lambda: any(p.object_id == water["id"] for p in s.prompts)), [p.question for p in s.prompts]
        assert "77" not in [p.object_id for p in s.prompts] and gpt.got[0]["ON_TABLE"] == ["cup", "water"] and str(x) not in json.dumps(gpt.got[0])
        s.say("응")
        assert s.wait(lambda: any("가져다 드렸어요" in p.question for p in s.prompts), 40), [p.question for p in s.prompts]
    finally:
        s.close()
        rclpy.shutdown()
        gpt.shutdown()
