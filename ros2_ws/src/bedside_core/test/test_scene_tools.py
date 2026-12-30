"""장면 그래프 + 도구 호출 (llm/scene_tools.py). 진짜 GPT는 부르지 않는다."""
import json
import math
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from bedside_core.llm.fake import Intent
from bedside_core.llm.scene_tools import SceneLLM, scene_llm, to_intent
from bedside_core.memory.tables import When
from bedside_core.safety.patient import Item
from bedside_core.scene.graph import Node

CFG = {"patient_yaw": math.pi, "near": 0.15, "tie": 0.03, "on_tol": 0.02}
ITEMS = {"water": Item("water", ("물", "물통"), "drink", 234, ()), "cup": Item("cup", ("컵",), "drink", 200, ()), "tissue": Item("tissue", ("휴지",), "none", 0, ())}
WATER, CUP, CUP2 = (Node(i, label, name, (0.61, y, 0.05), (0.08, 0.08, 0.1)) for i, label, name, y in (("7", "water", "물통", -0.15), ("8", "cup", "컵", 0.0), ("9", "cup", "컵", 0.3)))


class Model:
    """calls: LLM이 부른 도구들."""
    def __init__(self, *calls, error=None):
        self.calls, self.error, self.sent, self.kw = calls, error, None, None

    def bind_tools(self, tools, **kw):
        self.tools, self.kw = tools, kw
        return self

    def invoke(self, messages):
        self.sent = messages
        if self.error:
            raise self.error
        return SimpleNamespace(tool_calls=[{"name": n, "args": a} for n, a in self.calls])


def ask(*calls, text="컵 옆에 있는 거 줘", nodes=(WATER, CUP), **kw):
    return SceneLLM(Model(*calls, **kw), CFG).interpret(text, ITEMS, nodes)


def name(o, action="hand"):
    return "by_name", {"action": action, "object": o}


def near(side, ref, wanted="none", action="hand"):
    return "next_to", {"action": action, "side": side, "reference": ref, "wanted": wanted}


def end(where, wanted="none", action="hand"):
    return "at_end", {"action": action, "end": where, "wanted": wanted}


@pytest.mark.parametrize("call, intent", [
    (name("tissue"), Intent("deliver", "tissue")), (name("cup", "closer"), Intent("closer", "cup")),
    (near("beside", "cup"), Intent("deliver", "water")), (near("left", "cup", action="closer"), Intent("closer", "water")), (near("right", "cup"), Intent("unknown")),
    (end("rightmost"), Intent("deliver", "cup")), (end("leftmost", "cup"), Intent("deliver", "cup")), (end("nearest"), Intent("choose", options=("water", "cup"))), (end("nearest", action="closer"), Intent("unknown")),
    (("ask_which", {"objects": ["water", "cup"]}), Intent("choose", options=("water", "cup"))),
    (("point", {}), Intent("that")), (("undo", {}), Intent("undo")), (("call_nurse", {}), Intent("call_nurse")), (("cancel", {}), Intent("cancel")),
    (("cannot_do", {}), Intent("unknown")), (("unclear", {}), Intent("unknown")),
])
def test_one_tool_becomes_one_intent(call, intent):
    assert ask(call) == intent


@pytest.mark.parametrize("calls", [
    [], [name("knife")], [name(["cup"])], [name("none")], [name("cup", "throw")], [("by_name", {})], [("by_name", None)], [("move_arm", {"x": 1})], [("", {})],
    [near("beside", "none")], [near("beside", "knife")], [near(["left"], "cup")], [near("beside", "cup", "knife")], [near("beside", "cup", None)], [end("middle")], [end(None)], [("at_end", {"action": "hand"})],
    [("ask_which", {"objects": "cup"})], [("ask_which", {"objects": [{}, None]})], [name("water"), name("cup")],
])
def test_a_wrong_answer_does_nothing(calls):
    assert ask(*calls) == Intent("unknown")


LOAD = {k: None for k in ("days_ago", "weekday", "month", "day", "part", "hour", "minute")} | {"name": "", "last": False}


@pytest.mark.parametrize("change, when", [
    ({}, When()), ({"days_ago": 1, "part": "저녁", "hour": 7}, When(date(2026, 12, 27), "저녁", 7)), ({"month": 12, "day": 30}, When(date(2025, 12, 30))), ({"weekday": "토"}, When(date(2026, 12, 26))),
    ({"name": "손님 올 때"}, When(name="손님 올 때")), ({"last": True}, When(last=True)), ({"month": 2, "day": 30}, When(date.min)),
])
def test_load_table(change, when):
    assert to_intent("load_table", {**LOAD, **change}, ITEMS, [], CFG, date(2026, 12, 28)) == Intent("load_table", when=when)


@pytest.mark.parametrize("change", [{"days_ago": -1}, {"days_ago": "1"}, {"days_ago": True}, {"hour": 25}, {"month": 13, "day": 1}, {"month": 3}, {"part": "언제"}, {"weekday": "일요일"}, {"name": None}])
def test_a_wrong_time_does_nothing(change):
    assert to_intent("load_table", {**LOAD, **change}, ITEMS, [], CFG) == Intent("unknown")


def test_save_table():
    assert ask(("save_table", {"name": " 손님 올 때 "})) == Intent("save_table", name="손님 올 때") and ask(("save_table", {})) == Intent("unknown")


def test_failures_are_logged_without_the_content():
    log = []
    llm = SceneLLM(Model(error=RuntimeError("401 비밀키")), CFG, log.append)
    assert llm.interpret("컵 줘", ITEMS, (CUP,)) == Intent("unknown") and log == ["LLM 실패: RuntimeError"]


def test_a_described_one_of_two_is_not_guessed():
    """로봇 서버는 이름으로만 찾는다. 두 컵 가운데 하나를 자리로 고르면 다른 컵을 집을 수 있다."""
    both = (CUP, CUP2)
    assert ask(end("rightmost", "cup"), nodes=both) == Intent("many", "cup") and ask(name("cup"), nodes=both) == Intent("deliver", "cup")


def test_what_is_sent():
    m = Model(("unclear", {}))
    SceneLLM(m, CFG).interpret("목말라", ITEMS, (WATER, CUP, Node("5", "knife", "칼", (0.5, 0, 0))))
    sent = str(m.sent)
    assert "목말라" in sent and '"ON_TABLE": ["cup", "water"]' in sent and "칼" not in sent
    assert "0.61" not in sent and "234" not in sent and "npo" not in sent
    assert m.kw == {"tool_choice": "required", "strict": True, "parallel_tool_calls": False}
    assert m.tools[0]["function"]["parameters"]["properties"]["object"]["enum"] == ["water", "cup", "tissue"]


@pytest.mark.parametrize("call, out", [(("retry", {}), ("retry", "water")), (("offer_other", {"object": "cup"}), ("other", "cup")), (("stop", {}), ("", "")),
                                       (("offer_other", {"object": "water"}), ("", "")), (("offer_other", {"object": "tissue"}), ("", "")), (("bring", {"object": "cup"}), ("", ""))])
def test_advice(call, out):
    assert SceneLLM(Model(call), CFG).advise("목말라", "water", "not_seen", ITEMS, (CUP,)) == out


def test_advice_never_sends_a_free_reason():
    m = Model(("retry", {}))
    assert SceneLLM(m, CFG).advise("물 줘", "water", "금식 중이에요", ITEMS, (CUP,)) == ("", "") and m.sent is None


def test_the_real_client_against_a_fake_server():
    """진짜 langchain-openai가 보내는 글과 받는 답. 서버만 가짜다."""
    pytest.importorskip("langchain_openai")
    got = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            call = {"id": "c1", "type": "function", "function": {"name": "next_to", "arguments": json.dumps(near("beside", "cup")[1])}}
            out = json.dumps({"id": "x", "object": "chat.completion", "created": 1, "model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                              "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [call]}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        import httpx
        llm = scene_llm("m", 5, CFG, base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="test", http_client=httpx.Client(trust_env=False))
        assert llm.interpret("컵 옆에 있는 거 줘", ITEMS, (WATER, CUP)) == Intent("deliver", "water")
    finally:
        srv.shutdown()
    r = got[0]
    assert r["temperature"] == 0
    assert r["tool_choice"] == "required" and r["parallel_tool_calls"] is False and all(t["function"]["strict"] for t in r["tools"]) and len(r["tools"]) == 12
