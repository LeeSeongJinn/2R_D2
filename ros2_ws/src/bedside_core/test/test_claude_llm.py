"""Claude 연결. 가짜 클라이언트라 인터넷과 키를 쓰지 않는다. 진짜 호출은 확인하지 못했다."""
import json
from types import SimpleNamespace as NS

import pytest

from bedside_core.llm.claude import ClaudeLLM
from bedside_core.llm.fake import Intent
from bedside_core.safety.patient import Item

ITEMS = {"water": Item("water", ("물", "물통"), "drink", 200, ("우유",)), "tissue": Item("tissue", ("휴지",), "none", 0, ())}


class Client:
    def __init__(self, reply, stop="end_turn"):
        self.reply, self.stop, self.sent, self.messages = reply, stop, None, self

    def create(self, **kw):
        self.sent = kw
        if isinstance(self.reply, Exception):
            raise self.reply
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return NS(stop_reason=self.stop, content=[NS(type="thinking", thinking=""), NS(type="text", text=text)])


def ask(reply, stop="end_turn"):
    return ClaudeLLM(Client(reply, stop), "m").interpret("목말라", ITEMS)


@pytest.mark.parametrize("reply,want", [
    ({"intent": "deliver", "item": "water", "options": []}, Intent("deliver", "water")),
    ({"intent": "choose", "item": "", "options": ["water", "tissue", "water"]}, Intent("choose", options=("water", "tissue"))),
    ({"intent": "choose", "item": "", "options": ["water", ""]}, Intent("deliver", "water")),
    ({"intent": "that", "item": "", "options": []}, Intent("that")), ({"intent": "undo", "item": "water", "options": []}, Intent("undo"))])
def test_replies(reply, want):
    assert ask(reply) == want


@pytest.mark.parametrize("reply", [{"intent": "deliver", "item": "knife", "options": []}, {"intent": "choose", "item": "", "options": ["knife"]},
                                   {"intent": "move_arm"}, {}, [], "water", "{", TimeoutError(), RuntimeError("401")])
def test_bad_or_failed_reply_does_nothing(reply):
    assert ask(reply) == Intent("unknown")


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_unfinished_reply_is_thrown_away(stop):
    assert ask({"intent": "deliver", "item": "water", "options": []}, stop) == Intent("unknown")


def test_only_the_sentence_and_item_names_are_sent():
    c = Client({"intent": "unknown", "item": "", "options": []})
    ClaudeLLM(c, "m").interpret("목말라", ITEMS)
    sent = str(c.sent)
    assert "목말라" in sent and "물통" in sent and "우유" not in sent and "200" not in sent


def test_the_real_sdk_accepts_the_request():
    """설치된 anthropic이 이 인자를 받고, 서버에 보낼 본문이 맞게 만들어지는지. 요청은 가짜 전송기에서 끝난다."""
    anthropic = pytest.importorskip("anthropic")
    import httpx2 as http
    got = []

    def reply(request):
        got.append(json.loads(request.content))
        return http.Response(200, json={"id": "msg_1", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn", "stop_sequence": None,
                                        "content": [{"type": "text", "text": '{"intent": "deliver", "item": "water", "options": []}'}],
                                        "usage": {"input_tokens": 1, "output_tokens": 1}})
    client = anthropic.Anthropic(api_key="test", max_retries=0, http_client=http.Client(transport=http.MockTransport(reply)))
    assert ClaudeLLM(client, "claude-opus-5-6").interpret("목말라", ITEMS) == Intent("deliver", "water")
    assert got[0]["output_config"]["format"]["type"] == "json_schema" and got[0]["output_config"]["effort"] == "low"
