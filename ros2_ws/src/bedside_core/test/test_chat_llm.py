import pytest

from bedside_core.llm.chat import ChatLLM
from bedside_core.llm.fake import Intent
from bedside_core.safety.patient import Item

ITEMS = {"water": Item("water", ("물", "물통"), "drink", 200, ()),
         "tissue": Item("tissue", ("휴지",), "none", 0, ())}


class Model:
    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def with_structured_output(self, schema, **kw):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.seen = messages
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def ask(reply, text="목말라"):
    return ChatLLM(Model(reply)).interpret(text, ITEMS)


def test_deliver():
    assert ask({"intent": "deliver", "item": "water"}) == Intent("deliver", "water")


@pytest.mark.parametrize("reply", [
    {"intent": "deliver", "item": "knife"}, {"intent": "deliver", "item": ""}, {"intent": "move_arm", "item": ""},
    {}, None, "water", TimeoutError(), RuntimeError("401"),
])
def test_bad_or_failed_reply_does_nothing(reply):
    assert ask(reply) == Intent("unknown")


def test_only_sentence_and_item_names_are_sent():
    m = Model({"intent": "unknown", "item": ""})
    ChatLLM(m).interpret("목말라", ITEMS)
    sent = str(m.seen)
    assert "목말라" in sent and "물통" in sent
    assert "npo" not in sent and "200" not in sent
    assert m.schema["properties"]["item"]["enum"] == ["water", "tissue", ""]
