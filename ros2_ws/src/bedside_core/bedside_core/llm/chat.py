"""LangChain 채팅 모델(GPT)로 말 → 의도. 보내는 글과 형식은 schema.py. 실패하면 unknown → 로봇은 움직이지 않는다."""
from __future__ import annotations

from .fake import Intent
from .schema import schema, system, to_intent


class ChatLLM:
    def __init__(self, model, log=lambda message: None):
        self.model, self.log = model, log

    def interpret(self, text: str, items: dict) -> Intent:
        try:
            chain = self.model.with_structured_output(schema(items), method="json_schema", strict=True)
            return to_intent(chain.invoke([("system", system(items)), ("human", text)]), items)
        except Exception as e:                    # 키 오류, 시간 초과, 인터넷 끊김
            self.log(f"LLM 실패: {type(e).__name__}")
            return Intent("unknown")


def openai_llm(model: str, timeout_s: float, log=lambda message: None) -> ChatLLM:
    """OPENAI_API_KEY는 환경변수에서 읽는다."""
    from langchain_openai import ChatOpenAI
    return ChatLLM(ChatOpenAI(model=model, timeout=timeout_s, max_retries=0), log)
