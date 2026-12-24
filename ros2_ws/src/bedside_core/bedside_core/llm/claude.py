"""Claude로 말 → 의도 (공식 anthropic SDK). 보내는 글과 형식은 schema.py. 실패·거절·늦음은 모두 unknown → 로봇은 움직이지 않고 되묻는다."""
from __future__ import annotations

import json

from .fake import Intent
from .schema import schema, system, to_intent


class ClaudeLLM:
    def __init__(self, client, model: str, log=lambda message: None):
        self.client, self.model, self.log = client, model, log

    def interpret(self, text: str, items: dict) -> Intent:
        try:
            r = self.client.messages.create(
                model=self.model, max_tokens=2048, system=system(items), messages=[{"role": "user", "content": text}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema(items)}})     # 한 문장 분류라 낮게. 환자가 기다린다
            if r.stop_reason != "end_turn":       # 거절(refusal), 길이 넘침, 형식 실패(schema_enforcement_failed)
                self.log(f"LLM 답을 쓰지 않음: {r.stop_reason}")
                return Intent("unknown")
            return to_intent(json.loads([b.text for b in r.content if b.type == "text"][-1]), items)
        except Exception as e:                    # 키 오류, 시간 초과, 인터넷 끊김, 깨진 답
            self.log(f"LLM 실패: {type(e).__name__}")
            return Intent("unknown")


def claude_llm(model: str, timeout_s: float, log=lambda message: None) -> ClaudeLLM:
    """ANTHROPIC_API_KEY는 환경변수(.env)에서 읽는다. 늦으면 다시 묻지 않는다: 환자에게 되묻는 편이 빠르다."""
    import anthropic
    return ClaudeLLM(anthropic.Anthropic(timeout=timeout_s, max_retries=0), model, log)
