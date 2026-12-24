# llm

manager만 부른다. 환자 카드는 보내지 않는다.
- `schema.py` 보내는 글, 답의 형식, 답 검사 (Claude와 GPT가 같이 씀)
- `claude.py` Claude (공식 SDK) / `chat.py` GPT (LangChain) / `fake.py` 인터넷 없이 규칙으로
- 실패·거절·늦음·틀린 형식은 모두 unknown → 움직이지 않고 되묻는다
