# bedside_core

ROS를 import하지 않는 파이썬. 하위: dialog, safety, llm, store, rag. 설계: docs/superpowers/specs/2026-12-23-bedside-architecture-design.md

    dialog/emergency_words.py   "멈춰"·"아파" 판정
    dialog/fsm.py               대화 흐름
    llm/fake.py                 LLM 대신 단어 맞추기
    safety/patient.py           환자 상태에 따른 허용·거부
    safety/stop.py              정지 유지, 감시 끊김, 출발 전 검사
    store/file_store.py         카드·물건·섭취 (파일, mock용)
    store/neo4j_store.py        같은 메서드. 카드·물건은 Neo4j, 섭취는 PostgreSQL
