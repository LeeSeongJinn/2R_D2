# 2R_D2 — 침상 케어 로봇팔 (Doosan M0609)

침대에서 움직이기 어려운 환자가 말로 요청하면 물건을 가져다주고, 환자에게 해로운 요청은 거부하고 간호사를 부른다.
"저거"라고 하면 시선으로 추정해 확인한 뒤 가져온다.

## 상태
새 구조로 다시 만드는 중. 폴더 뼈대와 `bedside_interfaces`만 있고 노드는 아직 없다.

## 문서
| 문서 | 내용 |
|---|---|
| [설계](docs/superpowers/specs/2026-12-23-bedside-architecture-design.md) | 구조, 플로우차트, 안전 규칙, 미정 항목 (기준 문서) |
| [인터페이스](docs/INTERFACES.md) | 토픽, 액션, 서비스 |
| [DB](docs/DB.md) | PostgreSQL 테이블 |
| [환경 설정](docs/SETUP.md) | 빌드와 실행 |
| [병동 안내](docs/guide/ward_guide.md) | 안내 답변용 시연 문서 (지어낸 내용) |
| [CLAUDE.md](CLAUDE.md) | 작업 규칙 (안전, 코드, 작업 로그) |

## 폴더
```
ros2_ws/src/   ROS 2 패키지
backend/       FastAPI
frontend/      화면 (기술 미정)
config/        설정값
work_logs/     작업 기록
```

## 기존 코드
`leash_arm/`, `dashboard/`, `eval/`, `tools/`, `tests/`와 `docs/`의 나머지 문서는 이전 구조다. 이전이 끝날 때까지 둔다.

    python -m leash_arm.run --mock --scenario all   # 기존 모의 데모
    env -u PYTHONPATH python -m pytest -q tests     # 기존 테스트 (pytest 8 필요)
