# 2R_D2 — 침상 케어 로봇팔 (Doosan M0609)

침대에서 움직이기 어려운 환자가 말로 요청하면 물건을 가져다주고, 환자에게 해로운 요청은 거부하고 간호사를 부른다.
"저거"라고 하면 시선으로 추정해 확인한 뒤 가져온다.

## 상태
새 구조로 다시 만드는 중. **가짜 장비로는 "물 줘 → 확인 → 전달"과 "멈춰"·"아파" 정지가 동작한다.** 실제 로봇 연결, 진짜 LLM, DB, 시선, VLA는 아직 없다.
실행 방법은 [환경 설정](docs/SETUP.md)을 본다.

## 빠른 시작
    python3 -m venv --system-site-packages venvs/bedside
    venvs/bedside/bin/pip install -r venvs/bedside.requirements.txt
    cd ros2_ws/src/bedside_robot/handover
    env -u PYTHONPATH ../../../../venvs/bedside/bin/python -m leash_arm.run --mock --scenario all

인터페이스 빌드와 테스트는 [환경 설정](docs/SETUP.md)을 본다.

## 폴더
```
ros2_ws/src/   ROS 2 패키지
backend/       FastAPI
frontend/      화면 (기술 미정)
docs/          설계와 문서
venvs/         가상환경별 requirements (환경 폴더는 git 제외)
work_logs/     작업 기록
```

## 문서
| 문서 | 내용 |
|---|---|
| [설계](docs/superpowers/specs/2026-12-23-bedside-architecture-design.md) | 구조, 플로우차트, 안전 규칙, 미정 항목 (기준 문서) |
| [인터페이스](docs/INTERFACES.md) | 토픽, 액션, 서비스 |
| [DB](docs/DB.md) | PostgreSQL 테이블 |
| [환경 설정](docs/SETUP.md) | 가상환경, 빌드, 테스트 |
| [장비 연결](docs/HW_SETUP.md) | 로봇, 그리퍼, 카메라 (이전 코드 기준) |
| [측정 기록](docs/RESULTS.md) | 장비에서 확인한 값 |
| [잡을 물건](docs/OBJECTS.md) | 물건 네 가지의 크기와 잡는 방법 |
| [모방학습 방법](docs/IMITATION_LEARNING.md) | 시연 녹화, 학습, 지금까지의 결과 |
| [병동 안내](docs/guide/ward_guide.md) | 안내 답변용 시연 문서 (지어낸 내용) |
| [CLAUDE.md](CLAUDE.md) | 작업 규칙 (안전, 코드, 작업 로그) |

문서는 계속 고친다. 코드를 바꾸면 관련 문서도 같이 고친다.
