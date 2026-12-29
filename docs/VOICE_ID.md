# 목소리 확인 사용법 (등록한 사람의 말만 받기)

음성 노드가 등록한 사람의 말만 로봇 명령으로 받는다. **보안 장치가 아니다** (녹음을 틀면 통과할 수 있다). 음성 "멈춰"는 물리 비상정지를 대신하지 않는다.
명령은 모두 **저장소 최상위**에서 실행한다.

## 어떻게 걸러지나
| 말 | 처리 |
|---|---|
| 정지·긴급·도움·간호사 | 누구 목소리든 받는다 |
| 호출어 "귀요미"만 | 누구든 받는다 (로봇이 움직이지 않는다) |
| 로봇이 물은 뒤의 짧은 승낙·거절 (4글자 이하) | 낮은 기준 0.25 |
| 그 밖의 명령 | 등록한 사람(0.38 이상)만 |

기준값은 `ros2_ws/src/bedside_voice/config/voice.yaml`의 `voice_id`. 바꾸면 이유를 주석과 `docs/RESULTS.md`에 남긴다.
**등록한 사람이면 누구든 명령할 수 있다.** 화면에서 고른 환자 한 명만 받는 기능은 아직 없다.

## 준비 (PC마다 한 번)
1. `venvs/bedside`에 `sherpa-onnx==1.13.4` (`venvs/bedside.requirements.txt`). `pip`이 없는 환경은 `uv pip install --python venvs/bedside/bin/python sherpa-onnx==1.13.4`.
2. 화자 인식 모델: MLflow `speaker-campplus` v1 (승인 전). `venvs/mlflow`가 있고 MLflow 서버에 접속되는 PC에서:
   ```bash
   MLFLOW_TRACKING_URI=http://192.168.1.5:5500 venvs/mlflow/bin/python -c "import mlflow; mlflow.artifacts.download_artifacts('models:/speaker-campplus/1', dst_path='models/speaker')"
   ```
3. 견본: 팀 MinIO에서 받거나 (아래), 직접 등록한다.
   ```bash
   tools/data_put.sh get voice_id/v1/voiceprint.npz data/voice_id
   ```

로봇 PC(`~/leash_arm`, `~/2R_D2_main`)에는 2026-12-28에 셋 다 넣었다.

## 등록·확인·삭제
조용한 곳에서, 실제로 쓸 마이크로 한다. 녹음은 저장하지 않고 숫자 견본만 남는다. 견본은 생체정보라 **본인 동의를 받고 등록하며 git에 올리지 않는다.**
```bash
env -u PYTHONPATH venvs/bedside/bin/python tools/voice_id/enroll.py --name 홍길동     # 13번 말한다. 같은 이름이면 그 사람만 다시
env -u PYTHONPATH venvs/bedside/bin/python tools/voice_id/enroll.py --list
env -u PYTHONPATH venvs/bedside/bin/python tools/voice_id/enroll.py --delete --name 홍길동
env -u PYTHONPATH venvs/bedside/bin/python tools/voice_id/score.py                  # 말할 때마다 사람별 점수. Ctrl+C로 끝
```
등록을 바꾼 뒤에는 **음성 노드를 다시 켠다.**

## 켜기
```bash
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
venvs/bedside/bin/python -m bedside_voice.voice_node
```
`ROS_DOMAIN_ID`는 터미널 설정을 따른다. 혼자 시험할 때는 `export ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`를 먼저 한다. **로봇 도메인(60)에서 manager가 켜져 있으면 말이 실제 전달로 이어진다.**

화면에 나오는 줄:
| 줄 | 뜻 |
|---|---|
| `목소리 확인 통과 (점수 …)` | 등록한 사람으로 받음 |
| `버림: 등록한 목소리가 아님` | 점수가 기준 미만 |
| `화자 확인을 쓸 수 없어 누구 목소리든 받습니다` | **검사가 꺼져 있다.** 견본·모델·패키지를 확인한다 |

## 자주 거부될 때
1. "물 줘"보다 "귀요미 물 한 잔 줘"처럼 길게 말한다. "어" 같은 한 음절은 잘 안 된다.
2. 마이크를 입에 가깝게 두고 주위 소리를 줄인다.
3. 그 PC의 마이크로 다시 등록한다.

## 알려진 한계
- 실제 사람 여러 명의 타인 통과율은 충분히 재지 않았다. 처음 쓸 때 **등록 안 한 사람**의 "귀요미 물 줘"가 버려지는지 본다.
- 두 사람의 말이 겹치면 점수가 떨어진다. 다른 사람 목소리를 지우는 모델(WeSep)은 실제 마이크에서 효과가 없어 넣지 않았다.
- 시끄러운 곳, 다른 마이크, 다른 날의 정확도는 재지 않았다.

## 측정 도구
`tools/voice_id/check.py`(모델·등록 방식 비교, `venvs/speaker` 사용), `extract_check.py`(목소리 추출 시험). 배경과 측정값: `docs/superpowers/specs/2026-12-27-speaker-only-design.md`, `work_logs/2026-12-27_1426_*`.
