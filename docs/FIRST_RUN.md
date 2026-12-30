# 실물 첫 확인 순서 (새 구조)

모의로만 확인한 기능을 실제 장비에서 처음 돌릴 때의 순서다. **위에서부터 하나씩 하고, 통과하지 못하면 다음으로 가지 않는다.**
준비와 자세한 설명은 [SETUP.md](SETUP.md), 펜던트 안전 설정은 [HW_SETUP.md](HW_SETUP.md) 1장. 잰 값은 config와 [RESULTS.md](RESULTS.md)에 적는다.

- ⚠ 표시는 **로봇이 움직인다.** 사람이 비상정지에 손을 올리고 직접 실행한다. 처음에는 팔이 닿는 곳에 아무도 없어야 한다.
- 예상과 다르게 움직이면 바로 비상정지. 원인을 알기 전에는 다시 움직이지 않는다.
- 명령은 저장소 최상위에서, ROS와 `ros2_ws/install/setup.bash`를 source한 터미널에서 실행한다. `python`은 `venvs/bedside/bin/python`이다.
- 인터페이스가 바뀌었으므로 먼저 `cd ros2_ws && colcon build`.
- 패키지도 늘었으므로 `venvs/bedside/bin/pip install -r venvs/bedside.requirements.txt`를 다시 한다 (그리퍼용 pymodbus가 없으면 `fetch_server.py --real`이 그리퍼에 연결하지 못한다).

## A. 로봇 없이

### 1. 목소리와 가짜 로봇
터미널 네 개. 마이크와 스피커만 진짜다. 앞의 두 줄은 1, 3, 4번 터미널에 모두 친다 (모의 도메인).

```bash
export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
venvs/bedside/bin/python tools/act/fetch_server.py                        # 1
ros2 launch bedside_bringup mock.launch.py arm:=fetch llm:=claude         # 2
ros2 run bedside_bringup fake_inputs --ros-args -p voice_alive:=false     # 3
venvs/bedside/bin/python -m bedside_voice.voice_node                      # 4
```

| 해 볼 것 | 통과 | 안 되면 (`voice.yaml`) |
|---|---|---|
| 환자 자리에서 "로봇아, 물통 줘", "응" 10번 | 9번 이상 | 화면에 찍힌 글을 보고 `wake.names`에 더한다 |
| 가는 동안 "멈춰" 20번 (보통 10, 작은 소리 10) | **20번 모두** 정지 | `stt.silence_rms`, 마이크를 가까이 |
| TV를 켜고 가는 동안 "멈춰" 10번 | 모두 정지, 2초 안 | 화면의 "변환 …초"가 1초보다 길면 더 빠른 `stt.model` |
| "아파", "숨차", "살려 줘" 각 5번 | 모두 간호사 호출 | `emergency_words.py` |
| 마이크를 음소거 | 3초 안에 로봇이 "정지" | `mic.floor`를 올린다 |
| 부르지 않고 10분 동안 대화 | 로봇이 출발하지 않음 | `stt.command_rms`, `wake.answer_s` |

### 2. 환자 카드
`tools/patient_card.py`로 `--npo yes`를 적는다 → "물통 줘"가 거부되는지, 가져오는 동안 `--npo yes`로 바꾸면 서는지 본다 ([SETUP.md](SETUP.md) "환자 카드").

### 3. 시선
"저거 줘"를 물건마다 5번씩. 되묻는 물건이 맞는지, "아니"에 다음 물건을 묻는지 본다. 책상 자리(`desk_to_robot.py`)는 카메라 토픽이 있어야 잰다.

## B. 로봇을 켜고, 움직이지 않는 것

### 4. 재기
```bash
venvs/bedside/bin/python tools/probe/desk_to_robot.py                      # 책상 자리
venvs/human/bin/python tools/probe/fixed_camera.py --camera 2 --lens       # 고정 카메라. 거리를 줄자와 비교한다
venvs/bedside/bin/python -m bedside_bringup.ready                          # 남은 것
```
**벽부터 잰다.** 2026-12-24 19:19에 병을 잡으러 가다 부딪혔다(46N, 멈춘 뒤 118N). 부딪힌 곳은 로봇의 왼쪽(탁자 앞에서 로봇을 볼 때 오른쪽)이다 (사용자, 2026-12-25). 카메라는 책상만 보므로 로봇은 벽을 스스로 알 수 없고, 적어 준 벽만 피한다.
```bash
venvs/bedside/bin/python tools/act/sweep.py       # 물건마다 팔·손목·카메라가 지나는 넓이 (움직이지 않음)
```
로봇 바닥 가운데에서 벽까지를 자로 재어 이 넓이보다 가까우면 `common.yaml`의 `forbidden_boxes`에 적는다. 적은 뒤에는 벽에 닿는 길로 가지 않고, 길이 없으면 이유를 말하고 출발하지 않는다. 옆 물건이나 벽에 막혀 돌아갈 때는 이 넓이 밖으로도 지나간다. 그러니 로봇에서 1m 안의 벽·모니터·침대 난간은 넓이와 상관없이 모두 적는다.

**부딪혀 멈추면** 로봇은 그 자리에 선다. 비상정지 옆에서 닿은 것을 확인하고 터미널의 물음에 답하면 온 길을 거꾸로 돌아온다. "부딪힌 것이 아직 그 자리에 있나요?"에 예라고 하면 다음 일에서 그 자리를 피하고, 피할 길이 없으면 출발하지 않는다. 저절로 다시 하지는 않는다. 펜던트에 충돌 알림이 뜬 채라면 먼저 펜던트에서 푼다.
병이나 컵을 건네러 갈 때 손목이 로봇의 **오른쪽(탁자 앞에서 볼 때 왼쪽)으로 76cm까지**, 탁자 끝에서 37cm 밖까지 나간다. 높이는 탁자 위 14cm다 (물리 시뮬, 2026-12-25).

RG2를 다 벌렸을 때와 병을 잡았을 때, 손목에서 손끝까지의 길이 차이를 자로 잰다. `side.yaml`의 `side.back`(10mm)은 이 차이를 약 7mm로 계산해 정한 값이다.

`common.yaml`의 `workspace`, `forbidden_boxes`(벽, 침대, 줄, 기기), `motion.vel`, 머리·몸 크기를 재어 적는다.

### 5. 물건마다 자리 재기와 길 검사
```bash
venvs/bedside/bin/python tools/act/record_pick.py --thing bottle --check   # cup, charger도
```
놓는 자리 (로봇 중심에서의 거리 / 좌우): 병 44~80cm / 34cm, 컵 40~86cm / 34cm, 충전기 34~64cm / 34cm. 처음에는 로봇 앞 55cm 가운데에서 시작해 끝으로 넓혀 간다. 로봇 앞 50cm보다 가까우면 옮기거나 돌려 달라고 할 때가 있다.
좌우 끝에 놓으면 출발하기 전에 로봇이 제자리에서 왼쪽(20도), 오른쪽(15도)으로 돌아본다. 물건을 찾는 것이라 정상이다.
옆에서 잡으러 내려가는 동안 "예상보다 빨리 움직여요"로 멈추면 그 로그(구간별 속도)를 남긴다. 실물이 길에 시간을 어떻게 나누는지는 아직 모른다.
자로 잰 자리와 1cm 안으로 맞아야 한다. 맞으면 사람이 `side.yaml`·`top.yaml`의 값을 보고 `approved: true`로 바꾼다.

### 6. 사람 감시
human 노드를 켜고 침대에 사람이 눕는다. 손을 이불 밖, 물건 옆, 팔 옆에 두고 `ros2 topic echo /human_state`에 손이 나오는지 본다. **못 보는 자리는 `forbidden_boxes`에 넣는다.** 카메라 선을 뽑으면 0.5초 안에 `valid: false`이거나 끊겨야 한다.

## C. ⚠ 로봇이 움직임 (주변에 아무도 없이)

### 7. ⚠ 멈추기
```bash
venvs/bedside/bin/python tools/act/real_trial.py --stop-test
```
속도를 바꿀 때마다 다시 한다. 전에 잰 값은 200mm/s에서 0.55초, 6.7mm다.

### 8. ⚠ 물건 하나씩
```bash
venvs/bedside/bin/python tools/act/record_pick.py --thing cup --test       # 구간마다 Enter. 가벼운 컵부터
```
빈 컵 → 충전기 → 병 순서로, 자리를 바꿔 5번씩. 병은 먼저 저울로 2kg보다 가벼운지 잰다. 4번 이상 잡히면 다음.

병은 사람에게 건넬 때의 힘 한계로도 본다. 이 시험은 병에만 40N을 쓰지만 9번부터는 8N이다. 2026-12-24 실물에서 닿은 것 없이 출발할 때 9.1N이 튄 적이 있어, **9번에서 "무언가에 닿은 것 같아요"로 헛멈춤이 날 수 있다.**
```bash
venvs/bedside/bin/python tools/act/record_pick.py --thing bottle --test --near
```
닿은 것이 없는데 멈추면 `logs/pick_trials.jsonl`의 `trace`에서 구간마다 잰 힘(`push`)과 한계(`limit`)를 보고, 한계를 올릴지 출발을 더 천천히 할지 사람이 정한다. 로봇 서버도 같은 것을 `logs/fetch_server.jsonl`에 남긴다.

### 9. ⚠ 전체를 이어서, 사람은 말만
```bash
venvs/bedside/bin/python tools/act/fetch_server.py --real                  # 1
pm2 start tools/robot/pm2.config.js                                        # 음성, 물체 인식, VLA
ros2 launch bedside_bringup real.launch.py camera:=2                       # 2
```
사람은 고정 카메라에 보이면서 팔이 닿지 않는 곳에서 말한다 (아무도 안 보이면 감시 실패로 보고 출발하지 않는다). 건네는 자리에서 30초(`give.wait_s`) 동안 아무도 받지 않으면 들고 선다. 이때 차례로 본다:
1. "로봇아, 물통 줘", "응" → 들고 와서 선다
2. 다음 번에는 가는 중에 "멈춰" → 서고, `release_stop`으로 풀기 전에는 움직이지 않는다
3. 마이크 선, 고정 카메라 선, 손목 카메라 선을 한 번씩 뽑는다 → 매번 선다
4. **10번 이어서 하는 동안 이유 없이 "끊김"으로 서지 않는다.** 서면 `test_watch_gaps.py`를 이 PC에서 돌린다

## D. ⚠ 로봇이 움직임 (사람이 받음)

### 10. ⚠ 건네받기
7~9번이 모두 된 뒤, 건강한 팀원이 앉아서 한다. 살짝 위로 당기면 놓는지, 그냥 대기만 할 때는 놓지 않는지, 움직이는 길에 손을 넣으면 서는지 본다.

### 11. ⚠ 되돌리기, 상자 밀기, 충전기 꽂기
- 되돌리기: 받은 물건을 테이블에 놓고 "되돌려줘", "응". 원래 자리에 다른 물건을 두면 움직이지 않아야 한다.
- 테이블 저장: **되돌리기가 된 뒤에** 한다. 충전기만 두고 "지금 테이블 저장해" → 충전기를 10cm쯤 손으로 옮기고 "저장한 테이블로 해 줘", "응". 옮기는 동안 "멈춰"로 서는지도 본다. 충전기가 된 뒤에 빈 컵, 마지막에 병을 한다.
- 상자 밀기: `top.yaml`의 `tissue_box`를 승인한 뒤 "휴지 가까이 놔줘". 상자가 돌아가거나 넘어지면 멈춘다.
- 충전기 꽂기: 마지막에. **멀티탭 전원을 빼고** [SETUP.md](SETUP.md)의 순서대로. 전원을 켠 채로는 하지 않는다. 꽂기만 하는 프로그램(`tools/act/plug_push.py`, `plug_trial.py`)으로 먼저 확인한다.

## 기록
```bash
python3 tools/eval_run.py --method rule
```
자리, 시간, 결과를 적는다. 실패도 `work_logs/`에 남긴다.
