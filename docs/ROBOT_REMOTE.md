# 다른 PC에서 로봇 조작하기

로봇 PC에서 드라이버를 켜고, 유선망의 다른 PC(조작 PC)에서 명령한다.

> **주의:** 이렇게 켜면 같은 스위치에서 도메인 60을 쓰는 PC는 누구나 로봇에 명령할 수 있다. 끝나면 드라이버를 끄고 평소의 `roboton`으로 돌아간다.
> 움직일 때는 **사람이 로봇 옆 비상정지에** 있어야 한다. 조작 PC에서는 누를 수 없다.

## 준비
- 두 PC를 같은 스위치에 꽂고 `192.168.1.x/24` 주소를 쓴다 (2026-12-24부터: 로봇 PC 192.168.1.2, 노트북 192.168.1.5, 로봇 192.168.1.100. 전에는 10.10.0.x).
- 두 PC 모두 `cobot2_ws`(두산 드라이버)가 빌드돼 있어야 한다. 위치가 다르면 `COBOT_WS=<경로>`.

저장소 폴더에 들어오면 direnv(`.envrc`)가 로봇 유선망(192.168.1.x)까지 연다. 처음 한 번 `direnv allow`. direnv를 쓰지 않으면 `source tools/robot/net_env.sh`. 설정을 바꾼 뒤에는 `ros2 daemon stop`.

## 1. 로봇 PC: 드라이버 켜기
이미 켜진 드라이버가 있으면 `Ctrl+C`로 끈다.
```bash
source ~/net_env.sh              # 유선망에 공개하는 설정
roboton
```
`source` 없이 `roboton`만 실행하면 로봇 PC 안에서만 통신해서 다른 PC에서 보이지 않는다.
2026-12-24 11:29에는 `lo`와 `192.168.1.2`를 함께 넣은 `~/.config/cyclonedds/cyclonedds_subnet.xml`로 켠 드라이버가 노트북에서 보였다.

- 유선망 설정으로 켜면 로봇 PC에서 드라이버를 쓰는 **다른 터미널도 모두** `source ~/net_env.sh`를 해야 드라이버가 보인다 (`robot_env.sh`는 루프백만 쓴다).
- `roboton`은 그리퍼 드라이버(OnRobot, 192.168.1.1:502)도 켠다. `tools/act/real_trial.py`는 그리퍼에 직접 접속하므로 **같이 쓰지 않는다.**
- `tools/robot/arm_driver.sh`(로봇 PC)는 팔 드라이버와 그리퍼 서버(OnRobot, `/onrobot/sendCommand`)를 같이 켠다 (2026-12-24부터). 다른 PC가 이미 로봇을 쓰고 있으면 켜지 않는다. 유선에 공개되므로 같은 유선의 도메인 60 PC는 **팔과 그리퍼에 명령할 수 있다.** `real_trial.py`, `fetch_server.py`, `pick.py`는 그리퍼에 직접 접속한다. 서버와 같이 떠 있어도 되지만 **그리퍼에 명령하는 것은 한 번에 한 프로그램만** 한다. 그리퍼 폭(m)은 `/dsr01/gripper/joint_states`로도 나온다. `roboton`과 같이 켜지 않는다. handover의 프로그램은 그리퍼 서버 노드가 보이면 실행을 거부할 수 있으니 그때는 드라이버를 그쪽 방식으로 켠다.

## 2. 조작 PC: 연결 확인 (안 움직임)
저장소 최상위에서:
```bash
source tools/robot/net_env.sh
ros2 service list | grep dsr01 | head
ros2 topic echo --once /dsr01/joint_states
```
```bash
ros2 service call /dsr01/dsr_controller2/system/get_robot_state dsr_msgs2/srv/GetRobotState "{}"
```
**이 호출에 응답이 오고 `robot_state=1`(대기)일 때만 3번으로 간다.** 목록과 관절값만으로는 명령이 전달되는지 알 수 없다.

## 3. 조작 PC: 움직이기 (⚠ 실제 로봇)
**정지 명령을 다른 터미널에 먼저 쳐 두고** (Enter만 누르면 되게), 비상정지 옆 사람에게 알린 뒤 실행한다.

정지 (터미널 B, `source` 한 뒤):
```bash
ros2 service call /dsr01/dsr_controller2/motion/move_stop dsr_msgs2/srv/MoveStop "{stop_mode: 1}"
```
작은 움직임 (터미널 A): 끝 관절(6번)만 지금 자리에서 5도, 초당 10도.
```bash
ros2 service call /dsr01/dsr_controller2/motion/move_joint dsr_msgs2/srv/MoveJoint "{pos: [0, 0, 0, 0, 0, 5], vel: 10, acc: 10, mode: 1, sync_type: 1}"
```
- `mode: 1`은 상대 이동, `sync_type: 1`은 응답을 바로 돌려준다(움직이는 중에도 정지를 보낼 수 있다).
- 되돌리려면 `pos`의 5를 -5로.
- 이 시험의 **실제 정지 수단은 비상정지다.** 5도 이동은 1초 안팎이라, `ros2 service call` 정지는 서비스를 찾는 사이에 늦을 수 있다. 정지 명령보다 **비상정지가 먼저**다. 방향이나 속도가 예상과 다르면 바로 누른다.

## 안 보일 때
- 로봇 PC에서 닫힌 설정(`source` 없이)으로 켜지 않았는지 확인한다.
- `ping 192.168.1.2`이 되는지, 조작 PC에 `192.168.1.x` 주소가 있는지 본다.
- 조작 PC에서 `ros2 daemon stop` 뒤 다시 조회한다.
