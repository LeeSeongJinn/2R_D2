# 다음 단계 도구 4종 (새 파일만 — 기존 파일 수정 없음)

## 넣는 방법
압축을 저장소 맨 위(leash_arm/)에서 풀면 아래 자리에 들어간다. 같은 이름의 기존 파일은 없다.
```
leash_arm/hw/finger.py      leash_arm/hw/teach.py      leash_arm/hw/latency.py      leash_arm/rehearsal.py
tools/probe/finger_axis.py  tools/probe/teach_layout.py  tools/probe/hand_latency.py  tools/air_rehearsal.py
tests/test_nextstep.py      docs/NEXT_STEPS.md
```
넣은 뒤 `python -m pytest -q tests` 로 기존 테스트와 새 테스트(126개)가 함께 통과하는지 확인한다.
기존 코드의 이름(tools/_common.py의 load·parser·robot_and_gripper, hw/static의 save_layout, Pipeline, ExecResult)을 쓰므로,
저장소에서 이 이름들이 바뀌었으면 테스트가 바로 알려 준다.

## 1. 손가락 방향 → grasp_yaw_offset (로봇 안 움직임)
```
python tools/probe/finger_axis.py
```
홈 자세에서 실행. 현재 자세를 읽고, "손가락이 닫히는 방향이 x(앞뒤)냐 y(좌우)냐"만 물어본 뒤 offset을 계산한다.
홈 손목 yaw가 0° 근처일 때: 좌우(y) → offset 0, 앞뒤(x) → offset 90. 지금 설정은 90.

## 2. 공중 리허설 (로봇 움직임 — 사람이 실행, 작업 공간 비우기)
```
python tools/set_tool_tcp.py && python tools/probe/preflight.py
python tools/air_rehearsal.py --dz 100
```
명령을 받아 실제 경로를 그대로 따라가되 모든 높이 +100mm, 그리퍼·바닥 접촉 없음. 게이트 2·3은 올린 경로로 다시 검사.
고정 배치를 쓰는 중이어도 '옮긴 것'으로 기억하지 않는다. 로그·음성에 [공중 리허설] 표시. 40mm 미만으로는 못 올린다.
각 데모를 "공중 리허설 1회 → 실제 1회" 순서로.

## 3. 직접교시로 고정 배치 만들기 (로봇에 이동 명령 없음, 핸드 가이딩)
```
python tools/probe/teach_layout.py
```
테이블 면 1번 → 물체마다 윗면 중심(→ 가위·칼은 날 끝, 노트북 같은 긴 물체는 한쪽 끝) 찍기 → config/static_layout.yaml.
찍은 높이와 config 높이가 15mm 넘게 다르면, 겹치면, 구역 A·B·C를 막으면 경고한다.

## 4. 손 인식 지연 → stop_latency_s 추천 (카메라 연결 후, 로봇 안 움직임)
```
python tools/probe/hand_latency.py --frames 300 --case 일반 --save h_일반.json
python tools/probe/hand_latency.py --frames 100 --case 팔아래   # 가장자리, 빠르게, 장갑도 각각
```
처리 지연(95%)에 '가장 길게 연속으로 손을 놓친 시간'을 더한 값으로 추천한다 (처리 지연만 재면 과소평가).
추천 = 실효 인식 지연 + (최대 정지 거리 6.7mm / 200mm/s) × 2. 제안만 하고 config는 사람이 바꾼다.

## 검증
- 새 테스트 126개 (무작위 100 포함), 전체 2,481개 통과 (이 복사본 기준)
- 변이 검사 14종 모두 검출: offset 뒤바뀜, 리허설에서 그리퍼 동작·바닥까지 내려감·게이트 무시·배치 변경,
  날 방향 반대, 겹침 경고 없음, 놓침 시간 무시 등
- 실제 장비에서는 아직 안 돌려 봤다. 특히 hand_latency.py의 RealSense 전역 시간 설정은 카메라가 연결된 뒤 확인이 필요하다.
