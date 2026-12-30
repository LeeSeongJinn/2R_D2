# 인터페이스

정의 파일: `ros2_ws/src/bedside_interfaces/`. 길이 m, 각도 rad.

## 메시지
토픽 이름: voice는 `utterance`, `emergency`, `heartbeat`로 보내고 `patient_prompt`를 읽어 준다(backend와 함께 받음). 그 밖의 토픽은 `gaze_target`, `gaze_ray`, `human_state`, `detected_objects`, `robot_status`, `nurse_call`, 액션은 `deliver`, `look_at`, 서비스는 `release_stop`. `gaze_ray`는 아직 쓰는 노드가 없다.

| 형식 | 보내는 쪽 → 받는 쪽 | 주요 필드 |
|---|---|---|
| `Utterance` | voice → manager | request_id, text, confidence |
| `Emergency` | voice, backend `--input`(모의)·`--touch`(실제) → robot, manager, backend | kind(STOP/EMERGENCY), event_id, source, text |
| `Heartbeat` | voice, gaze → robot | source |
| `GazeRay` | gaze → manager | origin, direction, confidence (책상 위치를 쟀을 때만 온다) |
| `GazeTarget` | gaze → manager | label (지금 보는 물건. 없으면 빈 값) |
| `std_msgs/Bool` `gaze_enabled` | backend `--input`·`--touch` → manager | 화면의 시선 켬/끔. TRANSIENT_LOCAL. 끄면 manager가 `gaze_target`·`gaze_ray`를 쓰지 않는다. 받은 적 없으면 켬 |
| `HumanState` | human (고정 카메라) → robot | valid, heads[], bodies[], hands[]. 점 하나가 아니라 멀고 가까움을 모르는 만큼 시선 방향으로 늘어놓은 점들이다. valid=false: 아무도 안 보임, 자리를 못 잼, 영상이 멈춤, 카메라가 움직임 |
| `DetectedObjects` | perception → manager, robot | objects[] (id, label, position, size, yaw, confidence) |
| `RobotStatus` | robot → manager, backend, voice (움직이는 중인지: "잠깐만"도 정지로) | state, phase, reason, stop_cause, needs_release, refused (마지막 목표를 받지 않은 이유. 액션의 거부에는 이유가 실리지 않는다), holding_object_id, undo_id, undo_name (되돌릴 수 있는 마지막 일) |
| `std_msgs/String` `saved_tables` | robot → manager | 저장한 테이블들 (JSON, 바뀔 때만, latched): id, t, name, items (물건 이름. 자리는 싣지 않는다) |
| `NurseCall` | manager → backend | call_id, urgent, reason, said (backend는 said를 쓰지 않는다. 알림 화면 `/nurse`가 `GET /api/calls`, `POST /calls/ack`) |
| `PatientPrompt` | manager → backend, voice | question, object_id |

`DetectedObject`: `position`은 물체를 감싸는 상자의 한가운데(윗면 = z + size.z/2), `size`는 긴 쪽·짧은 쪽·높이, `yaw`는 긴 쪽이 베이스 x축에서 돌아간 각도 [0, pi). 컵과 세운 물통은 yaw 0이고, 세운 물통의 긴 쪽·짧은 쪽은 뚜껑 지름이다(몸통은 약 62mm로 더 굵다).

`DetectedObjects`는 `perception` 노드(손목 D435)가 낸다. `position`과 `size`의 뜻은 위와 같고, `size`는 (긴 쪽, 짧은 쪽, 테이블에서 높이). 팔이 움직이거나 TF·테이블이 없으면 보내지 않고, 본 것이 없으면 빈 목록을 보낸다. mock에서는 `fake_inputs`가 대신 낸다.

`desk_objects`(`DetectedObjects`, perception → manager)는 책상 카메라가 본 물건이다 (2026-12-26). **자리는 비어 있고** `header.frame_id`는 `desk_camera`다. `label`과 `confidence`만 쓴다. 이때 `confidence`는 점수가 아니라 최근 1초의 장 중 본 비율이다. 본 것이 없으면 빈 목록, 영상이 끊기면 보내지 않는다. robot은 받지 않는다. 기준은 `common.yaml`의 `desk_camera`.

좌표: `GazeRay`, `HumanState`, `DetectedObjects`의 `header.frame_id`는 로봇 베이스(`ros2_ws/src/bedside_bringup/config/common.yaml`의 `frames.base`)다. 보내는 쪽이 변환한다. 설계서 3장 '좌표 기준' 참고.

## 액션, 서비스
| 이름 | 형식 | 보내는 쪽 → 받는 쪽 | 내용 |
|---|---|---|---|
| `LookAt` | action | manager → robot | 시선이 테이블에 닿는 곳(GAZE) 또는 자리 이름(PLACE) |
| `Deliver` | action | manager → robot | object_id, label, destination → success, reason, handed (물건이 환자에게 갔는지. 건넨 뒤 멈추면 success는 false, handed는 true이고 섭취량에 넣는다). `object_id`가 비어 있으면 카메라 노드의 목록에 없는 물건이다: `fetch_link.search`의 물건만 받고, 로봇 서버가 홈 자세에서 좌우를 돌아보고 찾는다 (환자에게 먼저 묻는다). 되돌리기는 object_id=`undo_id`, destination=`origin`. "휴지 가까이 놔줘"는 destination=`closer` (건네지 않고 상자를 환자 쪽으로 민다. `arm:=fetch`, `fetch_real`에만 있다). 테이블 저장은 destination=`save`, label=붙일 이름(없으면 빈 글자), 저장한 테이블대로는 destination=`restore`, object_id=저장의 id이고, 이 둘은 성공해도 reason에 환자에게 할 말이 있다. 취소하면: 가짜 팔은 원래 자리에 놓고 돌아간 뒤 끝난다 (놓기부터는 거부). 로봇 서버에 맡기는 팔은 되돌리지 않고 그 자리에 선다 |
| `ReleaseStop` | srv | backend → robot | 정지 해제. 원인이 남아 있으면(사람이 가까움, 신호 끊김, 정지 확인 실패) 거부하고 이유를 준다. 이전 동작은 이어서 하지 않는다 |

## 아직 없는 것
- VLA PC 연결 규격 (담당자와 정한다)

## 환자 화면 (2026-12-24)

`screen_boxes`(`ScreenBoxes`, perception → backend, 2026-12-26)는 `detected_objects`에 실은 물건이 손목 카메라 영상에서 차지한 곳이다 (영상 크기 비율). 환자 화면의 "저거" 고르기와 시선을 켠 대기·완료 화면, 눈으로 고르기 모드가 쓴다. robot은 받지 않는다.
| 이름 | 종류 | 방향 | 내용 |
|---|---|---|---|
| `task_status` | `TaskStatus` | manager → backend | 요청의 단계(find, confirm, safety, grasp, done. 충전기 꽂기는 `item`이 `plug`이고 find, plug_check, grasp, plug, press, done. 과자 먹여주기는 `item`이 `feed`이고 find, feed_check, pick, face, eat, back, back_check, done. `*_check`에서 이유는 "번호\n질문"이고, 화면의 답은 `utterance` "확인 번호"·"아니오 번호"(frame_id screen)다)와 결과, 물건, 이유. 바뀔 때와 0.5초마다. 통합 프로그램(`tools/integrated`)은 `/integrated_<PC 이름>` 아래에서 0.2초마다 `task_status`·`robot_status`를 내고, 같은 이름으로 켠 화면(`tools/robot/screen.sh`)이 받는다 |

- backend(`backend/app`)는 기본으로 구독만 한다. 화면은 `GET /api/state`를 0.25초마다 읽는다 (`127.0.0.1:8000`).
- `--input`(모의 전용, 도메인 77 + 이 PC 안으로 고정)일 때만 `POST /pick`을 받아 `utterance`("물 줘", "응", "아니")로 보낸다. 말과 같은 확인·안전 판단을 거친다. "멈춤"은 `Emergency(STOP, source="screen")`로 robot에 바로 보낸다. 같은 화면의 Origin과 JSON만 받는다.
- 화면에서 보낸 `utterance`는 `header.frame_id`가 `screen`이다. 통합 프로그램(`tools/integrated`)은 말로 온 것만 "드릴까요?"를 묻는다.
- `--touch safe|all`(실제 로봇, 2026-12-26)도 `POST /pick`을 받는다. `safe`는 취소·아니오·멈춤만(팔을 출발시키지 못한다), `all`은 물건과 "예"까지. 로그인이 없어 주소에 닿는 누구나 누를 수 있다. 지금 화면에 맞지 않으면 409, 켜지 않은 것은 403. `yes`는 보였던 물건 id를 `item`에 함께 보낸다. `/api/state`의 `picks`가 누를 수 있는 것의 목록이다.
- `POST /release {}`: 정지 해제 (`release_stop` 서비스). 입력을 켰을 때만, 멈춤 화면에서만(아니면 409). 번호를 받지 않아 화면에 닿는 누구나 풀 수 있다. 답은 `{"ok", "reason"}`.
- 환자 고르기 (2026-12-29): `POST /patient` `{"id": "demo-02"}`. 로봇이 쉴 때만 (아니면 409). `/api/state`의 `patient`는 `{id, name, people, problem}`. 토픽이 아니라 파일(`files.who`)에 적고, voice·manager·robot이 매번 읽는다 (`bedside_core/store/who.py`). 파일이 깨졌거나 모르는 환자면 전달과 음성 명령을 거부한다. 정지·긴급·도움은 그대로다.
- 눈으로 고르기 (책상의 실제 물건, 2026-12-29. `backend.yaml gaze.python`이 있으면 언제나): `GET /events/gaze`(SSE)가 이어져 있는 동안만 얼굴·책상 카메라와 시선 프로그램이 돈다. 눈으로 고른 것은 `POST /pick`에 `"by": "eyes"`를 붙이고, `/api/state`의 `eye_pick`이 false면(연습) 물건과 `yes`를 403으로 거절한다. `eye_pick`은 모의이거나, `--touch all`이고 `backend.yaml gaze.enabled`일 때만 true. 계산은 backend가 띄우는 자식 `app/desk_child.py`가 `backend/gaze`의 코드로 한다. 이 시선은 `Heartbeat`를 내지 않는다 (사람 감시와 다른 것).
  - `/events/gaze` 한 줄: `spot`(시선이 닿는 곳), `boxes`(`id`가 ""이면 주지 않는 물건), `target`(8도 안의 가장 가까운 물건 id), `cards`(1번·2번 점), `card`(`yes`/`no`), `cam`, `desk`, `face`, `blink`, `ready`, `aspect`, `t`. 좌표는 책상 영상에 대한 비율.
  - `GET /api/desk`(책상 영상 한 장), `GET /api/face`, `GET /api/calib`(맞춤 상태), `POST /api/calib/{check,points,start,keep,cancel}` `{"corners": 1·3·9·7번 점, "grid": [cm, cm], "eye": [cm, cm]}`. 보정 파일은 `tools/robot/gaze.sh`와 같이 쓴다 (`backend/gaze/models/`).

- 환자 화면(`backend/app`)이 `/wrist_camera/color/image_raw/compressed`(sensor_msgs/CompressedImage)를 구독해 `GET /api/camera`로 보여 준다 (2026-12-25).
- 음성: 명령은 호출어("귀요미")로 시작하거나 "물건 이름 + 달라는 말"이어야 `utterance`로 보낸다. 로봇이 물은 뒤 30초는 호출어 없이 받고, "멈춰"·"아파"는 항상 `emergency`로 보낸다 (`bedside_voice/config/voice.yaml`).

## 시선 입구 (HTTP)
`bedside_gaze`가 `127.0.0.1:8766`에서 받는다. `POST /gaze` `{"name": "물통", "eye": [x, y, z], "to": [x, y, z]}`. `eye`와 `to`는 책상 좌표(m, 7번 점이 0, 오른쪽 x, 먼 쪽 y, 위 z)이고 없어도 된다.
200 내보냄 / 400 형식이 틀림 / 404 다른 주소 / 503 물건 정보를 읽지 못함.

`nurse_call`은 TRANSIENT_LOCAL(최근 10개)이라 늦게 켜진 backend도 받는다.

## 로봇 서버 (HTTP)
`tools/act/fetch_server.py`가 `127.0.0.1:8765`에서 받는다. 부르는 쪽은 robot 노드(`arm:=fetch`, `fetch_arm.py`)다. 주소와 응답은 그 파일의 맨 위에 있다.
화면에서 온 `POST /fetch`는 서버가 환자 카드를 검사하고 안 되면 403을 준다 (`tools/act/card_gate.py`). `who=robot`이면 robot 노드가 이미 검사했으므로 다시 보지 않는다.
`POST /undo`는 마지막으로 건넨 물건을 테이블에서 찾아 원래 자리에 돌려놓는다. 움직이기 전의 테이블과 한 일은 `logs/<mock|real>/scenes/*.json`, `episodes.jsonl`에 남는다 (사진과 환자 정보는 넣지 않는다). 저장한 장면에는 물건끼리의 자리(`relations`)도 있다. 되돌릴 때 그 사이 다른 물건이 옮겨졌거나 없어졌으면 메시지로 알린다 (움직임은 바뀌지 않는다).
`POST /table/save {"name", "who": "robot"}`은 홈에서 보이는 물건의 자리를 날짜, 시각과 함께 `logs/<mock|real>/tables/<id>.json`에 남긴다 (사진과 환자 정보는 넣지 않는다). `POST /table/restore {"id", "who": "robot"}`은 그때와 자리가 다른 물건만 하나씩 옮긴다. 옮길 때마다 다시 재고, 하나하나는 `/undo`와 같은 검사를 받는다. 둘 다 robot 노드만 쓴다. `GET /tables`는 저장한 것들의 목록이고, `/state`의 `tables`가 바뀌면 다시 묻는다. 되돌리고 나면 그 앞의 일은 `/undo`로 되돌리지 않는다.
일을 맡긴 쪽(`who`)이 2초 넘게 `/state`를 묻지 않으면 서버가 스스로 멈춘다. 다른 쪽이 묻는 것은 치지 않는다.
`물 따르기`는 병을 집어 컵에 따르고 병을 제자리에 둔다. 끝나면 `result`가 `poured`다 (건넨 것이 아니라 `handed`가 아니고, 되돌리기 목록에도 넣지 않는다). 환자 카드는 물과 같이 검사한다.
`POST /done`은 먹여주기(과자)에서 입 앞에 선 뒤 "다 드셨다"는 뜻이다 (`/state`의 `feeding`이 true일 때만). 사람이 비켜나면 물러나 홀더를 제자리에 둔다. 이때 `Deliver`의 취소도 멈춤이 아니라 이것으로 바뀌고, 액션은 끝까지 가서 success로 끝난다. 과자는 정해진 자리에 있어 object_id를 비워 보낸다 (`fetch_link.fixed`).

`POST /look {"point", "who": "robot"}`은 시선이 닿은 점으로 손목 카메라를 돌려 두고, `POST /home`은 온 길로 되돌린다 (robot 노드만, `/state`의 `turned`). 돌려 둔 채 `/fetch`·`/undo`가 오면 홈에 먼저 돌아온다. 돌린 뒤 팔이 옮겨졌으면 움직이지 않는다.
`GET /state?who=robot&near=0|1&where=1`: 손끝(`tip`)과 남은 길(`ahead`, 로봇 베이스 기준 m), 팔 뼈대(`arm`: 지금과 앞으로의 자세마다 어깨→손끝 점 6개)와 굵기의 절반(`thick`)을 함께 준다. `near=1`이면 물건을 놓은 뒤에도 물러나지 않고 기다린다. `holding`은 그리퍼를 닫은 뒤 아직 열지 않았다는 뜻이고(빈 손가락으로 미는 동안은 false), 끝난 일의 `done`에도 들어 있다. robot 노드는 이것으로 `holding_object_id`를 정하고, 서버가 복구돼 false이면 다음 요청을 받는다.
