# 팀 데이터 저장 (녹화, 이미지 데이터셋)

DB PC의 MinIO, 버킷 `datasets`. 유선망(`192.168.1.x`)에서만 접속된다.

## 준비 (처음 한 번)
1. DB PC와 같은 스위치에 꽂고 `192.168.1.x/24` 주소를 쓴다.
2. 비밀번호를 담당자(choongman.choi)에게 직접 받는다. 저장소, 채팅방, 로그에 적지 않는다.
3. 저장소 루트의 `.env`에 `MINIO_ROOT_PASSWORD=받은값`을 적는다.

## 올리고 받기
```bash
tools/data_put.sh put data/vla/20261223_192018 act/tissue_pull/raw     # 폴더는 tar 하나로 묶어 올린다
tools/data_put.sh ls act/
tools/data_put.sh get act/tissue_pull/raw/20261223_192018.tar data/download
tar -xf data/download/20261223_192018.tar -C data/vla
```
브라우저로도 된다: http://192.168.1.5:9001 (계정 `bedside`).

## 목소리 견본 받기 (화자 확인)
조원 4명(충만, 성진, 선우, 승우)의 견본이다. 녹음이 아니라 숫자 묶음이지만 생체정보라 **팀 밖으로 옮기지 않고 git에 올리지 않는다.** 본인이 원하면 지운다.
```bash
tools/data_put.sh get voice_id/v1/voiceprint.npz data/voice_id     # 저장소 최상위에서. 이미 있으면 먼저 옮긴다
venvs/speaker/bin/python tools/voice_id/enroll.py --list
```
- 같은 모델(`voice.yaml`의 `voice_id.model`)이 `models/speaker/`에 있어야 한다. 없으면 MLflow `speaker-campplus` v1.
- 마이크가 다르면 점수가 달라질 수 있다 (확인 안 함). 자주 거부되면 그 PC에서 다시 등록한다.
- 사람이 늘거나 다시 등록하면 `voice_id/v2`로 올린다.

## 저장 위치 규칙
```
act/<작업>/raw/<녹화 시각>.tar     원본 녹화 1회 = 파일 하나
act/<작업>/v1/                     LeRobot 변환본
yolo/<데이터셋>/v1/                images, labels, data.yaml (tar로 묶어도 됨)
```
- 이름은 영문, 숫자, `. _ - /`만 쓴다.
- 올린 것은 고치지 않는다. 바뀌면 `v2`를 만든다. 모델을 MLflow에 올릴 때 `--data`에 이 경로를 적는다.

## 주의
- **계정이 관리자 하나다.** 화면과 `mc` 등으로는 무엇이든 지울 수 있다. 남의 데이터를 지우지 않는다.
- 버전 보관을 켜 두어 덮어쓰기와 일반 삭제는 이전 판이 남는다 (관리자는 판까지 지울 수 있다).
- **백업이 아니다.** 디스크 한 벌이므로 원본 녹화는 다른 곳에도 둔다.
- 음성, 실제 환자 정보는 올리지 않는다.
