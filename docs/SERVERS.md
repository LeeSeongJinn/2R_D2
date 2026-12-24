# 서버 접속 정보 (DB PC)

비밀번호는 여기에 적지 않는다. 담당자(choongman.choi)에게 직접 받는다.

| 서버 | 유선망 | 계정 |
|---|---|---|
| Neo4j 화면 | http://192.168.1.5:7474 | `neo4j` |
| Neo4j 접속 | bolt://192.168.1.5:7687 | `neo4j` |
| MLflow | http://192.168.1.5:5500 | 로그인 없음 |
| PostgreSQL (DB `bedside`) | 192.168.1.5:5434 | `rokey` |
| MinIO 파일 (S3, 버킷 `datasets`) | http://192.168.1.5:9000 | `bedside` |
| MinIO 화면 | http://192.168.1.5:9001 | `bedside` |

- 유선망은 같은 스위치에 꽂고 `192.168.1.x/24` 주소를 쓴다 (이 PC는 192.168.1.5).
- Wi-Fi로 접속해야 하면 담당자에게 주소를 묻는다 (이 저장소는 공개라 적지 않는다).

MinIO는 녹화와 이미지 데이터셋 파일을 둔다. 유선망에만 열려 있다. 디스크 한 벌뿐이라 **백업이 아니다** (원본을 다른 곳에도 둔다). 올리고 받는 방법은 [DATA.md](DATA.md).

## 접속 확인

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://192.168.1.5:7474         # 200이면 정상
curl -s -o /dev/null -w "%{http_code}\n" http://192.168.1.5:5500/health  # 200이면 정상
```

## 다른 PC의 `.env`

```
NEO4J_URI=bolt://192.168.1.5:7687
NEO4J_PASSWORD=<담당자에게 받기>
MLFLOW_TRACKING_URI=http://192.168.1.5:5500
```

서버를 켜고 끄는 방법은 [SETUP.md](SETUP.md)의 "DB PC 서버".

## 주소 변경 기록

### 2026-12-24: 유선망 `10.10.0.x` → `192.168.1.x` (로봇 제어기와 같은 망)
| 대상 | 전 | 후 |
|---|---|---|
| DB PC (이 문서의 서버) | 10.10.0.4 | 192.168.1.5 |
| 로봇 제어기 | 192.168.1.100 | 그대로 |
| 로봇 PC | 10.10.0.1 | 192.168.1.2 (2026-12-24 12시 확인) |

- 다른 PC는 `192.168.1.x/24` 주소를 쓰고, `.env`의 `NEO4J_URI`, `POSTGRES_HOST`, `MLFLOW_TRACKING_URI`, `MINIO_URL`에 옛 주소가 있으면 바꾼다.
- DB PC의 `.env`: `POSTGRES_BIND`, `MINIO_BIND`, `MLFLOW_ALLOWED_HOSTS`를 바꾸고 `docker/`에서 `docker compose up -d` (데이터 볼륨은 그대로).
- 로봇 PC에 따로 만든 `roboton` 설정(`~/.bashrc`, `~/.config/cyclonedds/`)에 옛 주소가 있으면 고친다 (저장소 밖, 확인 안 함).
- 로봇 제어기와 같은 망이라, 이 망의 PC는 DB 서버에 접속을 시도할 수 있다.
