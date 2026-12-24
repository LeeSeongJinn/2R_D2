# 서버 접속 정보 (DB PC)

비밀번호는 여기에 적지 않는다. 담당자(choongman.choi)에게 직접 받는다.

| 서버 | 유선망 | 계정 |
|---|---|---|
| Neo4j 화면 | http://10.10.0.4:7474 | `neo4j` |
| Neo4j 접속 | bolt://10.10.0.4:7687 | `neo4j` |
| MLflow | http://10.10.0.4:5500 | 로그인 없음 |
| PostgreSQL (DB `bedside`) | 10.10.0.4:5434 | `rokey` |

- 유선망은 같은 스위치에 꽂고 `10.10.0.x/24` 주소를 쓴다 (이 PC는 10.10.0.4).
- Wi-Fi로 접속해야 하면 담당자에게 주소를 묻는다 (이 저장소는 공개라 적지 않는다).

## 접속 확인

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://10.10.0.4:7474         # 200이면 정상
curl -s -o /dev/null -w "%{http_code}\n" http://10.10.0.4:5500/health  # 200이면 정상
```

## 다른 PC의 `.env`

```
NEO4J_URI=bolt://10.10.0.4:7687
NEO4J_PASSWORD=<담당자에게 받기>
MLFLOW_TRACKING_URI=http://10.10.0.4:5500
```

서버를 켜고 끄는 방법은 [SETUP.md](SETUP.md)의 "DB PC 서버".
