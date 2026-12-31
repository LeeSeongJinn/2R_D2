from pathlib import Path


def make_store(cfg: dict, root, kind: str = "file", patient_id: str = "", local: bool = False):
    """local: neo4j에 연결되지 않으면 이 PC에 저장한 데이터를 쓴다 (local_copy.py. 통합 프로그램만).
    kind: file(mock) | neo4j. 화면에서 고른 환자(who.py)가 앞선다. 아무도 안 골랐으면 patient_id, 그것도 비면 설정값(db.patient_id, 파일은 files.card)."""
    from .who import make_who
    root = Path(root)
    who = make_who(cfg, root)
    if kind == "file":
        from .file_store import FileStore
        f = cfg["files"]
        return FileStore(root / f["card"], root / f["items"], root / f["intakes"], who, str(root / f["by_patient"]) if who else "")
    if kind != "neo4j":
        raise SystemExit("store는 file 또는 neo4j")
    from ..env import load_env
    from .neo4j_store import connect
    load_env(root / ".env")
    db = cfg["db"]
    store = connect({**db, "patient_id": patient_id or db["patient_id"]}, who)
    if not local:
        return store
    from .local_copy import LocalCopy
    return LocalCopy(store, make_store(cfg, root))
