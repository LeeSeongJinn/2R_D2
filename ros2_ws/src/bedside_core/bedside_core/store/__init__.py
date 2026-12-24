from pathlib import Path


def make_store(cfg: dict, root, kind: str = "file", patient_id: str = ""):
    """kind: file(mock) | neo4j. patient_id가 비면 설정값(db.patient_id)."""
    root = Path(root)
    if kind == "file":
        from .file_store import FileStore
        m = cfg["mock"]
        return FileStore(root / m["card"], root / m["items"], root / m["intakes"])
    if kind != "neo4j":
        raise SystemExit("store는 file 또는 neo4j")
    from ..env import load_env
    from .neo4j_store import connect
    load_env(root / ".env")
    db = cfg["db"]
    return connect({**db, "patient_id": patient_id or db["patient_id"]})
