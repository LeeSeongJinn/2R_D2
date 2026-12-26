"""설정에 적힌 모델 폴더가 없으면 MLflow에서 그 버전을 받는다. 서버 없이 돈다."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_fetch as mf  # noqa: E402


def folder(root, name="objects-rfdetr_v2"):
    return root / "vision/models" / name


def fake(calls, ok=True):
    def get(root, name, version, dest):
        calls.append((name, version))
        (dest / "info.json").write_text("{}")
        if not ok:
            raise RuntimeError("연결 안 됨")
    return get


def test_missing_folder_is_downloaded_with_the_version_in_its_name(tmp_path):
    calls = []
    assert mf.ensure(folder(tmp_path), tmp_path, fake(calls)) is True
    assert calls == [("objects-rfdetr", "2")] and (folder(tmp_path) / "info.json").is_file()
    assert mf.ensure(folder(tmp_path), tmp_path, fake(calls)) is True and len(calls) == 1      # 있으면 서버를 안 부른다


def test_failed_download_leaves_nothing_half_done(tmp_path, capsys):
    assert mf.ensure(folder(tmp_path), tmp_path, fake([], ok=False)) is False
    assert not folder(tmp_path).exists() and not list((tmp_path / "vision/models").iterdir())
    assert "연결 안 됨" in capsys.readouterr().out


def test_other_folders_are_never_downloaded(tmp_path):
    calls = []
    for p in (tmp_path / "vision/runs/detect/desk4_v3_rfdetr_1226", folder(tmp_path, "yoloe"), tmp_path / "elsewhere/objects-rfdetr_v2"):
        assert mf.ensure(p, tmp_path, fake(calls)) is False
    assert not calls
