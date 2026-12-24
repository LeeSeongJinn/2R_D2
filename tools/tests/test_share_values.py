"""로봇 값 보내기의 이어 붙이기. ROS와 로봇 없이 돈다."""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot"))
import share_values as sv  # noqa: E402


def test_messages_come_out_as_they_went_in():
    sent = [(0, b"abc"), (3, b""), (1, bytes(range(256)) * 300)]
    data = b"".join(sv.pack(i, b) for i, b in sent)
    assert list(sv.unpack(io.BytesIO(data))) == sent
    assert list(sv.unpack(io.BytesIO(data[:-1]))) == sent[:-1]          # 마지막이 잘리면 버린다


def test_only_the_wired_address_is_used():
    assert sv.lan_address("2: enp4s0 inet 192.168.1.2/24 brd ...\n3: wlo1 inet 10.0.0.7/22 ...") == "192.168.1.2"
    assert sv.lan_address("3: wlo1 inet 10.0.0.7/22 ...") == ""


def test_no_command_topics_are_shared():
    src = Path(sv.__file__).read_text(encoding="utf-8")
    assert "_stream" not in src.split('"""')[2] and "create_client" not in src and "create_service" not in src
