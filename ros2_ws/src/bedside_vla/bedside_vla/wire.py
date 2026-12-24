"""모델 프로그램과 주고받는 형식: [머리글 길이 4바이트][머리글 JSON][그림 바이트]. 파이썬 기본 기능만 쓴다."""
import json
import struct

MAX = 16 * 1024 * 1024


def _read(sock, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        part = sock.recv(min(n - len(buf), 1 << 20))
        if not part:
            raise ConnectionError("상대가 연결을 끊었습니다")
        buf += part
    return buf


def send(sock, head: dict, body: bytes = b"") -> None:
    h = json.dumps({**head, "body": len(body)}).encode()
    sock.sendall(struct.pack(">I", len(h)) + h + body)


def recv(sock) -> tuple:
    n = struct.unpack(">I", _read(sock, 4))[0]
    if n > MAX:
        raise ValueError("머리글이 너무 깁니다")
    head = json.loads(_read(sock, n))
    size = head.get("body", 0)
    if not isinstance(size, int) or not 0 <= size <= MAX:
        raise ValueError("그림 크기가 이상합니다")
    return head, _read(sock, size)
