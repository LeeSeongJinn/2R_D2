import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from screen_input import handler, item_names, phrase  # noqa: E402

ITEMS = {"water": ("물",)}
ORIGIN = "http://127.0.0.1:8000"


def post(pick):
    said, stops = [], []
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(said.append, lambda: stops.append(1), ITEMS, ORIGIN))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/pick", json.dumps({"pick": pick}).encode(),
                                     {"Origin": ORIGIN, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=2) as r:
            assert r.status == 200
    finally:
        server.shutdown()
        server.server_close()
    return said, len(stops)


def test_stop_goes_to_emergency_not_utterance():
    assert post("stop") == ([], 1)


def test_item_is_still_an_utterance():
    assert post("water") == (["물 줘"], 0)


def test_reads_the_item_list_the_mock_really_uses():
    """2026-12-26: 목록이 common.yaml files.items로 옮겨졌는데 mock.yaml에서 찾다가 켜지자마자 꺼졌다 (KeyError: 'items')."""
    items = item_names()
    assert [phrase(k, items) for k in ("water", "tissue", "charger")] == [f"{items[k][0]} 줘" for k in ("water", "tissue", "charger")]
