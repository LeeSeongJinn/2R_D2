"""gaze_real.py가 쓰는 책상 카메라 도구.

물건은 검출 모델 대신, 웹 화면(run_web.sh → 물건 등록)에서 C270 사진 위에 그려 등록한 것을 쓴다
(gaze/models/web_items.json, 영상 비율 0~1 상자). 웹 화면의 "예"와 같은 이름("휴지" 등)을 로봇에 보낸다.
이 파일은 로봇을 움직이지 않는다.
"""
import json, os, time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import MODELS, desk_flip, fix_desk, is_url, open_cam  # noqa: F401  (gaze_real.py가 여기서 open_cam을 가져다 씀)

ITEMS_FILE = os.path.join(MODELS, "web_items.json")
GREEN, WHITE, YELLOW = (0, 200, 0), (255, 255, 255), (0, 220, 255)
FONTS = ["/usr/share/fonts/truetype/nanum/NanumSquareB.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
         "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]     # 우분투에 기본으로 있음 (나눔이 없을 때)
_fonts = {}


class _Labels(dict):
    """물건 이름 → 화면·안내에 쓸 한글 이름. 등록한 이름은 이미 한글이라 그대로 돌려준다."""
    def __missing__(self, key):
        return key


ITEMS = _Labels({"cup": "컵", "bottle": "물통", "tissue box": "휴지", "eyeglasses": "안경",
                 "cell phone": "휴대폰", "remote control": "리모컨"})


def _font(size):
    if size not in _fonts:
        path = next((p for p in FONTS if os.path.exists(p)), None)
        if path is None:
            raise SystemExit("한글 글꼴이 없어요: sudo apt install fonts-nanum")
        _fonts[size] = ImageFont.truetype(path, size, index=1 if path.endswith(".ttc") else 0)   # Noto CJK 1번 = 한국어
    return _fonts[size]


def write(img, texts):
    """한글 글자를 가운데 맞춰 쓴 새 영상. texts = [(글자, x, y, 크기), ...]"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for s, x, y, size in texts:
        f = _font(int(size))
        l, t, r, b = d.textbbox((0, 0), s, font=f)
        d.text((x - (r - l) // 2, y - (b - t) // 2), s, font=f, fill=(255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class Desk:
    """책상 카메라(C270). shoot()은 최신 사진, find()는 등록한 물건 [(이름, (x1, y1, x2, y2))].
    model, conf는 검출 모델을 쓰던 판과 호출 모양을 맞추려고 받기만 한다."""

    def __init__(self, cam, model=None, conf=0.15, items_file=ITEMS_FILE):
        self.items_file = items_file
        self.cap = open_cam(cam)
        # 뒤집기는 카메라가 꽂힌 PC에서만 (다른 PC가 보내는 영상은 보내는 쪽에서 이미 뒤집음)
        self.flip = "" if is_url(cam) else desk_flip()
        if self.flip:
            print("책상 카메라 뒤집기:", self.flip, flush=True)

    def shoot(self):
        """버퍼에 쌓인 옛 장면을 버리고 지금 장면 한 장."""
        frame = None
        for _ in range(4):
            ok, f = self.cap.read()
            if ok:
                frame = f
        if frame is None:
            time.sleep(0.2)
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("책상 카메라(C270) 영상을 읽지 못했어요")
        return fix_desk(frame, self.flip)

    def live(self):
        """실시간 화면용 한 장 (버퍼를 비우지 않아 빠르다)."""
        ok, frame = self.cap.read()
        return fix_desk(frame, self.flip) if ok else self.shoot()

    def find(self, frame):
        try:
            with open(self.items_file) as f:
                items = json.load(f)
        except (OSError, ValueError):
            raise SystemExit(f"등록한 물건이 없어요. 웹 화면(./run_web.sh)에서 물건 등록을 먼저 하세요 ({self.items_file})")
        h, w = frame.shape[:2]
        out = []
        for it in items:
            x, y, bw, bh = (float(it[k]) for k in ("x", "y", "w", "h"))
            box = (int(x * w), int(y * h), int((x + bw) * w), int((y + bh) * h))
            if box[2] > box[0] and box[3] > box[1]:
                out.append((str(it["name"]), box))
        return out
