"""gaze_real.py의 창(직원이 보는 책상 화면)에 쓰는 도구: 한글 글자, 책상 카메라. 로봇을 움직이지 않는다."""
import os, time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cams import desk_flip, fix_desk, is_url, open_cam

GREEN, WHITE, YELLOW = (0, 200, 0), (255, 255, 255), (0, 220, 255)
FONTS = ["/usr/share/fonts/truetype/nanum/NanumSquareB.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
         "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]     # 우분투에 기본으로 있음 (나눔이 없을 때)
_fonts = {}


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
    """책상 카메라(C270). shoot()은 최신 사진, live()는 화면용 한 장."""

    def __init__(self, cam):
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
