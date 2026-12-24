"""책상 카메라 화면을 보여주고, 물건을 3초 응시하면 "이걸 가져다드릴까요?" → 예/아니요.

python desk_select.py --setup    # 책상 사진에서 물건 위치를 드래그로 등록 (카메라 위치 바꿀 때마다)
python desk_select.py --calib    # 시선 보정 다시 하기
python desk_select.py            # 실행. ESC로 종료
"""
import json, os, sys, time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from eyetrax.utils.screen import get_screen_size
from common import DESK, FACE, MODELS, desk_flip, fix_desk, load_estimator, open_cam

ITEMS_FILE = os.path.join(MODELS, "desk_items.json")
DWELL = 3.0                # 물건은 3초 응시하면 선택
YES_HOLD = 1.5             # 예/아니요는 1.5초
GRACE = 0.4                # 시선이 잠깐(0.4초 이하) 벗어나도 타이머 유지
PAD = 60                   # 물건 칸을 화면에서 사방 60px 넓게 판정 (시선 오차 보정)
IGNORE = 1.0               # 화면 바뀐 직후 1초는 무시
FONT = "/usr/share/fonts/truetype/nanum/NanumSquareB.ttf"
WIN = "desk"
_fonts = {}


def texts(img, items):
    """한글 글자 쓰기. items = [(글자, (x, y), 크기, (B,G,R), 가운데정렬여부)]"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for s, (x, y), size, (b, g, r), center in items:
        f = _fonts.setdefault(size, ImageFont.truetype(FONT, size))
        if center:
            l, t, rr, bb = d.textbbox((0, 0), s, font=f)
            x, y = x - (rr - l) // 2, y - (bb - t) // 2
        d.text((x, y), s, font=f, fill=(r, g, b), stroke_width=3, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class Dwell:
    """같은 대상을 hold초 동안 보면 그 대상을 돌려준다. 짧은 이탈과 눈 깜빡임은 봐준다."""
    def __init__(self, hold):
        self.hold, self.t0 = hold, time.time()
        self.cand, self.since, self.away = None, 0.0, None

    def update(self, cur, blink):
        now = time.time()
        if now - self.t0 < IGNORE or blink:
            return None
        if cur is not None and cur == self.cand:
            self.away = None
        elif self.cand is not None and (self.away is None or now - self.away < GRACE):
            self.away = self.away or now                 # 잠깐 벗어남: 유지
        else:
            self.cand, self.since, self.away = cur, now, None
        if self.cand is not None and now - self.since >= self.hold:
            return self.cand
        return None

    def progress(self):
        if self.cand is None:
            return 0.0
        return min(1.0, (time.time() - self.since) / self.hold)


def read_desk(desk):
    for _ in range(5):                                   # 오래된 프레임 버리기
        desk.grab()
    ok, frame = desk.read()
    frame = fix_desk(frame, desk_flip())                 # 책상 카메라 뒤집기 설정 (models/desk_cam.json)
    if not ok:
        raise RuntimeError("책상 카메라 영상을 읽지 못했어요")
    return frame


def setup(desk):
    frame = read_desk(desk)
    print("물건마다 마우스로 네모를 그리고 SPACE/ENTER, 다 그렸으면 ESC")
    rois = cv2.selectROIs("setup", frame, showCrosshair=False)
    cv2.destroyWindow("setup")
    items = []
    for i, (x, y, w, h) in enumerate(rois):
        view = frame.copy()
        cv2.rectangle(view, (x, y), (x + w, y + h), (0, 200, 255), 3)
        cv2.imshow("setup", view)
        cv2.waitKey(300)
        name = input(f"{i+1}번 네모의 물건 이름: ").strip() or f"물건{i+1}"
        items.append({"name": name, "box": [int(x), int(y), int(w), int(h)]})
    cv2.destroyAllWindows()
    fh, fw = frame.shape[:2]
    with open(ITEMS_FILE, "w") as f:
        json.dump({"size": [fw, fh], "items": items}, f, ensure_ascii=False, indent=1)
    cv2.imwrite(os.path.join(MODELS, "desk_ref.jpg"), frame)
    print(f"{len(items)}개 저장: {ITEMS_FILE}")


def gaze_point(est, face):
    ok, frame = face.read()
    if not ok:
        raise RuntimeError("얼굴 카메라 영상을 읽지 못했어요")
    feat, blink = est.extract_features(frame)            # 내부에서 좌우반전
    if feat is None or blink:
        return None, blink
    x, y = est.predict(np.array([feat]))[0]
    return (int(x), int(y)), False


def hit(p, boxes):
    """시선 p가 들어간 칸 번호. 넓힌 칸이 겹치면 중심이 가장 가까운 칸."""
    if p is None:
        return None
    best, bd = None, 1e18
    for i, (a, b, c, d) in enumerate(boxes):
        if a - PAD <= p[0] <= c + PAD and b - PAD <= p[1] <= d + PAD:
            dist = (p[0] - (a + c) / 2) ** 2 + (p[1] - (b + d) / 2) ** 2
            if dist < bd:
                best, bd = i, dist
    return best


def ring(img, center, prog, r=40):
    cv2.circle(img, center, r, (60, 60, 60), 8)
    cv2.ellipse(img, center, (r, r), -90, 0, 360 * prog, (0, 255, 120), 8)


def pick_item(est, face, desk, items, fit, w, h):
    """책상 화면에서 물건을 DWELL초 응시하면 그 번호를 돌려준다."""
    s, ox, oy = fit
    boxes = [(int(ox + x * s), int(oy + y * s), int(ox + (x + bw) * s), int(oy + (y + bh) * s))
             for x, y, bw, bh in (it["box"] for it in items)]
    dw = Dwell(DWELL)
    while True:
        p, blink = gaze_point(est, face)
        cur = hit(p, boxes)
        done = dw.update(cur, blink)
        ok, frame = desk.read()
        frame = fix_desk(frame, desk_flip()) if ok else frame   # 책상 카메라 뒤집기 설정
        img = np.zeros((h, w, 3), np.uint8)
        if ok:
            fh, fw = frame.shape[:2]
            img[oy:oy + int(fh * s), ox:ox + int(fw * s)] = cv2.resize(frame, (int(fw * s), int(fh * s)))
        labels = [("보고 싶은 물건을 3초 동안 바라보세요", (w // 2, 40), 40, (255, 255, 255), True)]
        for i, (a, b, c, d) in enumerate(boxes):
            on = i == dw.cand
            cv2.rectangle(img, (a, b), (c, d), (0, 200, 255) if on else (200, 200, 200), 8 if on else 2)
            labels.append((items[i]["name"], (a + 8, b + 8), 32, (255, 255, 255), False))
            if on:
                ring(img, ((a + c) // 2, (b + d) // 2), dw.progress())
        if p is not None:
            cv2.circle(img, p, 14, (0, 0, 255), 3)          # 현재 시선 위치
        img = texts(img, labels)
        cv2.imshow(WIN, img)
        if cv2.waitKey(1) == 27:
            raise KeyboardInterrupt
        if done is not None:
            return done, frame if ok else None


def confirm(est, face, crop, w, h):
    """위쪽에 고른 물건 사진과 질문, 아래 왼쪽 '예' 오른쪽 '아니요'. 예면 True."""
    top, g = int(h * 0.42), 40
    boxes = [(g, top, w // 2 - g, h - g), (w // 2 + g, top, w - g, h - g)]
    names, colors = ["예", "아니요"], [(80, 200, 80), (80, 80, 220)]
    thumb = None
    if crop is not None and crop.size:
        k = min((top - 110) / crop.shape[0], w * 0.4 / crop.shape[1])
        thumb = cv2.resize(crop, (max(1, int(crop.shape[1] * k)), max(1, int(crop.shape[0] * k))))
    dw = Dwell(YES_HOLD)
    while True:
        p, blink = gaze_point(est, face)
        cur = hit(p, boxes)
        done = dw.update(cur, blink)
        img = np.full((h, w, 3), 30, np.uint8)
        if thumb is not None:
            th, tw = thumb.shape[:2]
            img[20:20 + th, (w - tw) // 2:(w - tw) // 2 + tw] = thumb
        labels = [("이걸 가져다드릴까요?", (w // 2, top - 45), 56, (255, 255, 255), True)]
        for i, (a, b, c, d) in enumerate(boxes):
            on = i == dw.cand
            cv2.rectangle(img, (a, b), (c, d), colors[i], 10 if on else 3)
            labels.append((names[i], ((a + c) // 2, (b + d) // 2 - 30), 110, (255, 255, 255), True))
            if on:
                ring(img, ((a + c) // 2, (b + d) // 2 + 90), dw.progress())
        if p is not None:
            cv2.circle(img, p, 14, (0, 0, 255), 3)
        img = texts(img, labels)
        cv2.imshow(WIN, img)
        if cv2.waitKey(1) == 27:
            raise KeyboardInterrupt
        if done is not None:
            return done == 0


def main():
    desk = open_cam(DESK)
    if "--setup" in sys.argv or not os.path.exists(ITEMS_FILE):
        setup(desk)
        if "--setup" in sys.argv:
            desk.release()
            return
    with open(ITEMS_FILE) as f:
        cfg = json.load(f)
    items, (fw, fh) = cfg["items"], cfg["size"]
    if not items:
        raise SystemExit("등록된 물건이 없어요. --setup으로 다시 등록하세요")

    est = load_estimator("--calib" in sys.argv)
    face = cv2.VideoCapture(FACE)                        # 보정 때와 같은 방식으로 연다
    w, h = get_screen_size()
    s = min(w / fw, h / fh)                              # 책상 영상을 화면에 꽉 차게(비율 유지)
    fit = (s, int((w - fw * s) / 2), int((h - fh * s) / 2))
    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        while True:
            i, frame = pick_item(est, face, desk, items, fit, w, h)
            x, y, bw, bh = items[i]["box"]
            crop = frame[y:y + bh, x:x + bw] if frame is not None else None
            if confirm(est, face, crop, w, h):
                print("선택:", items[i]["name"], flush=True)   # 다음 단계: 로봇으로 전송
            else:
                print("취소:", items[i]["name"], flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        face.release()
        desk.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
