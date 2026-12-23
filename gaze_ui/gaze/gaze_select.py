import random, sys, time
from collections import deque
import cv2
import numpy as np
from eyetrax.utils.screen import get_screen_size
from common import FACE as CAM, load_estimator   # 좌우반전 + 보정 공용

HOLD, RATIO = 1.5, 0.8     # 1.5초 동안 80% 이상 같은 칸이면 선택
ITEMS = ["GLASSES", "WATER", "TISSUE", "NURSE"]
WIN = "gaze"

def boxes(n, w, h):        # 2개면 좌우, 4개면 2x2
    rows, g = (1 if n == 2 else 2), 40
    bw, bh = w // 2, h // rows
    return [(c*bw+g, r*bh+g, (c+1)*bw-g, (r+1)*bh-g)
            for r in range(rows) for c in range(2)][:n]

def choose(est, cap, labels, title, w, h, target=None):
    """응시로 고른 칸 번호를 반환. ESC는 종료."""
    bs, hist, start = boxes(len(labels), w, h), deque(), time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("웹캠 영상을 읽지 못했어요")
        now, cur = time.time(), None
        feat, blink = est.extract_features(frame)
        if feat is not None and not blink:
            x, y = est.predict(np.array([feat]))[0]
            for i, (a, b, c, d) in enumerate(bs):
                if a <= x <= c and b <= y <= d:
                    cur = i
        if now - start > 1.0 and not blink:   # 화면 전환 직후 1초는 무시
            hist.append((now, cur))
        while hist and now - hist[0][0] > HOLD:
            hist.popleft()
        img = np.full((h, w, 3), 40, np.uint8)
        for i, (a, b, c, d) in enumerate(bs):
            color = (0, 200, 255) if i == cur else (120, 120, 120)
            cv2.rectangle(img, (a, b), (c, d), color, 8 if i == cur else 3)
            if i == target:
                cv2.circle(img, ((a+c)//2, (b+d)//2 + 70), 20, (0, 255, 0), -1)
            cv2.putText(img, labels[i], (a+40, (b+d)//2), 0, 2, (255,)*3, 4)
        cv2.putText(img, title, (40, 32), 0, 1, (255,)*3, 2)
        cv2.imshow(WIN, img)
        if cv2.waitKey(1) == 27:
            raise KeyboardInterrupt
        if len(hist) >= 8 and hist[-1][0] - hist[0][0] > HOLD * 0.9:
            votes = [i for _, i in hist if i is not None]
            if votes:
                best = max(set(votes), key=votes.count)
                if votes.count(best) >= RATIO * len(hist):
                    return best

def main():
    est = load_estimator("--calib" in sys.argv)
    w, h = get_screen_size()
    cap = cv2.VideoCapture(CAM)
    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        if "--test" in sys.argv:              # 초록 점이 있는 칸 보기 20번
            hit = 0
            for n in range(20):
                t = random.randrange(4)
                hit += choose(est, cap, ITEMS, f"TEST {n+1}/20", w, h, t) == t
            print(f"정확도: {hit}/20")
            return
        while True:
            i = choose(est, cap, ITEMS, "LOOK AT ONE", w, h)
            if ITEMS[i] == "NURSE":           # 호출은 확인 없이 바로
                print("간호사 호출", flush=True)
            elif choose(est, cap, ["YES", "NO"], ITEMS[i] + "?", w, h) == 0:
                print("선택:", ITEMS[i], flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
