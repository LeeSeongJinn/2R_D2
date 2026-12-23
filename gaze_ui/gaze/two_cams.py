import cv2

from common import FACE, DESK   # 카메라 이름으로 찾은 번호

def open_cam(i):
    c = cv2.VideoCapture(i, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return c

face, desk = open_cam(FACE), open_cam(DESK)
while True:
    ok1, a = face.read()
    ok2, b = desk.read()
    if ok1: cv2.imshow("face", a)
    if ok2: cv2.imshow("desk", b)
    if not (ok1 or ok2):
        print("두 카메라 모두 안 열려요. 번호를 확인하세요")
        break
    if cv2.waitKey(1) == 27:   # ESC로 종료
        break
face.release(); desk.release(); cv2.destroyAllWindows()