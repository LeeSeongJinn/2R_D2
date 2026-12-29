"""고른 물건으로 로봇에게 시킬 일과 그때의 말. 여기 없는 물건은 가져다준다. 로봇을 움직이지 않는다.

say    말로 부르는 예 (없으면 화면의 이름)
send   로봇 서버에 보내는 이름 (act.yaml fetch.items)     ask/go/done  확인 질문 / 출발할 때 / 끝났을 때의 말
hand   사람 앞에 섰을 때의 말
과자는 물건 찾기 모델이 아직 모른다. 책상 화면에서 정한 과자 자리(snack_spot.json)를 물건처럼 보여 주고, 말로는 자리가 없어도 부를 수 있다.
모델이 과자를 배우면 (desk_seg가 "과자"를 내면) 찾은 것을 쓰고 이 자리는 쓰지 않는다. 집어서 먹이는 방법은 fetch_server.py의 _snack에서 바꾼다.
"""
import json

SNACK = "과자"
POUR = {"say": "물", "send": "물 따르기", "ask": "물을 컵에 따라 드릴까요?", "go": "물을 컵에 따를게요", "done": "컵에 물을 따랐어요"}
FEED = {"send": "과자", "ask": "과자를 먹여 드릴까요?", "go": "과자를 가져올게요", "done": "과자를 드렸어요", "hand": "과자를 물고 살짝 당기면 놓아요"}
BY_LABEL = {"물통": POUR, "물병": POUR, "물": POUR, SNACK: FEED}
SPOT_R = 32              # 과자 자리의 크기 (카메라 화소)


def add(item: dict) -> dict:
    do = BY_LABEL.get(item["label"])
    return {**item, "do": do} if do else item


def spot_box(at) -> dict:
    """과자 자리 하나를 찾은 물건처럼. at: 카메라 화소 (u, v)."""
    u, v = int(at[0]), int(at[1])
    r = SPOT_R
    return {"label": SNACK, "name": "snack", "conf": 1.0, "box": [u - r, v - r, u + r, v + r], "poly": [[u - r, v - r], [u + r, v - r], [u + r, v + r], [u - r, v + r]]}


def load_spot(path):
    try:
        with open(path) as f:
            u, v = json.load(f)
        return [float(u), float(v)]
    except (OSError, ValueError, TypeError):
        return None
