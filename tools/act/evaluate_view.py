"""배우지 않은 5회로 --view 모델을 채점한다. 이 스크립트는 로봇을 움직이지 않는다.
  venvs/act/bin/python tools/act/evaluate_view.py <pretrained_model 폴더>
  venvs/act/bin/python tools/act/evaluate_view.py --v1 <pretrained_model 폴더>     관절각을 배운 옛 모델을 같은 자로 잰다
1) 갑 위(닫기 2~4초 전)에서 앞으로 갈 길을 물어, 닫을 때 손끝이 녹화의 닫은 자리와 옆으로 몇 mm 다른지.
3) 합성 장면(offsets.py): 갑 위에서 3cm 벗어난 곳의 사진을 다시 그려 보여 줬을 때 벗어난 만큼 되돌아오는지, 닫는 자리가 얼마나 남는지.
2) 사진을 옆으로 민 것을 보여 줬을 때 답이 그만큼 따라 움직이는지: 사진을 보고 고치는 능력. 100%면 그대로 따라감.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import ROOT, _frame, settings, vectors, view_vectors  # noqa: E402
from offsets import Scene, places  # noqa: E402

SHIFT = 30          # 424x240 그림에서 민 픽셀


def follow(q, moves):
    """지금 관절각과 손끝 움직임들 → 손끝 위치들 (m)."""
    import cv2
    p, r = _frame(q)
    out = []
    for d in moves:
        p, r = p + r @ d[:3], r @ cv2.Rodrigues(np.float64(d[3:6]))[0]
        out.append(p)
    return np.array(out)


def main(path: str, old: bool) -> int:
    import cv2
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    torch.set_num_threads(2)
    c = settings()
    sp = json.loads((ROOT / c["out"] / "split.json").read_text(encoding="utf-8"))
    net = ACTPolicy.from_pretrained(path).eval().cuda()
    pre, post = make_pre_post_processors(net.config, pretrained_path=path)
    w, h = c["image_wh"]

    def ask(bgr, state, q):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = {"observation.images.wrist": torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255, "observation.state": torch.tensor(state)[None]}
        with torch.inference_mode():
            a = post(net.predict_action_chunk(pre(x))).cpu().numpy()[0]
        return (np.array([_frame(np.radians(v[:6]))[0] for v in a]) if old else follow(q, a)), a[:, 6]

    for name in ("val", "train"):
        side, up, late, got, want, back, left = [], [], [], [], [], [], []
        for e in sp[name][:5] if name == "train" else sp[name]:
            d = ROOT / c["raw"] / sp["source"][e]["name"]
            rows = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()]
            files = sorted((d / "frames").glob("*.jpg"))
            k = json.loads((d / "meta.json").read_text(encoding="utf-8"))["camera_K"]
            state = (vectors(rows, c) if old else view_vectors(rows))[0]
            s = next(i for i, r in enumerate(rows) if r["grip_cmd"] == "close")
            goal = _frame(np.radians(rows[s]["joint"]))[0]
            for i in range(max(0, s - 40), s - 19, 5):
                q = np.radians(rows[i]["joint"])
                im = cv2.resize(cv2.imread(str(files[i])), (w, h), interpolation=cv2.INTER_AREA)
                tips, grip = ask(im, state[i], q)
                shut = np.flatnonzero(grip < 0.5)
                n = int(shut[0]) if len(shut) else min(s - i, len(tips)) - 1
                side.append(np.linalg.norm((tips[n] - goal)[:2]) * 1000)
                up.append((tips[n] - goal)[2] * 1000)
                late.append((i + n + 1 - s) / c["fps"])
                p, r = _frame(q)
                for dx, dy in ((SHIFT, 0), (-SHIFT, 0), (0, SHIFT), (0, -SHIFT)):
                    moved = cv2.warpAffine(im, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
                    # 카메라는 손끝과 거의 같은 방향을 본다. 티슈까지 거리는 손끝 높이 - 닫은 높이 + 카메라가 손끝보다 물러난 만큼
                    depth = p[2] - goal[2] + 0.213 - _hand()[2, 3] / 1000
                    true = r @ _hand()[:3, :3] @ np.array([dx * 2 / k[0][0], dy * 2 / k[1][1], 0]) * depth
                    t, _ = ask(moved, state[i], q)
                    m = min(n, len(t) - 1)
                    got.append((t[m] - tips[m])[:2] * 1000)
                    want.append(true[:2] * 1000)
            sc = Scene(d, c)
            can, box = places(sc, c), sc.box()
            for i in can[:: max(1, len(can) // 3)][:3]:
                q = np.radians(sc.rows[i]["joint"])
                st = np.float32([0, 1]) if not old else vectors(sc.rows, c)[0][i]
                for a in np.arange(4) * np.pi / 2 + 0.4:
                    off = 0.03 * np.array([np.cos(a), np.sin(a)])
                    if old:                                    # 옛 모델은 관절값도 벗어난 자세로 준다
                        from bedside_core.safety.joint_path import line
                        from convert import _links
                        q2 = line(q, _frame(q)[0] + np.r_[off, 0], _links())
                        if q2 is None:
                            continue
                        q2 = q2[-1]
                        st = np.float32([*np.degrees(q2), st[6]])
                    else:
                        q2 = q
                    t, grip = ask(sc.draw(i, off, box), st, q2)
                    t = t + (0 if old else np.r_[off, 0])
                    shut = np.flatnonzero(grip < 0.5)
                    end = t[int(shut[0]) if len(shut) else -1]
                    miss = (end - sc.tip[sc.shut][0])[:2]
                    left.append(np.linalg.norm(miss) * 1000)
                    back.append(1 - miss @ off / (off @ off))
        g, t = np.array(got), np.array(want)
        print(f"{'안 배운 회' if name == 'val' else '배운 회'}: 닫는 자리 옆 오차 중간 {np.median(side):.0f} 95% {np.percentile(side, 95):.0f} 최대 {max(side):.0f}mm, "
              f"높이 {np.median(up):+.0f}mm, 닫는 때 {np.median(late):+.1f}초, 사진을 {np.linalg.norm(t, axis=1).mean():.0f}mm 밀면 답이 {(g * t).sum() / (t * t).sum() * 100:.0f}% 따라감\n"
              f"    3cm 벗어난 합성 장면 {len(left)}개: {np.median(back) * 100:.0f}% 되돌아옴, 닫는 자리 남은 오차 중간 {np.median(left):.0f} 95% {np.percentile(left, 95):.0f}mm", flush=True)
    return 0


def _hand():
    return np.load(ROOT / "ros2_ws/src/bedside_robot/handover/config/flange_to_cam.npy")


if __name__ == "__main__":
    sys.exit(main(sys.argv[-1], "--v1" in sys.argv))
