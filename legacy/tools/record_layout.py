"""현재 인식 결과를 고정 배치 파일(config/static_layout.yaml)로 저장 — 검출기가 고장 나면 perception.detector: static.
  python tools/record_layout.py [--dry-run] [--out 경로]
"""
import sys

from _common import load, out_path, parser

from leash_arm.hw.static import save_layout
from leash_arm.perception import make_perception
from leash_arm.world import MockWorld


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cfg = load(a)
    out = out_path(a, cfg, cfg["perception"]["static_layout_file"])
    if a.dry_run:
        per = make_perception(cfg, MockWorld(cfg))
    else:
        cfg["perception"]["detector"] = "yolo_world"
        per = make_perception(cfg)
    scene = per.sense()
    if not scene.ok or not scene.objects:
        print("물체를 인식하지 못했습니다. 카메라·조명을 확인하세요.")
        return 1
    save_layout(scene, out)
    for o in scene.objects:
        print(f"  {o.id}: {[round(v) for v in o.pos]} yaw={o.yaw:.0f}" + (f" 날={o.tip_dir}" if o.tip_dir else ""))
    print(f"저장: {out} ({len(scene.objects)}개)")
    sharp_no_tip = [o.id for o in scene.objects if "sharp" in o.attrs and o.tip_dir is None]
    if sharp_no_tip:
        print(f"  ⚠ 날 방향을 모르는 물체: {sharp_no_tip} — 건네주기가 거부됩니다. 파일에 tip_dir을 직접 적으세요")
    return 0


if __name__ == "__main__":
    sys.exit(main())
