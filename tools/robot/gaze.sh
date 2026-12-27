#!/usr/bin/env bash
# 로봇 PC에서: 책상 위 실제 물건 시선 → gaze 노드 ("저거 줘"). 로봇을 움직이지 않는다 (보는 물건 이름과 시선 직선만 보낸다).
#   tools/robot/gaze.sh            start.sh(gaze 노드 포함)를 켠 뒤 다른 터미널에서. 처음에 책상 가운데 점(5번)을 보게 해서 맞춘다
#   tools/robot/gaze.sh --no-align 맞추기 건너뛰기
#   tools/robot/gaze.sh --calib    사람이 바뀌어 9점 보정을 다시 할 때 (그 뒤 그대로 보내기 시작)
# 엔진 gazetorch_vit(GPU, 2026-12-24 팀 선정), 물건 찾기는 학습한 RF-DETR (gaze_ui/web/desk_seg.py). 얼굴 영상은 저장하지 않는다.
# 책상 영상: perception.yaml desk.url의 다른 PC 카메라 (토큰은 .env의 GAZE_CAM_TOKEN). 얼굴 카메라: GAZE_FACE_CAM 또는 이 PC 웹캠
cd "$(dirname "$0")/../.." || exit 1
ROOT="$PWD"

# 가상환경: GAZE_ENV → ~/gaze_gpu_env. gazetorch_vit에는 torch(GPU), timm 1.x, scikit-image가 필요하다
ENV="${GAZE_ENV:-$HOME/gaze_gpu_env}"
[ -x "$ENV/bin/python" ] || { echo "시선 가상환경이 없어요: $ENV (GAZE_ENV로 정하거나 gaze_ui/README.md 'GPU 노트북' 절)"; exit 1; }
"$ENV/bin/python" - <<'PY' || exit 1
import importlib.util as u, sys
miss = [m for m in ("torch", "timm", "skimage", "cv2") if u.find_spec(m) is None]
if miss:
    sys.exit("시선 가상환경에 없는 패키지: " + ", ".join(miss) + "  (timm은 1.x. 0.3.2면 gazetorch_vit가 안 켜진다)")
import timm, torch
if int(timm.__version__.split(".")[0]) < 1:
    sys.exit(f"timm {timm.__version__}: gazetorch_vit에는 1.x가 필요해요 (timm==1.0.32)")
if not torch.cuda.is_available():
    print("경고: GPU를 못 찾았어요. CPU로는 초당 3~4장이라 시선이 느려요", flush=True)
PY

# 책상 영상 주소와 토큰 (.env 값은 화면에 찍지 않는다)
if [ -z "${GAZE_DESK_CAM:-}" ]; then
  url="$("$ENV/bin/python" -c "import yaml;print(yaml.safe_load(open('ros2_ws/src/bedside_perception/config/perception.yaml'))['desk']['url'])" 2>/dev/null)"
  [ -n "$url" ] || { echo "책상 카메라 주소가 없어요 (perception.yaml desk.url 또는 GAZE_DESK_CAM)"; exit 1; }
  export GAZE_DESK_CAM="${url%.jpg}.mjpg"
fi
if [ -z "${GAZE_CAM_TOKEN:-}" ] && [ -f .env ]; then
  GAZE_CAM_TOKEN="$(grep -m1 '^GAZE_CAM_TOKEN=' .env | cut -d= -f2-)"
  export GAZE_CAM_TOKEN
fi
echo "책상 영상: $GAZE_DESK_CAM"

# 책상 점과 이 엔진의 보정이 없으면 먼저 하라고 알린다 (9점 보정은 설치할 때 한 번)
M="$ROOT/gaze_ui/gaze/models"
case " $* " in *" --setup "*|*" --calib "*) ;; *)
  if [ ! -f "$M/gaze_real_setup.json" ] || [ ! -f "$M/gaze_real_model_gazetorch_vit.pkl" ]; then
    echo "책상 점이나 시선 보정이 없어요. 먼저 한 번: tools/robot/gaze.sh --setup --calib"
    exit 1
  fi ;;
esac

export GAZE_ENV="$ENV"
exec gaze_ui/run_real.sh --engine gazetorch_vit --seg rfdetr --publish http://127.0.0.1:8766 "$@"
