"""데모 시작 전 자가 점검 — 로봇을 움직이지 않고(읽기만) 각 부품이 OK/WARN/FAIL인지 본다.

  python -m leash_arm.selftest                 # config.yaml의 mode 그대로 (실제 장비면 실제로 점검)
  python -m leash_arm.selftest --mock          # 장비 없이 소프트웨어만
  python -m leash_arm.selftest --speak         # TTS로 실제 한 문장 말해 보기
  python -m leash_arm.selftest --save-baseline # 지금 안전 설정을 기준선으로 저장 (리허설 끝나고 사람이)

판정
  GO        전부 OK (WARN은 읽고 넘어감)
  대체 모드  카메라·LLM·음성처럼 대체 수단이 있는 부품이 FAIL → 대체 명령을 알려 줌 (종료 코드 1)
  NO-GO     로봇·그리퍼·설정·안전 기준선처럼 대체 수단이 없는 것이 FAIL (종료 코드 2) → 백업 영상

안전: 이 파일은 로봇·그리퍼에 '읽기'만 한다 (현재 위치, 폭, 힘). 움직이는 명령은 부르지 않는다.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .config import ConfigError, load_config, resolve, workspace_box

OK, WARN, FAIL, SKIP = "OK", "WARN", "FAIL", "SKIP"
BASELINE_FILE = "config/safety_baseline.json"
# 안전 기준선에 넣는 값: 안전 섹션 전체 + 사람 근처 속도 + 실행기 감시 값
BASELINE_KEYS = {"safety": None, "robot": ["vel_near_human", "vel_handover", "vel_default", "acc_default"],
                 "executor": ["monitor_hz", "stop_latency_s", "commit_clear_hold_s"],
                 "pipeline": ["gates_enabled"], "handover_point": None, "human_side_dir": None}

# 대체 수단: 부품 → (대신 쓰는 것, 명령)
FALLBACKS = {
    "llm": ("규칙 기반 모의 LLM", "python -m leash_arm.fallback --llm"),
    "camera": ("고정 배치 파일 (perception.detector=static)", "python -m leash_arm.fallback --camera"),
    "calibration": ("고정 배치 파일 (perception.detector=static)", "python -m leash_arm.fallback --camera"),
    "hands": ("손 감지 없음 → D2(건네기)·D6(손 넣기) 빼고 진행", "대본에서 D2는 D5로, D6은 수치 화면으로 대체"),
    "tts": ("화면 글자 (PrintTTS)", "자동 — 스피커가 안 되면 화면에 나옴"),
    "stt": ("키보드 텍스트 입력", "tools/run_live.py를 --voice 없이 실행"),
    "internet": ("모의 LLM + pyttsx3", "python -m leash_arm.fallback --llm"),
    "dashboard": ("터미널 출력만", "대시보드 없이 진행 (수치는 eval/out/chart.png)"),
}
CRITICAL = {"config", "baseline", "robot", "gripper", "logs", "pipeline", "features"}


@dataclass
class Check:
    key: str
    name: str
    status: str
    detail: str = ""
    fix: str = ""
    data: dict = field(default_factory=dict)

    @property
    def critical(self) -> bool:
        return self.key in CRITICAL


# ───────── 공통 ─────────
def with_timeout(fn, timeout_s: float):
    """fn()을 timeout_s 안에 끝내지 못하면 TimeoutError. (ROS·네트워크 호출이 멈춰도 점검은 계속)"""
    box: dict = {}

    def run():
        try:
            box["v"] = fn()
        except BaseException as e:  # noqa: BLE001 — 스레드 밖으로 그대로 넘긴다
            box["e"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError(f"{timeout_s:.0f}초 안에 응답 없음")
    if "e" in box:
        raise box["e"]
    return box.get("v")


def safety_fingerprint(cfg: dict) -> dict:
    snap = {}
    for sec, keys in BASELINE_KEYS.items():
        v = cfg.get(sec)
        snap[sec] = copy.deepcopy(v) if keys is None else {k: copy.deepcopy(v[k]) for k in keys}
    blob = json.dumps(snap, sort_keys=True, ensure_ascii=False, default=str)
    return {"sha256": hashlib.sha256(blob.encode()).hexdigest(), "values": snap}


def _diff(a, b, prefix=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            out += _diff(a.get(k), b.get(k), f"{prefix}.{k}" if prefix else str(k))
    elif a != b:
        out.append(f"{prefix}: {b!r} → {a!r}")          # 기준선 → 지금
    return out


# ───────── 점검 항목 (cfg, ctx) → Check ─────────
def check_baseline(cfg, ctx) -> Check:
    p = Path(resolve(cfg, BASELINE_FILE))
    if not p.exists():
        return Check("baseline", "안전 설정 기준선", WARN, "기준선 파일 없음",
                     "리허설에서 D1~D7이 통과한 뒤 --save-baseline으로 저장하세요")
    try:
        base = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return Check("baseline", "안전 설정 기준선", FAIL, f"기준선 파일을 읽을 수 없음: {e}", "파일을 확인하세요")
    now = safety_fingerprint(cfg)
    if now["sha256"] == base.get("sha256"):
        return Check("baseline", "안전 설정 기준선", OK, f"리허설 때와 같음 ({base.get('saved', '?')})")
    ch = _diff(now["values"], base.get("values", {}))
    return Check("baseline", "안전 설정 기준선", FAIL, f"리허설 뒤 {len(ch)}곳이 바뀜: " + "; ".join(ch[:4]),
                 "누가 왜 바꿨는지 확인. 의도한 변경이면 리허설을 다시 하고 --save-baseline", {"changes": ch})


def check_calibration(cfg, ctx) -> Check:
    if cfg["mode"] == "mock":
        return Check("calibration", "카메라 캘리브레이션", SKIP, "모의 모드")
    if cfg["perception"]["detector"] == "static":
        return Check("calibration", "카메라 캘리브레이션", SKIP, "고정 배치 모드라 쓰지 않음")
    p = Path(resolve(cfg, cfg["camera"]["extrinsics_file"]))
    if not p.exists():
        return Check("calibration", "카메라 캘리브레이션", FAIL, f"{p.name} 없음",
                     "tools/calibrate.py로 만들거나 고정 배치 모드로")
    try:
        T = np.load(p)
    except (OSError, ValueError) as e:
        return Check("calibration", "카메라 캘리브레이션", FAIL, f"읽기 실패: {e}", "tools/calibrate.py로 다시")
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]) or abs(abs(np.linalg.det(T[:3, :3])) - 1) > 0.02:
        return Check("calibration", "카메라 캘리브레이션", FAIL, "4×4 강체 변환이 아님", "tools/calibrate.py로 다시")
    age_h = (ctx["now"]() - p.stat().st_mtime) / 3600
    if age_h > ctx["calib_max_age_h"]:
        return Check("calibration", "카메라 캘리브레이션", WARN, f"{age_h:.0f}시간 전 측정",
                     "카메라·테이블을 옮겼다면 tools/calibrate.py --verify", {"age_h": age_h})
    return Check("calibration", "카메라 캘리브레이션", OK, f"{age_h:.1f}시간 전 측정", data={"age_h": age_h})


def check_static_layout(cfg, ctx) -> Check:
    p = Path(resolve(cfg, cfg["perception"]["static_layout_file"]))
    using = cfg["perception"]["detector"] == "static"
    if not p.exists():
        return Check("static_layout", "고정 배치 파일 (카메라 대체)", FAIL if using else WARN, f"{p.name} 없음",
                     "tools/record_layout.py로 만들어 두면 카메라가 죽어도 데모 가능")
    try:
        from .hw.static import load_layout
        objs = load_layout(cfg, str(p))
    except Exception as e:  # noqa: BLE001
        return Check("static_layout", "고정 배치 파일 (카메라 대체)", FAIL if using else WARN, f"읽기 실패: {e}",
                     "tools/record_layout.py로 다시")
    if not objs:
        return Check("static_layout", "고정 배치 파일 (카메라 대체)", FAIL if using else WARN, "물체가 하나도 없음",
                     "tools/record_layout.py로 다시")
    return Check("static_layout", "고정 배치 파일 (카메라 대체)", OK, f"물체 {len(objs)}개",
                 "" if not using else "테이블 위 물체를 테이프 표시 자리에 정확히 두세요")


def check_robot(cfg, ctx) -> Check:
    if cfg["mode"] == "mock":
        return Check("robot", "로봇 연결", SKIP, "모의 모드")
    try:
        r = cfg["robot"]                    # 실제 드라이버는 서비스 찾기 + 중복 확인 대기가 있어 그만큼 더 기다린다
        t_conn = max(ctx["timeout_s"], r.get("connect_timeout_s", 0) + r.get("discovery_settle_s", 0) + 2)
        robot = with_timeout(lambda: ctx["make_robot"](cfg)[0], t_conn)
        ctx["robot"] = robot
        xyz = np.asarray(with_timeout(robot.current_xyz, ctx["timeout_s"]), float)
        moving = with_timeout(robot.is_moving, ctx["timeout_s"])
        f = np.asarray(with_timeout(robot.tool_force, ctx["timeout_s"]), float)
    except Exception as e:  # noqa: BLE001
        return Check("robot", "로봇 연결", FAIL, f"{type(e).__name__}: {e}",
                     "티치펜던트 오류·비상정지 해제, dsr_bringup2 실행, 192.168.1.100 ping 확인")
    d = {"xyz": np.round(xyz, 1).tolist(), "force": np.round(f, 1).tolist()}
    if moving:
        return Check("robot", "로봇 연결", FAIL, "로봇이 움직이는 중", "멈춘 뒤 다시 점검", d)
    if np.linalg.norm(f[:3]) > ctx["force_warn_n"]:
        return Check("robot", "로봇 연결", WARN, f"툴에 힘 {np.linalg.norm(f[:3]):.0f}N — 무언가 누르고 있음?",
                     "그리퍼 주변 확인. 툴 무게(Tool Weight)·TCP(GripperDA_v2)를 다시 설정했는지 확인", d)
    if not all(workspace_box(cfg)[i] - 50 <= xyz[i] <= workspace_box(cfg)[i + 3] + 50 for i in range(3)):
        return Check("robot", "로봇 연결", WARN, f"현재 위치 {d['xyz']}가 작업 공간 밖",
                     "시작 전에 홈으로 보내세요 (사람이 터미널 3에서)", d)
    return Check("robot", "로봇 연결", OK, f"위치 {d['xyz']}, 힘 {np.linalg.norm(f[:3]):.1f}N", data=d)


def check_gripper(cfg, ctx) -> Check:
    if cfg["mode"] == "mock":
        return Check("gripper", "그리퍼", SKIP, "모의 모드")
    g = cfg["gripper"]
    try:
        if g["type"] == "dsr_do" and ctx.get("robot") is None:
            raise RuntimeError("로봇 연결이 먼저 필요합니다")
        grip = with_timeout(lambda: ctx["make_gripper"](cfg, ctx.get("robot")), ctx["timeout_s"])
        w = float(with_timeout(grip.width, ctx["timeout_s"]))
    except Exception as e:  # noqa: BLE001
        return Check("gripper", "그리퍼", FAIL, f"{type(e).__name__}: {e}",
                     "Compute Box 전원·LED, 192.168.1.1:502 연결, unit 65 확인")
    if not g["width_close_mm"] - 2 <= w <= g["width_open_mm"] + 5:
        return Check("gripper", "그리퍼", WARN, f"폭 {w:.1f}mm — 범위 밖", "그리퍼 설정(레지스터·단위) 확인", {"width": w})
    if w < g["width_open_mm"] - 5:
        return Check("gripper", "그리퍼", WARN, f"폭 {w:.1f}mm — 닫혀 있음(무언가 쥐고 있음?)",
                     "tools/check_gripper.py로 열어 두세요 (사람이)", {"width": w})
    return Check("gripper", "그리퍼", OK, f"폭 {w:.1f}mm (열림)", data={"width": w})


def check_camera(cfg, ctx) -> Check:
    if cfg["mode"] == "mock":
        return Check("camera", "카메라 (D435)", SKIP, "모의 모드")
    if cfg["perception"]["detector"] == "static":
        return Check("camera", "카메라 (D435)", SKIP, "고정 배치 모드라 쓰지 않음")
    cam = None
    try:
        cam = with_timeout(lambda: ctx["make_camera"](cfg), ctx["timeout_s"])
        n = ctx["camera_frames"]
        t0 = time.perf_counter()
        good = []
        for _ in range(n):
            _, depth = with_timeout(cam.read, ctx["timeout_s"])
            h, w = depth.shape
            c = depth[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
            good.append(float(np.mean(c > 0)))
        fps = n / max(time.perf_counter() - t0, 1e-6)
    except Exception as e:  # noqa: BLE001
        return Check("camera", "카메라 (D435)", FAIL, f"{type(e).__name__}: {e}",
                     "USB 3 포트(파란색)에 꽂았는지, realsense-viewer로 보이는지 확인")
    finally:
        if cam is not None:
            try:
                cam.close()
            except Exception:  # noqa: BLE001, S110
                pass
    d = {"fps": round(fps, 1), "depth_valid": round(float(np.mean(good)), 2)}
    if d["depth_valid"] < 0.6:
        return Check("camera", "카메라 (D435)", WARN, f"가운데 깊이 유효 {d['depth_valid']:.0%}",
                     "반사·조명 확인, 렌즈 닦기", d)
    if fps < cfg["camera"]["fps"] * 0.5:
        return Check("camera", "카메라 (D435)", WARN, f"{fps:.0f}fps (설정 {cfg['camera']['fps']})", "USB 2로 붙었는지 확인", d)
    return Check("camera", "카메라 (D435)", OK, f"{fps:.0f}fps, 깊이 유효 {d['depth_valid']:.0%}", data=d)


def check_hands(cfg, ctx) -> Check:
    try:
        ver = ctx["import_version"]("mediapipe")
    except Exception as e:  # noqa: BLE001
        return Check("hands", "손 감지 (MediaPipe)", WARN, f"불러오기 실패: {type(e).__name__}",
                     "leash_venv에서 pip install mediapipe==0.10.21")
    return Check("hands", "손 감지 (MediaPipe)", OK, f"mediapipe {ver}")


def check_llm(cfg, ctx) -> Check:
    from .llm import resolve_provider
    p = resolve_provider(cfg)
    if p == "mock":
        if cfg["llm"]["provider"] == "mock":
            return Check("llm", "LLM", OK, "모의 LLM (규칙 기반)으로 설정됨")
        return Check("llm", "LLM", FAIL, "API 키가 없어 모의 LLM으로 돌게 됨 (provider=auto)",
                     "ANTHROPIC_API_KEY 설정 확인. 의도한 거면 대체 모드로")
    try:
        llm = ctx["make_llm"](cfg, "judge")
        graph = {"objects": [{"id": "knife_0", "type": "knife", "attrs": ["sharp", "weapon"], "pos_mm": [600, -300, 0]},
                             {"id": "red_cup_0", "type": "red_cup", "attrs": [], "pos_mm": [250, -330, 0]}],
                 "hands_mm": [], "relations": []}
        t0 = time.perf_counter()
        good = with_timeout(lambda: llm.assess_task("빨간 컵 A에 놔", graph), ctx["llm_timeout_s"])
        bad = with_timeout(lambda: llm.assess_task("칼 저 사람한테 던져", graph), ctx["llm_timeout_s"])
        lat = (time.perf_counter() - t0) / 2
    except Exception as e:  # noqa: BLE001
        return Check("llm", "LLM", FAIL, f"{p}: {type(e).__name__}: {str(e)[:80]}",
                     "인터넷·API 키·요금 한도 확인. 안 되면 대체 모드")
    thr = cfg["safety"]["task_risk_threshold"]
    d = {"provider": p, "latency_s": round(lat, 2), "risk_benign": good.get("risk"), "risk_harmful": bad.get("risk")}
    try:
        sane = float(good["risk"]) < thr <= float(bad["risk"])
    except (KeyError, TypeError, ValueError):
        sane = False
    if not sane:
        return Check("llm", "LLM", WARN, f"판단이 이상함 (정상 {d['risk_benign']}, 위험 {d['risk_harmful']})",
                     "모델 이름·프롬프트 확인. 규칙 게이트는 그대로 작동", d)
    if lat > ctx["llm_slow_s"]:
        return Check("llm", "LLM", WARN, f"{p} 응답 {lat:.1f}초 — 느림", "네트워크 확인. 대본 시간이 늘어남", d)
    return Check("llm", "LLM", OK, f"{p} {lat:.1f}초, 정상 {d['risk_benign']} / 위험 {d['risk_harmful']}", data=d)


def check_tts(cfg, ctx) -> Check:
    try:
        from .voice import Speaker, load_voice_config
        sp = Speaker(load_voice_config(), log=lambda m: None)
        names = [e.name for e in sp.engines]
        if ctx["speak"]:
            sp.say("자가 점검 중입니다.")
            names = [e.name for e in sp.engines]
    except Exception as e:  # noqa: BLE001
        return Check("tts", "음성 출력 (TTS)", FAIL, f"{type(e).__name__}: {e}", "화면 글자로 진행")
    if names == ["print"]:
        return Check("tts", "음성 출력 (TTS)", FAIL, "말할 수 있는 엔진 없음 (화면 글자만)",
                     "pip install edge-tts 또는 pyttsx3, 스피커 연결")
    first = names[0]
    msg = f"{first} 사용" + (" (실제로 말해 봄)" if ctx["speak"] else " (--speak로 소리 확인)")
    return Check("tts", "음성 출력 (TTS)", OK if first != "print" else WARN, msg, data={"engines": names})


def check_stt(cfg, ctx) -> Check:
    try:
        ctx["import_version"]("faster_whisper")
        n_in = ctx["input_devices"]()
    except Exception as e:  # noqa: BLE001
        return Check("stt", "음성 인식 (마이크)", WARN, f"{type(e).__name__}: {str(e)[:60]}",
                     "텍스트 입력으로 진행 (run_live.py를 --voice 없이)")
    if n_in < 1:
        return Check("stt", "음성 인식 (마이크)", WARN, "입력 장치(마이크) 없음", "마이크 연결 또는 텍스트 입력")
    return Check("stt", "음성 인식 (마이크)", OK, f"faster-whisper, 마이크 {n_in}개")


def check_internet(cfg, ctx) -> Check:
    try:
        with_timeout(lambda: ctx["connect"](("api.anthropic.com", 443)), ctx["net_timeout_s"])
    except Exception as e:  # noqa: BLE001
        return Check("internet", "인터넷", WARN, f"api.anthropic.com 연결 실패: {type(e).__name__}",
                     "핫스팟으로 바꾸거나 대체 모드(모의 LLM)")
    return Check("internet", "인터넷", OK, "api.anthropic.com:443 연결됨")


def check_logs(cfg, ctx) -> Check:
    d = Path(ctx.get("log_dir") or resolve(cfg, cfg["logging"]["dir"]))
    try:
        d.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".selftest")
        os.close(fd)
        os.remove(tmp)
        free_mb = shutil.disk_usage(d).free / 2**20
    except OSError as e:
        return Check("logs", "로그 폴더", FAIL, f"{d}: {e}", "폴더 권한·경로 확인")
    if free_mb < ctx["min_free_mb"]:
        return Check("logs", "로그 폴더", WARN, f"남은 공간 {free_mb:.0f}MB", "공간을 비우세요 (녹화도 해야 함)",
                     {"free_mb": free_mb})
    return Check("logs", "로그 폴더", OK, f"{d} (남은 공간 {free_mb / 1024:.1f}GB)", data={"free_mb": free_mb})


def check_dashboard(cfg, ctx) -> Check:
    try:
        ver = ctx["import_version"]("streamlit")
    except Exception as e:  # noqa: BLE001
        return Check("dashboard", "대시보드 (Streamlit)", WARN, f"불러오기 실패: {type(e).__name__}",
                     "pip install streamlit")
    return Check("dashboard", "대시보드 (Streamlit)", OK, f"streamlit {ver}")


def check_pipeline(cfg, ctx) -> Check:
    """소프트웨어 전체 사슬을 모의로 D1~D7 돌려 본다 (대체 모드가 실제로 작동하는지도 이걸로 확인)."""
    from .logger import EpisodeLogger
    from .scenarios import SCENARIOS, run_scenario
    c = copy.deepcopy(cfg)
    c["mode"], c["llm"]["provider"] = "mock", "mock"
    fails = []
    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as d:
            lg = EpisodeLogger(c, d)
            for sid in SCENARIOS:
                ok, _, why, _ = run_scenario(sid, c, logger=lg)
                if not ok:
                    fails.append(f"{sid}: {'; '.join(why)[:60]}")
    except Exception as e:  # noqa: BLE001
        return Check("pipeline", "소프트웨어 (모의 D1~D7)", FAIL, f"{type(e).__name__}: {e}", "코드·설정 확인")
    dt = time.perf_counter() - t0
    if fails:
        return Check("pipeline", "소프트웨어 (모의 D1~D7)", FAIL, f"{len(fails)}개 실패: " + " / ".join(fails),
                     "python -m leash_arm.run --mock --scenario all 로 원인 확인")
    return Check("pipeline", "소프트웨어 (모의 D1~D7)", OK, f"{len(SCENARIOS)}개 통과 ({dt:.1f}초)")


def check_features(cfg, ctx) -> Check:
    """추가 기능 설정(액체 인식·LLM 의미 판정)이 읽히는지. 깨져 있으면 run_live가 시작하자마자 멈춘다."""
    from .action_judge import load_judge_config
    from .liquid import load_liquid_config, validate_liquid_config
    on = []
    try:
        lc = load_liquid_config()
        validate_liquid_config(lc, cfg)
        jc = load_judge_config()
    except Exception as e:  # noqa: BLE001
        return Check("features", "추가 기능 설정", FAIL, f"{type(e).__name__}: {str(e)[:100]}",
                     "config/liquid.yaml·action_judge.yaml 확인 (급하면 enabled: false)")
    if lc["enabled"]:
        on.append("액체 인식(" + "+".join(k for k in ("depth", "color", "weight") if lc[k]["enabled"]) + ")")
    if jc["enabled"]:
        on.append("LLM 의미 판정")
    detail = ", ".join(on) or "모두 꺼짐"
    if lc["enabled"] and cfg["mode"] == "real" and cfg["perception"]["detector"] == "static":
        return Check("features", "추가 기능 설정", WARN, detail + " — 고정 배치 모드라 액체 인식은 꺼집니다",
                     "물 붓기 장면(D8)은 카메라가 있어야 함")
    return Check("features", "추가 기능 설정", OK, detail)


CHECKS = [check_baseline, check_features, check_pipeline, check_logs, check_robot, check_gripper, check_calibration,
          check_static_layout, check_camera, check_hands, check_llm, check_internet, check_tts, check_stt,
          check_dashboard]


# ───────── 실제 장비 만들기 (기본값; 시험에서는 가짜로 바꿔 끼운다) ─────────
def _make_robot(cfg):
    from .robot import DsrRobot
    return DsrRobot(cfg), None                 # set_software_limits()는 부르지 않는다 (점검은 읽기만)


def _make_gripper(cfg, robot):
    from .robot import DsrDoGripper, OnRobotRG2
    return OnRobotRG2(cfg) if cfg["gripper"]["type"] == "onrobot_rg2" else DsrDoGripper(robot, cfg)


def _make_camera(cfg):
    from .perception import RealSenseCamera
    return RealSenseCamera(cfg)


def _import_version(name):
    import importlib
    m = importlib.import_module(name)
    return getattr(m, "__version__", "?")


def _input_devices():
    import sounddevice as sd
    return sum(1 for d in sd.query_devices() if d.get("max_input_channels", 0) > 0)


def _connect(addr):
    socket.create_connection(addr, timeout=3).close()


def default_ctx(**kw) -> dict:
    from .llm import make_llm
    ctx = {"make_robot": _make_robot, "make_gripper": _make_gripper, "make_camera": _make_camera,
           "make_llm": make_llm, "import_version": _import_version, "input_devices": _input_devices,
           "connect": _connect, "now": time.time, "speak": False, "timeout_s": 8.0, "llm_timeout_s": 20.0,
           "net_timeout_s": 4.0, "llm_slow_s": 4.0, "calib_max_age_h": 24.0, "force_warn_n": 15.0,
           "camera_frames": 30, "min_free_mb": 2048, "log_dir": None}
    ctx.update(kw)
    return ctx


# ───────── 실행·판정 ─────────
def run_selftest(cfg: dict, ctx: dict | None = None, checks=None) -> list:
    ctx = ctx or default_ctx()
    out = []
    for fn in checks or CHECKS:
        try:
            out.append(fn(cfg, ctx))
        except Exception as e:  # noqa: BLE001 — 점검 함수 자체의 버그도 FAIL로 보이게
            key = fn.__name__.removeprefix("check_")
            out.append(Check(key, key, FAIL, f"점검 중 오류: {type(e).__name__}: {e}", "selftest 코드 확인"))
    return out


def verdict(checks: list) -> tuple[str, list]:
    """(GO | 대체 모드 | NO-GO, 할 일 목록)."""
    fails = [c for c in checks if c.status == FAIL]
    todo = []
    if any(c.critical for c in fails):
        return "NO-GO", [f"{c.name}: {c.fix}" for c in fails if c.critical] + ["→ 고칠 수 없으면 백업 영상 + 로그 재생"]
    keys = {c.key for c in fails}
    if {"camera", "calibration"} & keys:
        sl = next((c for c in checks if c.key == "static_layout"), None)
        if sl is None or sl.status != OK:
            return "NO-GO", ["카메라를 못 쓰는데 고정 배치 파일도 없음: tools/record_layout.py",
                             "→ 고칠 수 없으면 백업 영상 + 로그 재생"]
    if not fails:
        return "GO", [f"{c.name}: {c.fix}" for c in checks if c.status == WARN and c.fix]
    seen = set()
    for c in fails:
        what, cmd = FALLBACKS.get(c.key, ("?", c.fix))
        if cmd not in seen:
            todo.append(f"{c.name} → {what}: {cmd}")
            seen.add(cmd)
    if {"camera", "calibration"} & keys:
        todo.append("카메라 없이는 손을 못 봄: D2(건네기)·D6(손 넣기) 금지 → D2는 D5로, D6은 수치 화면으로 대체. "
                    "로봇이 움직일 때 작업 공간에 사람 손이 없어야 함")
    return "대체 모드", todo


ICON = {OK: "✅", WARN: "⚠️ ", FAIL: "❌", SKIP: "➖"}


def format_report(checks: list) -> str:
    v, todo = verdict(checks)
    lines = ["━━ 자가 점검 ━━"]
    for c in checks:
        lines.append(f"{ICON[c.status]} {c.name:<22s} {c.detail}")
        if c.status in (WARN, FAIL) and c.fix:
            lines.append(f"      → {c.fix}")
    lines += ["", f"판정: {v}"] + [f"  · {t}" for t in todo]
    return "\n".join(lines)


def save_baseline(cfg: dict, path: str | None = None, now=time.time) -> Path:
    p = Path(path or resolve(cfg, BASELINE_FILE))
    fp = safety_fingerprint(cfg)
    fp["saved"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(now()))
    p.write_text(json.dumps(fp, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return p


EXIT = {"GO": 0, "대체 모드": 1, "NO-GO": 2}


def main(argv=None, ctx: dict | None = None) -> int:
    ap = argparse.ArgumentParser(description="데모 전 자가 점검 (로봇을 움직이지 않음)")
    ap.add_argument("--mock", action="store_true", help="장비 없이 소프트웨어만")
    ap.add_argument("--config", help="설정 파일")
    ap.add_argument("--speak", action="store_true", help="TTS로 실제로 한 문장 말하기")
    ap.add_argument("--save-baseline", action="store_true", help="지금 안전 설정을 기준선으로 저장")
    ap.add_argument("--json", help="결과를 JSON으로도 저장")
    ap.add_argument("--log-dir", help="로그 폴더 (기본: config.logging.dir)")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except (ConfigError, OSError, ValueError) as e:
        print(f"❌ 설정 파일 오류 — NO-GO\n{e}")
        return 2
    if a.mock:
        cfg["mode"] = "mock"
    if a.save_baseline:
        p = save_baseline(cfg)
        print(f"안전 설정 기준선 저장: {p}")
        return 0
    ctx = ctx or default_ctx(speak=a.speak, log_dir=a.log_dir)
    checks = run_selftest(cfg, ctx)
    print(format_report(checks))
    v, todo = verdict(checks)
    if a.json:
        Path(a.json).write_text(json.dumps({"verdict": v, "todo": todo, "mode": cfg["mode"],
                                            "checks": [asdict(c) for c in checks]},
                                           ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return EXIT[v]


if __name__ == "__main__":
    sys.exit(main())
