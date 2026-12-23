"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다. 사람이 비상정지 버튼 옆에서 직접 실행한다.
  python tools/pick_by_voice.py               # 스페이스를 누르고 있는 동안만 듣는다. "컵 잡아"에 잡고 "내려놔"에 제자리에 놓는다. "티슈 뽑아"에 티슈만 뽑고 "내려놔"에 그 자리에서 놓는다
  python tools/pick_by_voice.py --free        # 키 없이 말하면 듣는다 (조용한 곳에서만)
  python tools/pick_by_voice.py --enter       # 말하기 앞뒤로 Enter (주변이 시끄러울 때)
  python tools/pick_by_voice.py --mic         # 로봇에 연결하지 않는다: 말이 어떻게 들리는지만 본다
  python tools/pick_by_voice.py --text        # 마이크 대신 글로
  python tools/pick_by_voice.py --go --record # 말 없이 Enter로만: Enter → 티슈 뽑기, Enter → 놓고 홈으로 (데이터 모으기용)
  python tools/pick_by_voice.py --record      # VLA 학습 데이터 녹화 (data/vla). 성공은 자동으로 판정해 저장한다. 틀렸을 때만 "실패" 또는 "성공"이라고 말해 고친다
  python tools/pick_by_voice.py --slow        # 천천히 (새 동작을 처음 해 볼 때)
  python tools/pick_by_voice.py --no-view     # 카메라 창을 띄우지 않는다
  python tools/pick_by_voice.py --look        # 로봇을 움직이지 않는다: 지금 자세에서 컵 위치만 재기 (사진 logs/wrist_look.jpg)
  python tools/pick_by_voice.py --ask         # 움직이기 전마다 y를 묻는다 (기본은 묻지 않고 바로 움직인다, 2026-12-23 사용자 결정)

건네주지 않는다. 움직이는 동안 카메라는 손을 보지 못하고 말도 듣지 않는다 → 멈추려면 비상정지 또는 Ctrl+C.
"""
import json
import os
import sys
import time

import numpy as np
from _common import guarded, load, parser

from leash_arm.config import resolve
from leash_arm.gates import ActionGate, TaskGate
from leash_arm.hw.checks import confirm_estop
from leash_arm.hw.io import ConsoleIO, yes
from leash_arm.hw.wrist import PickError, WristCamera, WristPicker, choose, find_target, is_negative, is_release
from leash_arm.llm import MockLLM
from leash_arm.types import Decision, Scene


HOME_WORDS = ("집", "집으로", "집으로가", "홈", "홈으로", "홈으로가", "home")


class LogIO(ConsoleIO):
    """화면에 나온 안내와 사람의 답을 모아 결과 파일에 같이 남긴다."""

    def __init__(self):
        self.lines = []

    def say(self, m):
        self.lines.append(str(m))
        super().say(m)

    def ask(self, m):
        if sys.stdin.isatty():                             # 미리 눌러 둔 y가 확인 답으로 쓰이지 않게
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        r = super().ask(m)
        self.lines.append(f"{str(m).strip()} → {r}")
        return r


def make_stt():
    """GPU로 말 듣기 (CPU는 한마디에 몇 초 걸린다). 안 되면 CPU. 한 글자 '놔'는 '네'로 들려서 '내려놔'를 쓴다."""
    import ctypes
    import glob
    import site

    from leash_arm.voice import WhisperSTT, load_voice_config
    v = load_voice_config()
    v["stt"]["min_chars"] = 1
    try:
        for n in ("cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn*.so.9*"):
            for f in sorted(p for d in site.getsitepackages() for p in glob.glob(os.path.join(d, "nvidia", n))):
                ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
        v["stt"].update(device="cuda", compute_type="float16")
        s = WhisperSTT(v)
        s.transcribe(np.random.default_rng(0).normal(0, 0.05, 16000).astype(np.float32))      # 첫 실행 준비 + 되는지 확인
        return s
    except Exception as e:
        print(f"GPU 음성 인식을 못 써서 CPU로 합니다 ({type(e).__name__})")
        v["stt"].update(device="cpu", compute_type="int8")
        return WhisperSTT(v)


def is_chatter(text, v) -> bool:
    """명령치고 너무 긴 말 = 옆 사람 대화가 섞인 것."""
    return len("".join(text.split())) > v["max_command_chars"]


def make_ear(stt, free):
    """말 한마디를 듣고 글로 돌려주는 함수."""
    from leash_arm.hw.listen import SileroVAD, hold_to_talk, listen
    from leash_arm.voice import is_silent
    vad = SileroVAD() if free else None

    def ear() -> str:
        if free:
            print("\n🎤 말하세요 (끝내기: \"종료\" 또는 Ctrl+C)")
            audio = listen(vad, stt.v["vad"])
        else:
            print("\n🎤 스페이스를 누른 채로 말하고, 다 말하면 떼세요 (q: 종료)")
            audio = hold_to_talk(stt.v["vad"], lambda: print("🔴 듣는 중..."))
            if audio is None:
                return "종료"
            if audio.size and not np.any(audio):
                print("마이크 소리가 0입니다. 음소거를 푸세요: wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0")
                return ""
        text = stt.transcribe(audio)
        if not text and is_silent(audio, stt.v["stt"]["silence_rms"]):
            print("소리가 너무 작아요. 마이크에 가까이 말해 주세요")
        if is_chatter(text, stt.v["vad"]):                 # 내용은 화면에도 기록에도 남기지 않는다
            print("🗣 (긴 대화는 명령으로 듣지 않아요. 잠깐 조용히 한 뒤 짧게 말해 주세요)")
            return None
        print(f"🗣 {text or '(못 들음)'}")
        return text
    return ear


def go_key(key: str, held: bool, go: str) -> str:
    """--go: 그냥 Enter면 다음 할 일을 명령으로 바꾼다. 글자를 치면 그대로 명령이 된다."""
    return key if key.strip() else "내려놔" if held else go


def handle(text, cfg, picker, look, task_gate, io, auto=False) -> str:
    """말 한마디 처리. 결과: ignored | refused | released | cancelled | missed | picked"""
    if not text:
        io.say("잘 못 들었어요. 다시 말해 주세요")
        return "ignored"
    if is_negative(text):
        io.say("알겠어요, 움직이지 않을게요")
        return "ignored"
    g = task_gate.check(text, Scene())
    if g.decision == Decision.REFUSE:
        io.say("그건 할 수 없어요. " + "; ".join(g.reasons))
        return "refused"
    if picker.held is not None:
        if is_release(text):
            picker.put_back()
            picker.look_pose()
            return "released"
        io.say('물체를 들고 있어요. "내려놔"라고 하면 제자리에 내려놓을게요')
        return "ignored"
    if "".join(text.split()).lower() in HOME_WORDS:
        if not auto and not yes(io.ask("홈으로 천천히 갑니다. 길에 아무것도 없나요? (y/n)")):
            return "cancelled"
        picker.look_pose()
        return "home"
    t = find_target(text, cfg["wrist"])
    if t is None:
        io.say("그 물체는 아직 등록되지 않았어요. 지금은: " + ", ".join(cfg["wrist"]["targets"]))
        return "ignored"
    if not picker.at_home():                               # 항상 홈에서 보고 시작한다
        if not auto and not yes(io.ask("홈으로 먼저 갑니다. 길에 아무것도 없나요? (y/n)")):
            return "cancelled"
        io.say("홈으로 먼저 갈게요")
        picker.look_pose()
    cups, bad, table = look(t[1])
    for b in bad:
        io.say(f"  (버림) {b}")
    cup = choose(cups, t[1], cfg["wrist"])
    if picker.via:                                         # 홈은 기울어져 있다 → 가면서 세우고, 위에서 다시 재고 내려간다
        if not auto and not yes(io.ask("물체를 찾았어요. 바로 그 위로 갑니다. 길에 아무것도 없나요? (y/n)")):
            return "cancelled"
        io.say(f"{t[0]} 찾음 (x {cup.x:.0f}, y {cup.y:.0f}) → 바로 갑니다")
        picker.approach(cup)
        cups, bad, table = look(t[1])
        cup = picker.closer_look(cup, cups, bad)
    plan = picker.plan(cup)
    io.say(f"{t[0]}: 중심 x {cup.x:.0f}, y {cup.y:.0f} / 높이 {cup.height:.0f} / 폭 {cup.diameter:.0f} / 테이블 z {table:.1f}"
           f" → 손끝 z {plan.keyposes[1].xyz[2]:.0f}mm에서 잡음")
    if not auto and not yes(io.ask("값이 맞고 주변에 사람이 없나요? 잡으러 갑니다 (y/n)")):
        return "cancelled"
    if picker.pick(cup, plan):
        return "picked" if picker.sure else "unsure"
    picker.look_pose()
    return "missed"


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--look", action="store_true")
    ap.add_argument("--ask", action="store_true")
    ap.add_argument("--enter", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--go", nargs="?", const="티슈")
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--slow", action="store_true")
    ap.add_argument("--free", action="store_true")
    ap.add_argument("--mic", action="store_true")
    a = ap.parse_args(argv)
    a.auto = not a.ask
    if a.dry_run:
        print("모의 시험은 python -m pytest -q tests/test_wrist.py")
        return 2
    if a.free and a.auto and not a.mic:                 # 옆 사람 말만으로 로봇이 움직이면 안 된다
        print("--free는 옆 사람 말에도 움직일 수 있어서 --ask와 함께만 쓸 수 있습니다")
        return 2
    cfg, io, stream, picker = load(a), LogIO(), None, None
    if a.slow:
        cfg["wrist"].update(cfg["wrist"]["slow"])
    cfg["robot"]["home_j"] = list(cfg["wrist"]["view_j"])   # 이 프로그램의 홈은 테이블 전체를 비스듬히 보는 자세
    if not a.look and not a.mic:                           # 컵은 옆에서 잡는 동작이 생길 때까지 위에서 잡지 않는다 (2026-12-23 충돌)
        cfg["wrist"]["targets"] = {k: v for k, v in cfg["wrist"]["targets"].items() if v == ["tissue"]}
    log = resolve(cfg, cfg["logging"]["dir"])
    os.makedirs(log, exist_ok=True)
    stt = None
    if not a.text and not a.look and not a.go:
        stt = make_stt()
    ear = make_ear(stt, a.free) if stt and not a.enter else None
    if a.mic:                                              # 로봇에 연결하기 전에 끝난다
        while ear is not None:
            text = ear()
            if text is None:
                continue
            t = find_target(text, cfg["wrist"])
            print("  →", "움직이지 않음" if not text or is_negative(text) else "내려놓기" if is_release(text) else t[0] if t else "등록 안 된 말")
            if text.replace(" ", "") == "종료":
                break
        return 0
    if not a.look:                                         # 도메인이 달라도 같은 로봇에 붙은 드라이버가 둘이면 위험하다
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe"))
        from preflight import real_launches
        n = real_launches()
        if n != 1:
            print(f"STOP ❌ 실제 로봇 드라이버(mode:=real)가 {n}개 켜져 있습니다. 1개만 켜세요 (roboton과 같이 쓰면 안 됨)")
            return 1
    if not a.mic:
        from leash_arm.hw.view import stop_live
        stop_live()
    if a.look:                                             # 이동 함수를 부르지 않는 경로
        from leash_arm.robot import init_dsr
        _, _, dr = init_dsr(cfg, "leash_wrist_look")
        cam = WristCamera(cfg, dr.get_current_tool_flange_posx, time.sleep)
    else:
        from leash_arm.robot import make_robot
        robot, gripper = make_robot(cfg)                   # 툴·TCP·드라이버 개수를 여기서 확인한다
        cam = WristCamera(cfg, robot.dr.get_current_tool_flange_posx, time.sleep)

    if not a.look and not a.no_view and os.environ.get("DISPLAY"):
        import subprocess
        subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "view.py")],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def look(want=None):
        import cv2
        r = cam.look(want)
        cv2.imwrite(os.path.join(log, "wrist_look.jpg"), cam.last)
        return r
    try:
        if a.look:
            cups, bad, table = look()
            f_cups, f_bad, _ = look(["tissue"])
            cups, bad = cups + f_cups, bad + f_bad
            print(f"테이블 z {table:.1f}mm")
            for c in cups:
                print(f"  {c.name} {c.conf:.2f}: x {c.x:.1f}, y {c.y:.1f}, 높이 {c.height:.1f}, 폭 {c.diameter:.1f}"
                      + ("" if c.tip_z is None else f", 손끝 z {c.tip_z:.1f}, 손가락 방향 {c.angle:.0f}도"))
            for b in bad:
                print("  (버림)", b)
            print("물체 없음" if not cups else f"물체 {len(cups)}개", "/ 사진", os.path.join(log, "wrist_look.jpg"))
            return 0 if cups else 1
        if a.go:
            if io.ask("비상정지 버튼 옆에 있고 길이 비었으면 Enter → 홈으로 갑니다 (q: 종료)").strip():
                return 0
        elif a.auto:
            print("⚠ 확인 질문 없이 움직입니다. 지금 홈으로 갑니다. 비상정지 버튼 옆에 있으세요")
        elif not confirm_estop(io):
            return 1
        robot.set_software_limits()
        picker = WristPicker(cfg, robot, gripper, ActionGate(cfg), io.say,
                             None if a.auto else lambda q: yes(io.ask(q)))
        if not a.auto and not yes(io.ask("보는 자세(홈)로 천천히 갑니다. 그리퍼가 비어 있고 길에 아무것도 없나요? (y/n)")):
            return 1
        if a.record:
            from leash_arm.hw.record import Recorder, check_episode, usable
            from leash_arm.hw.stream import RobotStream
            stream = RobotStream(hz=cfg["wrist"]["record"]["force_hz"])
            picker.rec = Recorder(resolve(cfg, cfg["wrist"]["record"]["dir"]), cam.cam.read_t, cfg["wrist"]["record"]["fps"],
                                  stream=stream, fk=lambda q: robot.dr.fkin(q, 0),
                                  info={"camera_K": np.asarray(cam.cam.K).tolist(), "depth_unit_mm": 1, "camera_clock": cam.cam.clock})
            gripper.on_width = picker.rec.width
            print("⏺ 녹화 켜짐: 잡을 때마다 저장합니다")
        picker.via = list(cfg["wrist"]["look_j"])
        picker.look_pose()
        gate = TaskGate(cfg, MockLLM(cfg))                 # 규칙만 쓴다: 인터넷 없이 되고 말이 밖으로 나가지 않는다
        n = {"picked": 0, "missed": 0, "error": 0}
        while True:
            if a.go:
                held = picker.held is not None
                key = go_key(io.ask("\n▶ Enter → 티슈를 놓고 바로 홈으로 갑니다 (손을 빼세요, q: 놓고 홈으로 가서 끝내기)" if held else
                                       f"\n▶ 갑을 놓고 손을 뺐으면 Enter → {a.go} 잡으러 갑니다 (실패: 방금 것 빼기, q: 홈으로 가서 끝내기)"), held, a.go)
            else:
                key = ear() if ear else io.ask("\n🎤 Enter 누르고 말하기 (q: 종료)" if stt else "\n명령 (q: 종료):")
            if key is None:
                continue
            if key == "q" or key.replace(" ", "") == "종료":
                break
            text = key
            if stt and not ear:
                print("듣는 중... 다 말하면 Enter")
                audio = stt.record()
                if audio.size and not np.any(audio):
                    print("마이크 소리가 0입니다. 음소거를 푸세요: wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0")
                text = stt.transcribe(audio)
                print(f"🗣 {text or '(못 들음)'}")
            t0, io.lines = time.time(), []
            fix = {"실패": "fail", "성공": "success"}.get(text.strip(" .!?"))
            if picker.rec and fix:
                print(f"마지막 녹화를 '{text.strip()}'로 고쳤습니다" if picker.rec.mark(fix) else "고칠 녹화가 없습니다")
                continue
            picker.rec_task = text
            try:
                out = handle(text, cfg, picker, look, gate, io, a.auto)
            except PickError as e:
                picker.drop_recording()
                out = "error"
                io.say(f"안 할게요: {e}")
                if picker.held is None:
                    print('홈으로 보내려면 "홈"이라고 하세요')
            if out in n:
                n[out] += 1
            with open(os.path.join(log, "pick_by_voice.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%F %T"), "text": text if not ear or out != "ignored" else "(명령 아님)", "result": out, "s": round(time.time() - t0, 1),
                                    "count": n, "lines": io.lines}, ensure_ascii=False) + "\n")
            if picker.rec and picker.rec.last and out in ("picked", "unsure", "missed", "error"):
                r, bad = picker.rec.meta["result"], check_episode(picker.rec.last)
                good, goal = len(usable(picker.rec.root)), cfg["wrist"]["record"]["target"]
                print(f"⏺ 저장함 {picker.rec.last.name}: " + ("성공 ✅" if r == "success" else f"{r} (학습에 안 씀)")
                      + (f" ⚠ 학습에 못 씀: {'; '.join(bad)}" if bad else "") + f"  /  모은 성공 {good}/{goal}회")
            print(f"결과 {out} / 성공 {n['picked']}, 놓침 {n['missed']}, 중단 {n['error']}")
        if a.auto or yes(io.ask("홈으로 간 뒤 끝냅니다. 길에 아무것도 없나요? (y/n)")):   # q로 끝낼 때만. Ctrl+C나 오류에서는 움직이지 않는다
            try:
                print("홈으로 간 뒤 끝냅니다")
                picker.finish()
            except PickError as e:
                print(e)
        return 0
    finally:
        if picker is not None:
            picker.drop_recording()
        if stream is not None:
            stream.close()
        cam.close()


if __name__ == "__main__":
    sys.exit(guarded(main))
