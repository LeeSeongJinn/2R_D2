"""시작할 때 장치 검사: CPU, 메모리, GPU, onnxruntime 실행 장치, 카메라 목록.
읽기만 한다 (카메라를 열지 않음). 결과로 시선 엔진을 고른다: GPU(CUDA)면 kkrausse, 아니면 eyetrax.
"""
import glob, os, subprocess


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def _gpu():
    """nvidia-smi 로 GPU 이름과 메모리. 없으면 None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    line = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
    return line or None


def _providers():
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    return ort.get_available_providers()


def check():
    cpu = next((ln.split(":", 1)[1].strip() for ln in _read("/proc/cpuinfo").splitlines() if ln.startswith("model name")), "?")
    mem = next((int(ln.split()[1]) for ln in _read("/proc/meminfo").splitlines() if ln.startswith("MemTotal")), 0)
    cams = sorted({_read(os.path.join(d, "name")).strip() for d in glob.glob("/sys/class/video4linux/video*")} - {""})
    prov = _providers()
    gpu = _gpu()
    cuda = bool(gpu) and prov is not None and "CUDAExecutionProvider" in prov
    if cuda:
        why = "GPU와 onnxruntime-gpu가 있어요"
    elif gpu and prov is None:
        why = "GPU는 있지만 onnxruntime이 없어요 (./setup_gpu.sh 후 ./run_gpu.sh)"
    elif gpu:
        why = "GPU는 있지만 onnxruntime이 CPU용이에요 (./setup_gpu.sh 후 ./run_gpu.sh)"
    else:
        why = "GPU(NVIDIA)를 못 찾았어요"
    return {"cpu": cpu, "ram_gb": round(mem / 1048576, 1), "gpu": gpu, "providers": prov, "cuda": cuda,
            "cams": cams, "why": why}


def pick(info):
    return "kkrausse" if info["cuda"] else "eyetrax"


def report(info):
    lines = ["── 장치 검사 ──",
             f"CPU      {info['cpu']}",
             f"메모리   {info['ram_gb']} GB",
             f"GPU      {info['gpu'] or '없음'}",
             f"실행장치 {', '.join(info['providers']) if info['providers'] else 'onnxruntime 없음'}",
             f"카메라   {', '.join(info['cams']) if info['cams'] else '없음'}",
             f"→ {pick(info)} ({info['why']})"]
    return "\n".join(lines)


def label(info, engine_key):
    """대시보드에 보여 줄 짧은 글"""
    if engine_key != "eyetrax" and info.get("cuda"):
        return "GPU · " + info["gpu"].split(",")[0]
    return "CPU"


if __name__ == "__main__":
    print(report(check()))
