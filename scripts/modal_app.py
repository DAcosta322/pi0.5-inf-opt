"""Run the project's jobs and tests on Modal (since 2026-12-15): evaluation, latency and tests on an RTX PRO 6000
Blackwell (the deployment GPU, the same Server Edition as the old Slurm node), training on a B200.

  scripts/modal_jobs.sh submit <job> bash bench/<job>_job.sh [args]   # detached: survives a closed shell
  scripts/modal_jobs.sh sh <rtx|b200|cpu> '<command>' [timeout]        # one command, output here

How a job runs:
- The orchestrator (a small non-preemptible CPU container) runs the job script unchanged. bench/job_common.sh's run()
  sees PI05_DISPATCH and sends each step to a fresh container through scripts/modal_dispatch.py and a local socket:
  training (python -m pi05_train.train_* and teacher_cache) on a B200, CPU-only steps (env CUDA_VISIBLE_DEVICES=,
  R1 scoring, ni_libero.py, LIBERO frame packing) on a CPU container, LIBERO's closed loop on an RTX PRO 6000 with
  32 CPUs (rtxw), everything else on an RTX PRO 6000 with 16 (rtx). RUN_GPU overrides the choice for one step,
  TRAIN_GPU the training GPU.
- Modal's containers have NVIDIA's compute libraries but not its EGL ones, so LIBERO renders with Mesa on the CPU
  there (bench/libero_job.sh LIBERO_EGL_VENDOR=Mesa); a closed-loop pair must not mix renderers.
- Every container sees the project at /root/pi0.5: the code uploaded by this `modal run` (copied from /code, so the
  scripts' own-path lookups land beside the data), with data/, checkpoints/ and results/ linked to the volume pi05-vol
  (the project's layout at its root) and .cache/ to a cache per container type on the volume.
- A step commits the volume every 2 minutes and when it ends; the orchestrator commits before each step and reloads
  after it, so the job script sees what its steps wrote, as on one machine. Each step also reloads the volume when it
  starts: a fresh container can mount it as of a moment before the previous step's last commit (2026-12-16: a merge
  and a scoring step missed files written seconds earlier).
- GPU containers are preemptible, and Modal reruns a preempted call from the start: a rerun
  pi05_train.train_distill step continues from its last save (--resume), and its log gains a line saying so; other
  steps start over.
- A step's output goes to results/logs/<name>.log as before and, line by line, to Modal's app log (`modal app logs`);
  the job's own output to the app log and to results/logs/<job>_modal.out (updated at every step).
"""
from __future__ import annotations

import json
import os
import pathlib
import shlex
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import tomllib
import uuid

import modal

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE, WORK, VOL = "/code", "/root/pi0.5", "/vol"
SITE = "/usr/local/lib/python3.12/site-packages"
LIBERO_VENV = "/opt/libero-venv"
GPU_TYPES = {"rtx": "RTX-PRO-6000", "b200": "B200", "l4": "L4", "l40s": "L40S"}  # L4 / L40S: proxy GPUs (2026-12-19)
DAY = 24 * 3600
# Artifacts made before the move store absolute paths under the old project root; containers link it to WORK.
LEGACY_ROOT = str(ROOT) if modal.is_local() else os.environ.get("PI05_LEGACY_ROOT", "")

# Uploaded with every `modal run` (dockerignore patterns, relative to the project root): code, tests, golden arrays,
# env files and third_party (openpi-client and LIBERO's assets). Data lives on the volume; venvs are in the image.
IGNORE = ["data", "checkpoints", "results", ".venv", ".venv-openpi", ".cache", ".pytest_cache", ".ruff_cache",
          "third_party_untrusted", "envs/libero/.venv", "envs/libero/datasets", "**/__pycache__", "**/*.pyc",
          "**/.git"]


def _plugin_files() -> list[str]:
    """Shell commands registering the project's vLLM entry points, as `pip install -e .` does locally (the package
    itself is linked to the copied code at /root/pi0.5/pi05_vllm, which exists once a container has started). The
    image is defined locally; Modal imports this module again inside containers, where pyproject.toml is absent."""
    if not modal.is_local():
        return ["true"]
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    nl = "\\n"  # printf's newline escape: a Dockerfile RUN line holds no literal newline
    eps = "".join(f"[{group}]{nl}" + "".join(f"{k} = {v}{nl}" for k, v in entries.items()) + nl
                  for group, entries in meta["entry-points"].items())
    info = f"{SITE}/pi05_vllm-{meta['version']}.dist-info"
    head = f"Metadata-Version: 2.1{nl}Name: {meta['name']}{nl}Version: {meta['version']}{nl}"
    return [f"ln -s {WORK}/pi05_vllm {SITE}/pi05_vllm", f"mkdir -p {info}", f"printf '{head}' > {info}/METADATA",
            f"printf '{eps}' > {info}/entry_points.txt"]


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git", "curl", "procps", "tzdata", "libegl1", "libgl1", "libgles2", "libglvnd0",
                 "libglib2.0-0", "libsm6", "libxext6", "libxrender1")
    .pip_install("uv==0.13.10")
    # the project venv, exactly (envs/modal-requirements.txt is `uv pip freeze` of .venv)
    .uv_pip_install(requirements=[str(ROOT / "envs/modal-requirements.txt")], pre=True,
                    extra_index_url="https://download.pytorch.org/whl/cu129",
                    extra_options="--no-deps --index-strategy unsafe-best-match")
    .run_commands(*_plugin_files())
    # the LIBERO workers' Python 3.8 env, as scripts/setup_envs.sh libero builds envs/libero/.venv
    .add_local_file(ROOT / "envs/libero-requirements.txt", "/opt/envs/libero-requirements.txt", copy=True)
    .add_local_file(ROOT / "envs/libero-sdists.txt", "/opt/envs/libero-sdists.txt", copy=True)
    .add_local_file(ROOT / "scripts/clear_execstack.py", "/opt/envs/clear_execstack.py", copy=True)
    .run_commands(
        f"uv venv --python 3.8.20 {LIBERO_VENV}",
        f"uv pip install --python {LIBERO_VENV}/bin/python --only-binary :all: --extra-index-url "
        "https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r /opt/envs/libero-requirements.txt",
        f"uv pip install --python {LIBERO_VENV}/bin/python --no-deps -r /opt/envs/libero-sdists.txt",
        f"python3 /opt/envs/clear_execstack.py {LIBERO_VENV}/lib/python3.8/site-packages/torch/lib/libtorch_cpu.so")
    .env({  # scripts/gpu_submit.sh's environment, with every cache under the project's .cache (on the volume)
        "TZ": "America/Toronto", "PYTHONUNBUFFERED": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "CUDA_CACHE_MAXSIZE": "4294967296", "CUDA_CACHE_PATH": f"{WORK}/.cache/nv",
        "VLLM_CACHE_ROOT": f"{WORK}/.cache/vllm", "TRITON_CACHE_DIR": f"{WORK}/.cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{WORK}/.cache/inductor", "QUACK_CACHE_DIR": f"{WORK}/.cache/quack",
        "PI05_ROOT": WORK, "PI05_LEGACY_ROOT": LEGACY_ROOT})
    .add_local_dir(ROOT, CODE, ignore=IGNORE)
)
vol = modal.Volume.from_name("pi05-vol", create_if_missing=True)
app = modal.App("pi05", image=image)


def setup_root(kind: str) -> None:
    """The project root at WORK (module docstring); kind (rtx, b200, cpu) picks the cache. Idempotent."""
    work = pathlib.Path(WORK)
    if (work / ".modal_ready").exists():
        return
    work.mkdir(parents=True, exist_ok=True)
    for e in pathlib.Path(CODE).iterdir():
        dst = work / e.name
        if e.name == "third_party":  # 0.7 GB, read only
            dst.symlink_to(e)
        elif e.is_dir():
            shutil.copytree(e, dst, symlinks=True)
        else:
            shutil.copy2(e, dst)
    for d in ("data", "checkpoints", "results"):
        (pathlib.Path(VOL) / d).mkdir(exist_ok=True)
        (work / d).symlink_to(f"{VOL}/{d}")
    cache = pathlib.Path(VOL) / "cache" / kind
    cache.mkdir(parents=True, exist_ok=True)
    (work / ".cache").symlink_to(cache)
    # LIBERO: the image's env, and its config pointing at the checkout's files (as scripts/setup_envs.sh libero)
    lib = work / "envs/libero"
    (lib / "config").mkdir(parents=True, exist_ok=True)
    (lib / "datasets").mkdir(exist_ok=True)
    if not (lib / ".venv").exists():
        (lib / ".venv").symlink_to(LIBERO_VENV)
    bench = f"{WORK}/third_party/openpi/third_party/libero/libero/libero"
    (lib / "config/config.yaml").write_text(
        f"benchmark_root: {bench}\nbddl_files: {bench}/bddl_files\ninit_states: {bench}/init_files\n"
        f"datasets: {lib}/datasets\nassets: {bench}/assets\n")
    legacy = os.environ.get("PI05_LEGACY_ROOT", "")
    if legacy and legacy != WORK and not os.path.lexists(legacy):  # absolute paths saved by the Slurm-era jobs
        os.makedirs(os.path.dirname(legacy), exist_ok=True)
        os.symlink(WORK, legacy)
    (work / ".modal_ready").touch()


def _resume(cmd: list[str]) -> tuple[list[str], str]:
    """A rerun of a preempted step: pi05_train.train_distill continues from its last save, if any. The save replaces
    an --init-adapter start (the trainer refuses both at once)."""
    if "pi05_train.train_distill" not in cmd or "--resume" in cmd or "--out" not in cmd or "--export-only" in cmd:
        return cmd, ""
    mode = cmd[cmd.index("--mode") + 1] if "--mode" in cmd else ""
    ck = pathlib.Path(WORK) / cmd[cmd.index("--out") + 1] / ("adapter.pt" if mode == "lora" else "student.pt")
    if not ck.exists():
        return cmd, ""
    if "--init-adapter" in cmd:
        i = cmd.index("--init-adapter")
        cmd = cmd[:i] + cmd[i + 2:]
    return cmd + ["--resume", str(ck)], str(ck)


def _step(req: dict, kind: str) -> int:
    """Run one job step (scripts/modal_dispatch.py's request) in the project root; returns its exit status."""
    setup_root(kind)
    for k in range(5):  # the latest commit, not the version this container mounted (module docstring)
        try:
            vol.reload()
            break
        except Exception as e:  # reload fails while files on the volume are open; nothing is open yet
            print(f"volume reload failed ({type(e).__name__}: {e}), retrying", flush=True)
            time.sleep(2 * (k + 1))
    marks = pathlib.Path(WORK) / "results/logs/.modal_steps"
    marks.mkdir(parents=True, exist_ok=True)
    mark = marks / req["id"]
    rerun = mark.exists()  # Modal reran this call: the container that started it was preempted
    mark.write_text(json.dumps({"log": req.get("log"), "kind": kind, "started": time.time(), "rerun": rerun}))
    vol.commit()
    cmd, resumed = _resume(list(req["cmd"])) if rerun else (list(req["cmd"]), "")
    cwd = pathlib.Path(WORK) / req.get("cwd", ".")
    log = (cwd / req["log"]) if req.get("log") else None
    stop = threading.Event()

    def committer() -> None:  # long steps: their saves and logs reach durable storage while they run
        while not stop.wait(120):
            try:
                vol.commit()
            except Exception as e:  # a failed commit is retried at the next tick and at the end
                print(f"volume commit failed: {type(e).__name__}: {e}", flush=True)

    th = threading.Thread(target=committer, daemon=True)
    th.start()
    out = open(log, "a" if rerun else "w") if log else None
    try:
        if rerun:
            note = f"=== Modal reran this step after a preemption ({time.strftime('%F %T')})"
            note += f": resuming from {resumed}" if resumed else ": starting over"
            print(note, file=out or sys.stdout, flush=True)
        p = subprocess.Popen(["timeout", "--signal=INT", "--kill-after=30", req.get("timeout", "24h"), *cmd],
                             cwd=cwd, env={**os.environ, **req.get("env", {})}, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             errors="replace")
        feed = threading.Thread(target=_feed, args=(p.stdin, req.get("stdin", "")), daemon=True)
        feed.start()
        for line in p.stdout:  # the log file, and Modal's app log for watching a running step
            sys.stdout.write(line)
            if out:
                out.write(line)
                out.flush()
        rc = p.wait()
    finally:
        if out:
            out.close()
        stop.set()
        th.join()
        vol.commit()
    return rc


def _feed(pipe, text: str) -> None:
    """A step's standard input (a heredoc), written beside the output loop so that neither pipe can fill up."""
    try:
        pipe.write(text)
    except BrokenPipeError:
        pass
    finally:
        try:
            pipe.close()
        except BrokenPipeError:
            pass


STEP = dict(volumes={VOL: vol}, timeout=DAY, single_use_containers=True)


@app.function(gpu=GPU_TYPES["rtx"], cpu=16, memory=96 * 1024, **STEP)
def step_rtx(req: dict) -> int:
    return _step(req, "rtx")


@app.function(gpu=GPU_TYPES["rtx"], cpu=32, memory=128 * 1024, **STEP)
def step_rtxw(req: dict) -> int:  # LIBERO: 10 workers rendering with Mesa on the CPU, beside the policy server
    return _step(req, "rtx")


@app.function(gpu=GPU_TYPES["b200"], cpu=16, memory=128 * 1024, **STEP)
def step_b200(req: dict) -> int:
    return _step(req, "b200")


@app.function(cpu=16, memory=64 * 1024, **STEP)
def step_cpu(req: dict) -> int:
    return _step(req, "cpu")


# Proxy GPUs for portability and Jetson estimates (bench/proxy_job.sh, 2026-12-19): both sm_89; the L4's ~300 GB/s is
# close to Jetson Thor's 273 GB/s. Their own caches: kernels compiled for sm_120 must not be mixed in.
@app.function(gpu=GPU_TYPES["l4"], cpu=8, memory=64 * 1024, **STEP)
def step_l4(req: dict) -> int:
    return _step(req, "l4")


@app.function(gpu=GPU_TYPES["l40s"], cpu=8, memory=96 * 1024, **STEP)
def step_l40s(req: dict) -> int:
    return _step(req, "l40s")


STEPS = {"rtx": step_rtx, "rtxw": step_rtxw, "b200": step_b200, "cpu": step_cpu, "l4": step_l4, "l40s": step_l40s}
SKIP_ENV = {"PWD", "OLDPWD", "SHLVL", "_", "PI05_DISPATCH"}


@app.function(volumes={VOL: vol}, cpu=1, memory=2048, timeout=DAY, nonpreemptible=True)
def orchestrate(job: str, cmd: list[str]) -> int:
    """Run a job script (cmd) in the project root, its run() steps dispatched to step_* (module docstring)."""
    setup_root("cpu")
    base = dict(os.environ)
    lock = threading.Lock()
    out_local = pathlib.Path(f"/tmp/{job}_modal.out")
    out_vol = pathlib.Path(WORK) / f"results/logs/{job}_modal.out"

    def sync(reload: bool) -> None:
        with lock:
            if out_local.exists():
                shutil.copyfile(out_local, out_vol)
            vol.commit()
            for k in range(10):  # reload fails while files on the volume are open; the job holds none for long
                if not reload:
                    break
                try:
                    vol.reload()
                    break
                except Exception as e:
                    print(f"volume reload failed ({type(e).__name__}: {e}), retrying", flush=True)
                    time.sleep(3 * (k + 1))

    class Dispatch(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            req = json.loads(self.rfile.readline())
            req["env"] = {k: v for k, v in req["env"].items()
                          if base.get(k) != v and k not in SKIP_ENV and not k.startswith("MODAL_")}
            req["id"] = uuid.uuid4().hex
            sync(reload=False)
            try:
                rc = STEPS[req["gpu"]].remote(req)
            except Exception as e:  # the call failed, not the command (e.g. the container ran out of memory)
                print(f"=== step {req.get('log')} on {req['gpu']} failed: {type(e).__name__}: {e}", flush=True)
                rc = 254
            sync(reload=True)
            self.wfile.write((json.dumps({"rc": rc}) + "\n").encode())

    sock = f"/tmp/pi05_dispatch_{uuid.uuid4().hex[:8]}.sock"
    server = socketserver.ThreadingUnixStreamServer(sock, Dispatch)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"job {job}: {shlex.join(cmd)}", flush=True)
    with open(out_local, "w") as f:
        p = subprocess.Popen(cmd, cwd=WORK, env={**base, "PI05_DISPATCH": sock}, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
        rc = p.wait()
    server.shutdown()
    sync(reload=False)
    print(f"job {job} exit {rc}", flush=True)
    return rc


@app.local_entrypoint()
def submit(job: str, cmd: str):
    """Start a job script detached (use `modal run --detach`): scripts/modal_jobs.sh submit."""
    call = orchestrate.spawn(job, shlex.split(cmd))
    print(f"job {job} started: function call {call.object_id}")


@app.local_entrypoint()
def sh(cmd: str, gpu: str = "rtx", timeout: str = "60m", log: str = ""):
    """One command in the project root on gpu (rtx, b200, cpu, l4, l40s), its output here (or in log, relative to the
    root)."""
    req = {"id": uuid.uuid4().hex, "cmd": ["bash", "-c", cmd], "timeout": timeout, "cwd": ".", "log": log or None,
           "env": {}, "stdin": ""}
    rc = STEPS[gpu].remote(req)
    print(f"exit {rc}")
    if rc:
        sys.exit(rc)
