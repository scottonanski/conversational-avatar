# ── EsaSim block ──────────────────────────────────────────────────────
# KATE Ubuntu Setup and Launch (ws-kate-ubuntu-setup-and-launch) · version 1 · worker block, Python: def run(ctx)
# Check this desktop, install an isolated copy, or launch K.A.T.E. with local memory.
# Workspace: Scott ONanski's workspace · Author: Scott ONanski
# Saved: 2026-12-26
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   (none)
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   mode        select    Action = "Check" of Check | Install | Verify | Launch
# Runs on  Any worker. Return a dict to fill the "result" output.
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Ubuntu desktop edition. Check is read-only. No sudo, tokens or shared storage."""
def run(ctx):
    import os
    import sys
    import platform
    import shutil
    import subprocess
    import tempfile
    import socket
    import fcntl
    from pathlib import Path

    mode = ctx.params.get("mode", "Check")
    if mode not in ("Check", "Install", "Verify", "Launch"):
        raise ValueError("Select Check, Install, Verify or Launch")
    rev = "5a1c2f24ae28758ebdedc9c64a89c6fbb6ba2c78"
    url = "https://github.com/scottonanski/conversational-avatar.git"
    base = Path.home() / ".local/share/kate-esasim"
    app = base / rev
    env = {k:v for k,v in os.environ.items() if not k.startswith(("KATE_", "PMM_", "OLLAMA_", "GIT_", "UV_", "PYTHON", "VIRTUAL_ENV", "QT_"))}
    env.update(GIT_TERMINAL_PROMPT="0", OLLAMA_HOST="http://127.0.0.1:11434",
               KATE_MIND_DB=str(base / "memory/kate_mind.db"),
               XDG_STATE_HOME=str(base / "state"), KATE_LAUNCH_BACKEND="pmm")
    def command(args, folder=app, seconds=15, capture=False):
        proc = subprocess.run(args, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=seconds, text=True)
        return proc.returncode, (proc.stdout or "").strip()

    if not sys.platform.startswith("linux"):
        raise RuntimeError("Use an Ubuntu desktop worker.")
    distro = platform.freedesktop_os_release()
    needs = []
    if distro.get("ID") != "ubuntu" or distro.get("VERSION_ID") not in ("24.04","26.04") or platform.machine() != "x86_64":
        needs.append("Ubuntu 24.04 or 26.04 x86-64")
    if os.geteuid() == 0:
        needs.append("a non-root desktop user")
    if "avx2" not in Path("/proc/cpuinfo").read_text().split():
        needs.append("AVX2")
    for tool in "git curl uv ffmpeg pactl nvidia-smi flock ollama".split():
        if not shutil.which(tool):
            needs.append(tool)
    if "nvidia-smi" not in needs and command(["nvidia-smi", "-L"], Path.home())[0]:
        needs.append("working NVIDIA driver")
    try:
        with socket.create_connection(("127.0.0.1",11434),timeout=3):
            pass
    except OSError:
        needs.append("local Ollama service on port 11434")
    desktop = bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))
    if not desktop:
        needs.append("foreground worker in a desktop terminal")
    if "pactl" not in needs and command(["pactl","info"],Path.home())[0]:
        needs.append("desktop audio server")
    if not (app / ".venv/bin/python").exists() and shutil.disk_usage(Path.home()).free < 20*1024**3:
        needs.append("20 GiB free")
    ctx.log("Missing: " + ", ".join(needs) if needs else "Basic prerequisites detected.")
    if mode == "Check":
        return {"requirements_met":not needs,"missing":needs,"installed":(app / ".ready").is_file()}
    if needs:
        raise RuntimeError("Resolve missing prerequisites first. See the repository installation guide.")
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (base / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (base / "memory").mkdir(exist_ok=True, mode=0o700)
    def step(label, args, folder=app, seconds=5400):
        ctx.log(label)
        rc, _ = command(args, folder, seconds)
        if rc:
            raise RuntimeError(label + " failed, exit " + str(rc))
    if mode == "Install" and not app.exists():
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            step("Fetch KATE source", ["git","init","-q"],tmp)
            step("Set upstream",["git","remote","add","origin",url],tmp)
            step("Download pinned revision",["git","fetch","--depth=1","origin",rev],tmp)
            step("Check out source",["git","checkout","--detach",rev],tmp)
            Path(tmp).rename(app)
    if not app.is_dir():
        raise RuntimeError("Run Install first.")
    if command(["git","rev-parse","HEAD"],capture=True)[1] != rev:
        raise RuntimeError("Unexpected local revision. Stopping.")
    if mode == "Install":
        step("Install dependencies, assets and local model",["bash","setup.sh","--pmm","--pull-models"])
        (app / ".ready").touch()
    else:
        if not (app / ".ready").exists():
            raise RuntimeError("Complete Install first.")
        step("Verify local model, CUDA and assets",[".venv/bin/python","-m","scripts.doctor"],seconds=300)
        if mode == "Launch":
            step("Starting KATE with mic and camera. Close the window to finish.",["bash","launch-pmm.sh"],seconds=None)
    ctx.progress(100,"Finished")
    return {"action":mode,"completed":True,"revision":rev}