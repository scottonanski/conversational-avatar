# ── EsaSim block ──────────────────────────────────────────────────────
# KATE Desktop Check (ws-kate-desktop-check) · version 2 · worker block, Python: def run(ctx)
# Check desktop device visibility without opening the devices.
# Workspace: Scott ONanski's workspace · Author: Scott ONanski
# Saved: 2026-12-26
#
# Inputs   ctx.inputs["id"] is a list of files: .path .name .size .read_text() .read_json()
#   (none)
# Outputs  ctx.output("id", "name.ext") is the path to write; ctx.write_json / ctx.write_text
#   report      Files (json)              Final report
#   telemetry   Live telemetry            ctx.telemetry("channel", data) while it runs
# Settings ctx.params["key"]
#   (none)
# Runs on  Any worker. Return a dict to fill the "result" output.
# EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
# ── end of EsaSim block header ────────────────────────────────────────

"""Read-only Linux session hints. No capture, model loading or device opens."""
def run(ctx):
    import os
    import glob
    import stat
    import shutil
    import sys

    def accessible(path, mode, kind):
        try:
            return kind(os.stat(path).st_mode) and os.access(path, mode)
        except OSError:
            return False

    def device(pattern):
        return any(accessible(p, os.R_OK | os.W_OK, stat.S_ISCHR)
                   for p in glob.glob(pattern))

    runtime = os.getenv("XDG_RUNTIME_DIR") or "/run/user/" + str(os.getuid())
    def endpoint(name):
        if not name or not runtime and not os.path.isabs(name):
            return False
        return accessible(os.path.join(runtime, name), os.W_OK, stat.S_ISSOCK)

    checks = {
        "linux": sys.platform.startswith("linux"),
        "wayland_socket": endpoint(os.getenv("WAYLAND_DISPLAY")),
        "x11_display_set": bool(os.getenv("DISPLAY")),
        "pipewire_socket": endpoint("pipewire-0"),
        "pulse_socket": endpoint("pulse/native"),
        "alsa_capture_device": device("/dev/snd/pcm*C*c"),
        "alsa_playback_device": device("/dev/snd/pcm*C*p"),
        "camera_device": device("/dev/video[0-9]*"),
        "nvidia_device": device("/dev/nvidia[0-9]*"),
        "nvidia_control": device("/dev/nvidiactl"),
        "avx2": "avx2" in open("/proc/cpuinfo", encoding="ascii", errors="ignore").read().split() if sys.platform.startswith("linux") and os.path.isfile("/proc/cpuinfo") else False,
    }
    ctx.log("Visibility only. No camera, audio, GPU or display opened.")
    for key, value in checks.items():
        ctx.log(key + (" visible" if value else " not detected"))
    ctx.progress(100, "Check complete")
    lookup = os.path.expanduser("~/.local/bin") + os.pathsep + os.getenv("PATH", os.defpath)
    tools = [s for s in "git curl uv ffmpeg pactl nvidia-smi flock".split() if not shutil.which(s,path=lookup)]
    if sys.platform.startswith("linux"):
        checks["ram"] = round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3, 1)
    checks.update(kind="kate-1",stage="Device check finished. Visibility does not guarantee capture.",tools=tools,
                  disk=shutil.disk_usage(os.path.expanduser("~")).free // 1024**3)
    ctx.telemetry("kate", checks)
    ctx.write_json("report", "desktop.json", checks)
    return checks