"""Resource sampler: GPU (device + per-process) and /proc (RSS, CPU) at a fixed rate.

Writes JSON lines, one per sample, until SIGINT/SIGTERM or --duration elapses.
  python3 sampler.py --out run.jsonl --hz 4 [--duration 60] [--match ollama --match ff/bin/python]

GPU per-process memory comes from `nvidia-smi --query-compute-apps` (compute contexts only;
pure graphics clients appear only in the device total). RSS/CPU come from /proc/<pid>/status and
/proc/<pid>/stat for every process whose cmdline contains a --match substring.
"""
import argparse, json, os, signal, subprocess, sys, time

CLK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def smi(args):
    out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=5).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def gpu():
    dev = smi(["--query-gpu=memory.used,memory.total,utilization.gpu,power.draw"])[0]
    procs = {int(p[0]): int(p[1]) for p in smi(["--query-compute-apps=pid,used_memory"])
             if p[0].isdigit() and p[1].isdigit()}
    return {"used_mib": int(dev[0]), "total_mib": int(dev[1]), "util_pct": int(dev[2]),
            "power_w": float(dev[3]) if dev[3] not in ("[N/A]", "") else None, "procs": procs}


def procs(matches):
    found = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
            if not cmd or not any(m in cmd for m in matches):
                continue
            st = open(f"/proc/{pid}/stat").read()
            fields = st[st.rfind(")") + 2:].split()
            cpu_s = (int(fields[11]) + int(fields[12])) / CLK
            rss = hwm = None
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) // 1024
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) // 1024
            found[int(pid)] = {"cmd": cmd[:160], "rss_mib": rss, "hwm_mib": hwm, "cpu_s": cpu_s}
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
            continue
    return found


def meminfo():
    vals = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            vals[k] = int(v.split()[0]) // 1024
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=4)
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--match", action="append", default=[])
    a = ap.parse_args()
    stop = False

    def halt(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, halt)
    signal.signal(signal.SIGTERM, halt)
    t0 = time.monotonic()
    with open(a.out, "w") as f:
        while not stop and (not a.duration or time.monotonic() - t0 < a.duration):
            t = time.monotonic()
            rec = {"t": round(t - t0, 3), "wall": time.time(), "gpu": gpu(), "mem": meminfo()}
            if a.match:
                rec["procs"] = procs(a.match)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            time.sleep(max(0, 1 / a.hz - (time.monotonic() - t)))


if __name__ == "__main__":
    sys.exit(main())
