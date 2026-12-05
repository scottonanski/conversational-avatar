#!/usr/bin/env python3
"""run_battery.py — measured FLOAT feasibility battery (isolated, no tuning).

Each config runs in a FRESH process (cold) unless --warm2 (two inferences in
one process: cold + warm). Per-stage walls: preprocess / ODE inference /
save. VRAM peak via polling thread. TTFF = process-start -> playable MP4.

Usage:
  venv/bin/python run_battery.py --config speech   # cold single run
  venv/bin/python run_battery.py --config speech --warm2
  venv/bin/python run_battery.py --all             # full battery, fresh procs
Configs: speech | voice | silence | happy
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = HERE / "upstream"
RUNS = HERE / "runs"
sys.path.insert(0, str(UP))

SOULX = Path("/home/scott/Development/facial-animation-research/soulx-flashhead")
PORTRAIT = SOULX / "assets_portrait.png"
CONFIGS = {
    "speech": {"aud": SOULX / "outputs" / "speech_5s.wav", "emo": None, "tag": "speech_s2e"},
    "voice": {"aud": SOULX / "outputs" / "voice_bf_emma.wav", "emo": None, "tag": "voice_emma"},
    "silence": {"aud": SOULX / "outputs" / "silence_5s.wav", "emo": None, "tag": "silence"},
    "happy": {"aud": SOULX / "outputs" / "speech_5s.wav", "emo": "happy", "tag": "speech_happy"},
}


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return round(float(line.split()[1]) / 1024)
    except Exception:
        return -1
    return -1


class VramPoll:
    def __init__(self):
        self.peak, self._stop = 0, False

    def _loop(self):
        while not self._stop:
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True,
                                   text=True, timeout=5).stdout.strip()
                self.peak = max(self.peak, int(o.split()[0]))
            except Exception:
                pass
            time.sleep(0.2)

    def __enter__(self):
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self.t.join(timeout=2)


def run_once(cfg, out_mp4, seed=15):
    import argparse
    from generate import InferenceAgent, InferenceOptions
    opt, _ = InferenceOptions().initialize(argparse.ArgumentParser()).parse_known_args([])
    opt.rank, opt.ngpus = 0, 1
    opt.ckpt_path = str(HERE / "checkpoints" / "float.pth")
    opt.wav2vec_model_path = str(HERE / "checkpoints" / "wav2vec2-base-960h")
    opt.audio2emotion_path = str(HERE / "checkpoints" / "wav2vec-english-speech-emotion-recognition")
    t0 = time.perf_counter()
    agent = InferenceAgent(opt)
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    data = agent.data_processor.preprocess(str(PORTRAIT), str(cfg["aud"]), no_crop=False)
    t_pre = time.perf_counter() - t1
    emo = cfg["emo"] or "S2E"
    t2 = time.perf_counter()
    with VramPoll() as vp:
        d_hat = agent.G.inference(data=data, a_cfg_scale=2.0, r_cfg_scale=1.0,
                                  e_cfg_scale=1.0,
                                  emo=emo if cfg["emo"] else "S2E",
                                  nfe=10, seed=seed)["d_hat"]
    t_inf = time.perf_counter() - t2
    t3 = time.perf_counter()
    agent.save_video(d_hat, str(out_mp4), str(cfg["aud"]))
    t_save = time.perf_counter() - t3
    import cv2
    n = int(cv2.VideoCapture(str(out_mp4)).get(cv2.CAP_PROP_FRAME_COUNT))
    return {"load_s": round(t_load, 2), "preprocess_s": round(t_pre, 2),
            "inference_s": round(t_inf, 2), "save_s": round(t_save, 2),
            "total_s": round(time.perf_counter() - t0, 2),
            "frames": n, "inf_fps": round(n / t_inf, 2),
            "vram_peak_MB": vp.peak, "rss_MB": rss_mb()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="speech")
    ap.add_argument("--warm2", action="store_true")
    ap.add_argument("--all", action="store_true", dest="all_")
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    if a.all_:
        for name in CONFIGS:
            cmd = [sys.executable, str(HERE / "run_battery.py"), "--config", name]
            if a.warm2:
                cmd.append("--warm2")
            r = subprocess.run(cmd, capture_output=True, text=True)
            print(r.stdout[-1500:] if r.stdout else r.stderr[-1500:])
        return
    cfg = CONFIGS[a.config]
    t_start = time.perf_counter()
    m1 = run_once(cfg, RUNS / f"float_{cfg['tag']}.mp4")
    m1["ttff_cold_s"] = round(time.perf_counter() - t_start, 2)
    print(json.dumps({"run": "cold", **m1}, indent=2))
    if a.warm2:
        t_start = time.perf_counter()
        m2 = run_once(cfg, RUNS / f"float_{cfg['tag']}_warm.mp4")
        m2["ttff_warm_s"] = round(time.perf_counter() - t_start, 2)
        print(json.dumps({"run": "warm", **m2}, indent=2))
    (RUNS / f"metrics_{cfg['tag']}.json").write_text(json.dumps(
        {"cold": m1, **({"warm": m2} if a.warm2 else {})}, indent=2))


if __name__ == "__main__":
    main()
