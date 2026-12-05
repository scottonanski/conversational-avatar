#!/usr/bin/env python3
"""05_graph.py v4 (Checkpoint 4) — cut-aware, resolution-aware compatibility graph.

Changes from v3:
- Tightened expressive gate (Checkpoint 3 leakage fix): smile>0.5, vel<0.02, ap<0.08.
- Automatic cuts (library/cuts.json) split runs; no sequence crosses a cut.
- Candidate pool: conversation_30s + listening_30s + listening_30s_new
  (gemini/vaxNU expressive remain eligible; selection decides on merit).
- Native-resolution sharpness audit per source; cross-resolution joins carry an
  explicit penalty term and are reported (E2 vs E3 evaluates the visual effect).
- Hard edges (score>0.09) are UNAVAILABLE: excluded from playback, listed rejected.
- WIN=24 wider endpoint search; min clip 20f; prefer long; minimize repeats.
"""
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIN = 24
HARD = 0.09
MIN_CLIP = 20

SOURCES = {"conversation_30s": 722, "gemini_generated": 240, "vaxNU": 145,
           "listening_30s": 722, "listening_30s_new": 722}
NATIVE = {"conversation_30s": 960, "gemini_generated": 720, "vaxNU": 544,
          "listening_30s": 544, "listening_30s_new": 544}


def load_metrics():
    return list(csv.DictReader(open(ROOT / "library" / "metrics.csv")))


def feat_for(src, idx):
    d = np.load(ROOT / "library" / "landmarks" / f"{src}_f{idx:06d}.npz")
    xyz = d["xyz"][:, :2].astype(np.float64)
    eye = float(np.linalg.norm(xyz[33] - xyz[263])) + 1e-9
    ap = float(np.linalg.norm(xyz[13] - xyz[14]) / eye)
    centroid = xyz.mean(axis=0)
    return xyz, eye, ap, centroid


def native_sharpness():
    """Laplacian variance on NATIVE-resolution samples (24/source). Quantifies the
    544-vs-960 detail gap honestly: upscaled analysis copies cannot restore it."""
    out = {}
    for src in SOURCES:
        vals = []
        for k in range(24):
            i = (k * 30) % SOURCES[src]
            r = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i",
                 str(ROOT / "assets" / {"conversation_30s": "conversation_30s.mp4",
                                        "gemini_generated": "gemini_generated_video_a689f19c.mp4",
                                        "vaxNU": "vaxNU.mp4", "listening_30s": "listening_30s.mp4",
                                        "listening_30s_new": "listening_30s_new.mp4"}[src]),
                 "-vf", f"select='eq(n\\,{i})'", "-vsync", "vfr", "-f", "rawvideo",
                 "-pix_fmt", "gray", "-"], capture_output=True)
            w, h = (NATIVE[src], NATIVE[src]) if src != "gemini_generated" else (720, 720)
            # gemini native is 1280x720 container; sample center column only
            arr = np.frombuffer(r.stdout, np.uint8)
            if src == "gemini_generated":
                arr = arr.reshape(720, 1280)[:, 280:1000]
            else:
                arr = arr.reshape(NATIVE[src], NATIVE[src])
            vals.append(float(cv2.Laplacian(arr, cv2.CV_64F).var()))
        out[src] = {"n": NATIVE[src], "mean_sharp": round(float(np.mean(vals)), 1)}
    return out


def main():
    rows = load_metrics()
    by_row = {(m["source"], int(m["frame_index"])): m for m in rows}
    cuts = json.load(open(ROOT / "library" / "cuts.json"))
    cut_after = {src: {c["between"][0] for c in cs} for src, cs in cuts.items()}
    sharp = native_sharpness()
    print("native sharpness:", sharp, flush=True)
    s960 = sharp["conversation_30s"]["mean_sharp"]
    # aperture series per source
    ap_series = {}
    for src, n in SOURCES.items():
        ap_series[src] = np.array([feat_for(src, i)[2] for i in range(n)])
    labels = {}
    for (src, idx) in by_row:
        if src == "portrait":
            continue
        ap = ap_series[src][idx]
        n = SOURCES[src]
        seg = ap_series[src][max(0, idx - 3):min(n, idx + 4)]
        rng = float(seg.max() - seg.min())
        vel = float(abs(ap_series[src][min(idx + 1, n - 1)] - ap_series[src][max(idx - 1, 0)]))
        smile = float(by_row[(src, idx)].get("smile") or 0)
        if ap < 0.025 and rng < 0.015:
            labels[(src, idx)] = "relaxed"
        elif smile > 0.5 and vel < 0.02 and ap < 0.08:
            labels[(src, idx)] = "expressive"
        else:
            labels[(src, idx)] = "speech"
    # cut-aware runs of listening frames
    clips = []
    for src, n in SOURCES.items():
        idxs = sorted(i for (s, i) in labels if s == src and labels[(s, i)] in ("relaxed", "expressive"))
        run, prev = [], None
        for i in idxs:
            if prev is not None and (i != prev + 1 or (prev in cut_after.get(src, set()))):
                if len(run) >= MIN_CLIP:
                    clips.append((src, run))
                run = []
            run.append(i)
            prev = i
        if len(run) >= MIN_CLIP:
            clips.append((src, run))
    # split long runs into <=96f windows (graph maneuverability)
    wins = []
    for src, run in clips:
        for i in range(0, len(run), 96):
            ch = run[i:i + 96]
            if len(ch) >= MIN_CLIP:
                wins.append({"source": src, "entry": ch[0], "exit": ch[-1], "n": len(ch)})
    print(f"candidate windows: {len(wins)} " +
          str({s: sum(1 for c in wins if c['source'] == s) for s in SOURCES}), flush=True)

    def compat(a_src, a_exit, b_src, b_entry):
        xyzA, eyeA, apA, cA = feat_for(a_src, a_exit)
        xyzB, eyeB, apB, cB = feat_for(b_src, b_entry)
        l_rms = float(np.sqrt(((xyzA - xyzB) ** 2).sum(axis=1).mean()))
        ra = by_row[(a_src, a_exit)]
        rb = by_row[(b_src, b_entry)]
        cfgd = float(np.linalg.norm(np.array(
            [apA, float(ra.get("blink") or 0), float(ra.get("smile") or 0), float(ra.get("jawOpen") or 0)]) -
            np.array([apB, float(rb.get("blink") or 0), float(rb.get("smile") or 0),
                      float(rb.get("jawOpen") or 0)])))
        headd = float(np.linalg.norm(cA - cB)) + abs(eyeA - eyeB) * 2.0

        def vel(src, idx):
            n = SOURCES[src]
            xa = feat_for(src, max(0, idx - 2))[0]
            xb = feat_for(src, min(n - 1, idx + 2))[0]
            return (xb - xa).mean(axis=0)
        veld = float(np.linalg.norm(vel(a_src, a_exit) - vel(b_src, b_entry)) * 50.0)
        # explicit cross-resolution penalty (reported, not hidden)
        sa, sb = sharp[a_src]["mean_sharp"], sharp[b_src]["mean_sharp"]
        resd = abs(sa - sb) / max(sa, sb)
        resp = 0.05 * resd
        score = 0.38 * l_rms + 0.24 * cfgd + 0.14 * headd + 0.09 * cfgd + 0.10 * veld + resp
        return score, {"l_rms": l_rms, "cfg": cfgd, "head": headd, "vel": veld,
                       "res_pen": round(resp, 5),
                       "cross_res": NATIVE[a_src] != NATIVE[b_src]}

    def best_join(a, b):
        best = None
        for da in range(0, min(WIN, a["n"] // 2) + 1):
            for db in range(0, min(WIN, b["n"] // 2) + 1):
                ae, be = a["exit"] - da, b["entry"] + db
                if ae <= a["entry"] or be >= b["exit"]:
                    continue
                s, parts = compat(a["source"], ae, b["source"], be)
                if s > HARD:
                    continue  # unavailable edge — never eligible for playback
                if best is None or s < best[0]:
                    best = (s, ae, be, parts)
        return best

    # count rejected (no eligible join under HARD) for the report
    rejected_pairs = 0
    # greedy 30s path: longest-first start, forbid reuse until pool exhausted
    pool = sorted(wins, key=lambda c: -c["n"])
    path = [dict(pool[0])]
    used = {0}
    total = path[0]["exit"] - path[0]["entry"]
    transitions, skipped = [], 0
    while total < 720 and len(path) < 40:
        a = path[-1]
        cands = []
        for j, b in enumerate(pool):
            if j in used:
                continue
            bj = best_join(a, b)
            if bj is None:
                skipped += 1
                continue
            pen = 0.01 * (1.0 - min(1.0, b["n"] / 80.0))
            cands.append((bj[0] + pen, j, b, bj))
        if not cands:
            break  # pool exhausted without eligible joins — stop, don't force
        cands.sort(key=lambda x: x[0])
        s, j, b, (score, ae, be, parts) = cands[0]
        transitions.append({"from": f"{a['source']}[{a['entry']}-{a['exit']}]",
                            "to": f"{b['source']}[{b['entry']}-{b['exit']}]",
                            "use_exit": ae, "use_entry": be,
                            "trim_exit_by": a["exit"] - ae, "trim_entry_by": be - b["entry"],
                            "score": round(score, 5),
                            "parts": {k: (round(v, 5) if isinstance(v, float) else v)
                                      for k, v in parts.items()},
                            "cross_res": parts["cross_res"]})
        path.append({"source": b["source"], "entry": be, "exit": b["exit"], "n": b["exit"] - be})
        used.add(j)
        total += b["exit"] - be
    # E1 order: listening-only, longest first (native sequences, minimal synthesis)
    listening_pool = sorted([c for c in wins if c["source"].startswith("listening")],
                            key=lambda c: -c["n"])
    lab_count = {"relaxed": 0, "expressive": 0, "speech": 0}
    for v in labels.values():
        lab_count[v] += 1
    out = {"clips": path, "transitions": transitions,
           "total_frames": int(sum(c["exit"] - c["entry"] for c in path)),
           "listening_windows": listening_pool,
           "rejected_unavailable_joins": skipped,
           "note": "Hard edges (>0.09) unavailable. No cut crossings. No forced connections."}
    json.dump(out, open(ROOT / "library" / "graph.json", "w"), indent=2)
    json.dump({"labels": lab_count, "native_sharpness": sharp,
               "candidate_windows": len(wins),
               "listening_seconds": round(sum(c["n"] for c in listening_pool) / 24, 1)},
              open(ROOT / "measurements" / "graph.json", "w"), indent=2)
    print(json.dumps({"labels": lab_count, "path_clips": len(path),
                       "transitions": len(transitions),
                       "cross_res_joins": sum(1 for t in transitions if t["cross_res"]),
                       "rejected": skipped,
                       "mean_score": round(float(np.mean([t["score"] for t in transitions])), 5)
                       if transitions else None}, indent=2))
    for t in transitions:
        print(f"  {t['from']} -> {t['to']} score={t['score']}"
              f"{' CROSS-RES' if t['cross_res'] else ''}")


if __name__ == "__main__":
    raise SystemExit(main())
