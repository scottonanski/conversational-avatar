#!/usr/bin/env python3
"""03_segments.py — Level-1 photographic motion library (no morphing, no flow).

Preserves naturally occurring sequences. Proposes clips from metrics.csv:
- silent idle/listening stretches (speaking_like==0, >=12f) from conversation_30s
- blink events (blink>0.5, expand ±6f for natural open-close)
- smile inserts (smile>0.6 in gemini/vaxNU, kept as full smile ramp, not stills)
- speaking bursts (speaking_like==1 runs, tagged speaking — EXCLUDED from idle preview)

Writes library/clips.json. Curator accepts/rejects in viewer (Stage 2).
Does not force cross-source connections. Smaller convincing > larger with artifacts.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load():
    return list(csv.DictReader(open(ROOT / "library" / "metrics.csv")))

def runs(frames, pred, min_len):
    out, cur = [], []
    for r in frames:
        if pred(r):
            cur.append(r)
        else:
            if len(cur) >= min_len:
                out.append(cur)
            cur = []
    if len(cur) >= min_len:
        out.append(cur)
    return out

def main():
    rows = load()
    by_src = {}
    for r in rows:
        if r.get("face") != "1":
            continue
        by_src.setdefault(r["source"], []).append(r)
    for v in by_src.values():
        v.sort(key=lambda r: int(r["frame_index"]))
    clips = []
    cid = 0

    def add(source, fr, tag, kind, note=""):
        nonlocal cid
        entry = int(fr[0]["frame_index"]); exit_ = int(fr[-1]["frame_index"])
        clips.append({"id": f"c{cid:03d}", "_tag": tag, "source": source,
                      "entry": entry, "exit": exit_, "n": len(fr),
                      "dur_s": round(len(fr) / 24, 3), "kind": kind, "note": note,
                      "entry_ts": float(fr[0]["timestamp_s"]), "exit_ts": float(fr[-1]["timestamp_s"])})
        cid += 1

    conv = by_src.get("conversation_30s", [])
    # silent idle stretches — core of initial idle preview (NOT mouthing dialogue)
    for run in runs(conv, lambda r: r.get("speaking_like") == "0", 12):
        # cap at 96f (4s) to keep graph maneuverable; long runs split
        for i in range(0, len(run), 96):
            chunk = run[i:i + 96]
            if len(chunk) >= 12:
                smile_max = max(float(r["smile"]) for r in chunk)
                tag = "idle"
                if smile_max > 0.6:
                    tag = "idle-smile"
                add("conversation_30s", chunk, tag, "listening",
                    "silent; suitable for idle loop" + ("; smiles" if "smile" in tag else ""))
    # blinks (full open-close preserved)
    for r in conv:
        if float(r.get("blink") or 0) > 0.5:
            idx = int(r["frame_index"])
            seq = [x for x in conv if abs(int(x["frame_index"]) - idx) <= 6]
            if len(seq) >= 7:
                # avoid duplicate blink clips overlapping
                s0 = int(seq[0]["frame_index"])
                if not any(c["source"] == "conversation_30s" and c["_tag"] == "blink"
                           and abs(int(c["entry"]) - s0) < 8 for c in clips):
                    add("conversation_30s", sorted(seq, key=lambda x: int(x["frame_index"]))[:13],
                        "blink", "micro", "preserve full close-open; do not loop mechanically")
    # speaking bursts — tagged, excluded from idle by default
    for run in runs(conv, lambda r: r.get("speaking_like") == "1", 6):
        add("conversation_30s", run, "speaking-burst", "speaking",
            "REFERENCE ONLY — not for silent idle preview")
    # supplementary smiles — must earn inclusion; keep whole ramps
    for src in ("gemini_generated", "vaxNU"):
        fr = by_src.get(src, [])
        for run in runs(fr, lambda r: float(r.get("smile") or 0) > 0.5, 6):
            # expand ±12f to include ramp in/out for natural entry/exit
            s, e = int(run[0]["frame_index"]), int(run[-1]["frame_index"])
            exp = [x for x in fr if int(x["frame_index"]) >= max(0, s - 12)
                   and int(x["frame_index"]) <= e + 12]
            add(src, exp, "smile-offer", "expression",
                "candidate only — include iff transition-compatible, no forced graph edges")
    with open(ROOT / "library" / "clips.json", "w") as f:
        json.dump({"count": len(clips),
                   "note": "Level-1 photographic library. No morphing. speaking-burst excluded from idle.",
                   "clips": clips}, f, indent=2)
    idle = [c for c in clips if c["kind"] == "listening"]
    print(f"clips={len(clips)} idle_listening={len(idle)} "
          f"blinks={sum(1 for c in clips if c['_tag']=='blink')} "
          f"speaking={sum(1 for c in clips if c['kind']=='speaking')} "
          f"smile_offers={sum(1 for c in clips if c['_tag']=='smile-offer')}")
    print(f"idle total: {sum(c['n'] for c in idle)}f = {sum(c['n'] for c in idle)/24:.1f}s from primary alone")

if __name__ == "__main__":
    raise SystemExit(main())
