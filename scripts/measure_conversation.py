"""Quantify response timing and gaze proxies from rendered 729-point tracks."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def audio_bounds(pcm):
    """First and last nonquiet 10 ms bin, reported in milliseconds."""
    rms = np.sqrt(np.mean(pcm.reshape(-1, 240)**2, axis=1))
    bins = np.flatnonzero(rms >= .03*rms.max())
    return 10*int(bins[0]), 10*(int(bins[-1])+1)


def runs(active, minimum):
    change = np.diff(np.r_[False, active, False].astype(int))
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1))
            if b-a >= minimum]


def shape_timing(key, face, region, pcm):
    voice_ms, _ = audio_bounds(pcm)
    xy = face["xy"][region]
    # Normalize projected face scale. GNM v4 lip corners are template
    # landmarks 510 and 135. Corner lift and aperture are roll corrected.
    width = np.linalg.norm(xy[:, 510] - xy[:, 135], axis=1)
    distance = np.linalg.norm(xy[:, 175] - xy[:, 546], axis=1)
    features = np.column_stack([width, face["lift"][region], face["gap"][region]])
    features *= (distance[0]/distance)[:, None]
    departure = np.linalg.norm(features-features[0], axis=1)
    changes = runs(departure >= 2.5, 2)
    shapes = changes[0][0]*40 if changes else None
    openings = runs(features[:, 2] > 4., 2)
    opened = openings[0][0]*40 if openings else None
    return dict(scene=key, first_sound_ms=voice_ms, lip_shape_ms=shapes, opening_ms=opened,
                shape_lead_ms=voice_ms-shapes if shapes is not None else None,
                opening_lead_ms=voice_ms-opened if opened is not None else None)


def gaze(key, role, face, section, origin, threshold):
    """Departure from Kate's own resting iris position, not measured eye contact."""
    eye = face["lid"][section] >= 6.
    x = face["gaze"][section]
    distance = np.linalg.norm(x-origin, axis=1)
    # Require at least four consecutive visible samples. Do not count
    # blinks as evidence of a glance, a return or time on the listener.
    departures = runs(eye & (distance > threshold), 4)
    last = np.flatnonzero(eye)[-4:]
    return dict(scene=key, role=role, eye_width_fraction=threshold, frames=len(x),
                visible=int(eye.sum()), near_rest=int(((distance <= threshold) & eye).sum()),
                departures=len(departures), away_frames=sum(b-a for a, b in departures),
                returned=int(np.median(distance[last]) <= threshold) if departures and len(last) else None)


def reactions(key, paths, info):
    current, baseline = paths
    start, end = audio_bounds(sf.read(current/f"{key}.wav", dtype="float32")[0][:info["listening"]*960])
    now, old = [np.load(p/f"{key}.npy", mmap_mode="r") for p in paths]
    with (np.load(current/f"{key}.face.npz") as face,
          np.load(baseline/f"{key}.face.npz") as control):
        for event in info["responses"]:
            a = event["at"]
            seg = slice(a, a+event["length"])
            diff = np.mean(np.abs(now[seg, 110:380, 123:390].astype(np.float32) -
                                  old[seg, 110:380, 123:390]), axis=(1, 2, 3))
            visible = runs(diff > 2., 2)
            if not visible:
                raise AssertionError(f"No measurable response: {key} {event}")
            j = a+visible[0][0]
            peak = int(diff.argmax())
            eyes = lambda d: d["xy"][seg][:, [175, 546], 1].mean(1)
            yield dict(scene=key, source=event["source"], response=event["kind"],
                       guest_first_ms=start, guest_last_ms=end, request_ms=40*event["request"],
                       first_difference_ms=40*j, relative_to_end_ms=40*j-end,
                       peak_frame=a+peak, peak_face_mae=round(float(diff.max()), 2),
                       eye_drop_px=round(float((eyes(face)-eyes(control))[peak]), 2),
                       **{k+"_delta_px": round(float((face[k][seg]-control[k][seg])[peak]), 2)
                          for k in ("brow", "lift", "gap", "lid")})


def write(path, items):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)


def measure(root):
    speech, movements, glances = [], [], []
    with np.load(root/"after/listening.face.npz") as idle:
        origin = np.median(idle["gaze"][idle["lid"] >= 6.], axis=0)
    for group in ["after", "dialogue", "listener/live"]:
        folder = root/group
        for key, info in json.loads((folder/"metrics.json").read_text()).items():
            if "speech" not in info:
                continue
            pcm, sr = sf.read(folder/f"{key}.wav", dtype="float32")
            assert sr == 24000
            sections = []
            if group == "listener/live":
                baseline = root/"listener/quiet"
                assert np.array_equal(sf.read(baseline/f"{key}.wav", dtype="float32")[0], pcm)
                movements.extend(reactions(key, (folder, baseline), info))
                guest = audio_bounds(pcm[:info["listening"]*960])
                sections.append(("listening", slice(guest[0]//40, (guest[1]+39)//40)))
                pos, n = info["kate_at"], info["kate_frames"]
            else:
                pos, n = info["pre"], info["speech"]
            region = slice(pos, pos+n)
            audio = pcm[960*pos:960*(pos+n)]
            first, end = audio_bounds(audio)
            sections.append(("speaking", slice(pos+first//40, pos+(end+39)//40)))
            with np.load(folder/f"{key}.face.npz") as face:
                assert len(face["xy"]) == info["n"]
                speech.append(shape_timing(key, face, region, audio))
                for role, span in sections:
                    if role == "listening":
                        print(key, "max listening lip gap", round(float(max(face["gap"][span])), 2))
                    for threshold in (.04, .05, .06):
                        glances.append(gaze(key, role, face, span, origin, threshold))
    write(root/"speech-onsets.csv", speech)
    write(root/"listening-reactions.csv", movements)
    write(root/"gaze-proxies.csv", glances)
    for role in ("listening", "speaking"):
        for threshold in (.04, .05, .06):
            records = [r for r in glances if r["role"] == role and r["eye_width_fraction"] == threshold]
            near = sum(r["near_rest"] for r in records)/sum(r["visible"] for r in records)
            seconds = sum(r["frames"] for r in records)/25
            count = sum(r["departures"] for r in records)
            returns = [r["returned"] for r in records if r["returned"] is not None]
            print(role, threshold, "seconds", seconds, "near resting gaze", round(near, 3),
                  "runs/minute", round(60*count/seconds, 1), "mean seconds",
                  round(sum(r["away_frames"] for r in records)/25/max(1, count), 2),
                  "returned", sum(returns), "of", len(returns))
    for field in ("shape_lead_ms", "opening_lead_ms"):
        vals = np.array([r[field] for r in speech if r[field] is not None])
        print(field, "early", int(sum(vals > 0)), "of", len(vals),
              "min / median / max", np.percentile(vals, [0, 50, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    measure(parser.parse_args().root)
