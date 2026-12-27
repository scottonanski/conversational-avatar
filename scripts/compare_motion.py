"""Build and check the synced review from paired headless Coordinator outputs."""
from pathlib import Path
import argparse
import csv
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import soundfile as sf

LABELS = {"listening": "Listening", "thinking": "Thinking", "neutral": "Neutral speech",
          "long": "Long reply", "humour": "Humour  /  streaming", "concern": "Concern",
          "effort": "Effort", "tension": "Tension", "handoff": "Moving handoff",
          "interruption": "Interruption"}


def sync(gap, pcm):
    """Envelope correlation lag, positive if the mouth follows audio."""
    envelope = np.log1p(100*np.mean(pcm.reshape(-1,960)**2, axis=1)**.5)
    scores = {}
    for offset in range(-5, 6):
        scores[offset] = np.corrcoef(gap[5+offset:len(gap)-5+offset], envelope[5:-5])[0,1]
    return max(scores, key=scores.get), round(float(scores[0]), 3)


def metrics(folder, key, info, pcm):
    with np.load(folder / f"{key}.face.npz") as f:
        a = dict(f)
    n = info["n"]
    assert a["xy"].shape == (n,729,2)
    xy = a["xy"]
    # Camera-relative displacement of the nose from the outer eye midpoint.
    head = (xy[:,1,0] - xy[:,[175,546],0].mean(1))/(xy[:,175,0]-xy[:,546,0])
    open_eye = a["lid"] >= 6
    low = ~open_eye
    starts = np.where(np.diff(np.r_[False, low, False].astype(int)) == 1)[0]
    ends = np.where(np.diff(np.r_[False, low, False].astype(int)) == -1)[0]
    row = dict(run=folder.name, scenario=key, frames=n,
               gaze_x_p95=np.percentile(abs(a["gaze"][open_eye,0]),95),
               head_x_span=np.ptp(head), low_lid_events=len(starts),
               low_lid_max_frames=int(max(ends-starts,default=0)),
               jump_p95=np.percentile(a["jump"][1:],95), jump_max=a["jump"].max(),
               ttff_ms=None, gpu_peak_mib=max((x["peak_mb"] for x in info["renders"]),default=None),
               sync_lag_frames=None, sync_r=None, end_jump=None, handoff_jump=None, closure_frames=None)
    if "speech" in info:
        start = info["pre"]
        end = start + info["speech"]
        row.update(ttff_ms=info["speech_renders"][0]["first_ms"], end_jump=a["jump"][end],
                   handoff_jump=a["jump"][start] if start else None,
                   closure_frames=int((a["gap"][start:end] < 2).sum()))
        row["sync_lag_frames"], row["sync_r"] = sync(a["gap"][start:end],pcm[start*960:end*960])
    return {k: round(float(v),4) if isinstance(v,(float,np.floating)) else v for k,v in row.items()}


def compare_speech(root, candidate):
    """Use the same idle model with refinement disabled as a contact reference."""
    control = json.loads((root / "control/metrics.json").read_text())
    rows, cues = [], []
    for key, info in candidate.items():
        if "speech" not in info:
            continue
        ref = control[key]
        assert not ref.get("trace")
        assert all(info[k] == ref[k] for k in ("n", "audio_sha256", "pre", "speech", "sentences"))
        assert [r["seed"] for r in ref["speech_renders"]] == [r["seed"] for r in info["speech_renders"]]
        start, n = info["pre"], info["speech"]
        with np.load(root / "control" / f"{key}.face.npz") as a, \
                np.load(root / "after" / f"{key}.face.npz") as b:
            speech = slice(start, start+n)
            g, h = a["gap"][speech], b["gap"][speech]
            correlations = [np.corrcoef(g[3:-3], h[3+j:n-3+j])[0, 1] for j in range(-3, 4)]
            contact = g < 2
            rows.append(dict(case=key, n=n, gap_lag=int(np.argmax(correlations))-3,
                             gap_corr=round(correlations[3], 4), contact_slots=int(contact.sum()),
                             opened_over_4_px=int((contact & (h > 4)).sum()),
                             p95_gap_error=round(np.percentile(abs(h-g), 95), 2),
                             lid_mae=round(np.mean(abs(a["lid"][speech]-b["lid"][speech])), 2),
                             brow_mae=round(np.mean(abs(a["brow"][speech]-b["brow"][speech])), 2)))
            for event in info["trace"]:
                if event["tag"] == "lip" or event["slot"] >= n:
                    continue
                j = start + event["slot"]
                window = slice(max(start, j-4), min(start+n, j+5))
                cues.append(dict(case=key, slot=j, clip=event["clip"], tag=event["tag"],
                                 **{k+"_delta_px": round(np.mean(b[k][window]-a[k][window]), 2)
                                    for k in ("lift", "brow", "gap", "lid")}))
    for filename, data in (("speech-control.csv", rows), ("cues.csv", cues)):
        with (root / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print("FLOAT contact proxy", sum(r["contact_slots"] for r in rows), "frames,",
          sum(r["opened_over_4_px"] for r in rows), "opened above 4 px")


def compare(root):
    paths = [root/"before",root/"after"]
    base, candidate = [json.loads((p/"metrics.json").read_text()) for p in paths]
    rows, sounds, events = [], [], []
    total = 0
    for key, title in LABELS.items():
        a, b = base[key], candidate[key]
        assert a["audio_sha256"] == b["audio_sha256"] and a["n"] == b["n"]
        assert a.get("pre") == b.get("pre") and a.get("speech") == b.get("speech")
        assert [r["seed"] for r in a.get("speech_renders",[])] == [r["seed"] for r in b.get("speech_renders",[])]
        pcm, sr = sf.read(paths[0]/f"{key}.wav", dtype="float32")
        assert sr == 24000 and len(pcm) == a["n"]*960
        assert np.array_equal(pcm, sf.read(paths[1]/f"{key}.wav",dtype="float32")[0])
        sounds.append(pcm)
        for folder, info in zip(paths,(a,b)):
            rows.append(metrics(folder,key,info,pcm))
        for j, (_, clip, local) in enumerate(b["events"]):
            if clip and clip.startswith("learned_") and local == 0:
                events.append([int(clip.split("_")[1]), key, j, total+j, "gesture", clip, ""])
        for event in b.get("trace",[]):
            if event["slot"] < b["speech"]:
                j = b["pre"]+event["slot"]
                events.append([event["clip"], key, j, total+j, event["tag"], event["source"],
                               event.get("strength","")])
        total += a["n"]
    expected = set(candidate["listening"]["enabled_takes"])
    assert expected and all(set(scene["enabled_takes"]) == expected for scene in candidate.values())
    assert set(e[0] for e in events) == expected, (expected, set(e[0] for e in events))
    if (root / "control/metrics.json").is_file():
        compare_speech(root, candidate)
    with (root/"render-trace.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip","scenario","slot","video_frame","role","source_or_gesture","lip_influence"])
        w.writerows(events)
    with (root/"measurements.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    encode(root, paths, base, sounds, LABELS, "KATE-comparison")
    lines = {k: LABELS[k] for k in ("humour", "concern")}
    encode(root, paths, base, [a for k, a in zip(LABELS, sounds) if k in lines], lines, "KATE-expressions")
    print("Matched audio, speech seeds and all", len(expected), "traced takes")


def encode(root, paths, base, sounds, labels, name):
    total = sum(base[key]["n"] for key in labels)
    soundtrack = root/f"{name}-shared.wav"
    sf.write(soundtrack, np.concatenate(sounds), 24000)
    output = root/f"{name}.partial.mp4"
    font = ImageFont.truetype("DejaVuSans.ttf",18)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf",18)
    with subprocess.Popen([
        "ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1024x606","-r","25",
        "-i","-","-i",str(soundtrack),"-c:v","libx264","-threads","5","-preset","fast","-crf","15",
        "-pix_fmt","yuv420p","-c:a","aac","-b:a","160k","-movflags","+faststart",str(output)
    ], stdin=subprocess.PIPE) as proc:
        for i, (key,title) in enumerate(labels.items()):
            a,b = [np.load(p/f"{key}.npy",mmap_mode="r") for p in paths]
            assert a.shape == b.shape == (base[key]["n"],512,512,3)
            image = Image.new("RGB",(1024,606),"#10161b")
            draw = ImageDraw.Draw(image)
            draw.text((20,22),"Previous Kate",font=bold,anchor="lm",fill="#f4f6f7")
            draw.text((532,22),"New Kate",font=bold,anchor="lm",fill="#89ebcf")
            draw.text((20,579),f"{i+1:02}    {title}",font=font,anchor="lm",fill="#f4f6f7")
            draw.text((1004,579),"K.A.T.E.    /    25 fps",anchor="rm",font=font,fill="#bcc8d2")
            canvas = np.array(image)
            for j, (left,right) in enumerate(zip(a,b)):
                canvas[45:557,:512] = left
                canvas[45:557,512:] = right
                canvas[-3:,:int(1024*(j+1)/len(a))] = (137,235,207)
                proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Comparison mux failed")
    streams = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_streams",
                                                 "-of","json",str(output)]))["streams"]
    video, audio = streams
    assert int(video["nb_read_frames"]) == total and video["avg_frame_rate"] == "25/1"
    assert abs(float(video["duration"])-float(audio["duration"])) < .001
    assert float(video["start_time"]) == float(audio["start_time"]) == 0.
    output.replace(root / f"{name}.mp4")
    print(name, total, "decoded frames, 25 fps, duration", video["duration"], "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    compare(parser.parse_args().root)
