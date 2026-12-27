"""Make a single-avatar video and check encoded pixels, timestamps and speech."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.signal import correlate
import soundfile as sf


def single(root, folder, keys, output):
    source = root/folder
    pcm = []
    for key in keys:
        audio, sr = sf.read(source/f"{key}.wav", dtype="float32")
        assert sr == 24000 and audio.ndim == 1
        pcm.append(audio)
    soundtrack = output.with_suffix(".wav")
    sf.write(soundtrack, np.concatenate(pcm), 24000)
    tmp = output.with_suffix(".partial.mp4")
    with subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "512x512",
        "-r", "25", "-i", "-", "-i", str(soundtrack), "-c:v", "libx264", "-threads", "4",
        "-preset", "fast", "-crf", "13", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart", str(tmp),
    ], stdin=subprocess.PIPE) as proc:
        for key, audio in zip(keys, pcm):
            images = np.load(source/f"{key}.npy", mmap_mode="r")
            assert images.shape == (len(audio)//960, 512, 512, 3)
            for frame in images:
                proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Single-face encode failed")
    tmp.replace(output)


def verify(root, movie, folders, keys):
    runs = [json.loads((root/s/"metrics.json").read_text()) for s in folders]
    paired = len(runs) == 2
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                               "-of", "json", str(movie)]))
    video, audio = info["streams"]
    assert video["avg_frame_rate"] == "25/1" and audio["sample_rate"] == "24000"
    assert video["start_time"] == audio["start_time"] == "0.000000"
    total = sum(runs[0][key]["n"] for key in keys)
    assert float(video["duration"]) == float(audio["duration"]) == total/25
    points = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
        "frame=pts_time", "-of", "json", str(movie)]))["frames"]
    assert len(points) == total
    np.testing.assert_allclose([float(p["pts_time"]) for p in points], np.arange(total)/25,
                               rtol=0., atol=1.e-6)
    decoded = np.frombuffer(subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(movie), "-map", "0:a:0", "-f", "f32le", "-"]), np.float32)
    assert 0 <= len(decoded)-total*960 < 1024
    shape = (606, 1024, 3) if paired else (512, 512, 3)
    y = 45 if paired else 0
    report = dict(file=movie.name, frames=total, seconds=total/25,
                  sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),
                  fps=25, sample_rate=24000, trailing_aac_samples=len(decoded)-total*960, scenes={})
    index = 0
    with subprocess.Popen([
        "ffmpeg", "-v", "error", "-threads", "3", "-i", str(movie), "-map", "0:v:0",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE) as proc:
        for key in keys:
            meta = runs[0][key]
            assert all(m[key]["audio_sha256"] == meta["audio_sha256"] for m in runs)
            count = meta["n"]
            inputs = [np.load(root/f/f"{key}.npy", mmap_mode="r") for f in folders]
            differences = []
            for j in range(count):
                buf = proc.stdout.read(int(np.prod(shape)))
                frame = np.frombuffer(buf, np.uint8).reshape(shape)
                differences.append([np.mean(cv2.absdiff(frame[y:y+512, i*512:(i+1)*512], a[j]))
                                    for i, a in enumerate(inputs)])
            assert np.max(differences) < 5, (key, np.max(differences))
            checks = dict(start=index/25, frames=count, max_rgb_mae=np.max(differences, axis=0).tolist())
            if "speech" in meta:
                original, sr = sf.read(root/folders[0]/f"{key}.wav", dtype="float32")
                assert sr == 24000
                a = meta["pre"]*960
                b = a+meta["speech"]*960
                x = decoded[index*960+a:index*960+b]
                target = original[a:b]
                lag = int(np.argmax(correlate(x, target, method="fft"))-len(target)+1)
                corr = float(np.corrcoef(x, target)[0, 1])
                assert lag == 0 and corr > .97, (key, lag, corr)
                checks.update(aac_lag_samples=lag, audio_correlation=corr)
            report["scenes"][key] = checks
            index += count
        assert not proc.stdout.read(1) and proc.wait() == 0 and index == total
    movie.with_suffix(".verified.json").write_text(json.dumps(report, indent=2)+"\n")
    print(movie.name, total, "frames, exact PTS, all decoded speech segments at zero waveform lag",
          "max RGB MAE", np.max([v["max_rgb_mae"] for v in report["scenes"].values()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folder", default="after")
    parser.add_argument("--name", default="KATE")
    parser.add_argument("--dialogue", action="store_true")
    args = parser.parse_args()
    meta = json.loads((args.root/args.folder/"metrics.json").read_text())
    keys = [key for key in meta if not args.dialogue or "speech" in meta[key]]
    movie = args.root/f"{args.name}.mp4"
    single(args.root, args.folder, keys, movie)
    verify(args.root, movie, [args.folder], keys)
    if not args.dialogue:
        verify(args.root, args.root/"KATE-comparison.mp4", ["before", args.folder], keys)
        verify(args.root, args.root/"KATE-expressions.mp4", ["before", args.folder], ["humour", "concern"])
