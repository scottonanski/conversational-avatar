"""Encode every verified PNG in the same coordinate system as the portrait."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from app.animation.visual import VisualEngine, portrait_path
from scripts.build_motion_cache import apply_fixed_crop, detect_fixed_crop_box, file_sha256


def inventory(corpus, meta):
    with (corpus / "manifest.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 145*len(meta["clips"]) or len(meta["clips"]) < 16:
        raise ValueError("Expect the original takes plus every additional recording")
    sources = json.loads((corpus / "sources.json").read_text())
    if len(sources) != len(meta["clips"]):
        raise ValueError("Model and training inventory differ")
    for i, clip in enumerate(meta["clips"]):
        if (clip["id"] != i or clip["sha256"] != sources[i]["sha256"]
                or file_sha256(corpus / f"tracks/{i:02}.npz") != sources[i]["tracks_sha256"]):
            raise ValueError(f"Wrong motion data for take {i}")
    for k, row in enumerate(rows):
        i, j = divmod(k, 145)
        if ((int(row["clip"]), int(row["frame_0"])) != (i, j)
                or row["file"] != f"{i:02}_{j:04}.png"
                or row["video"] != meta["clips"][i]["local_file"]
                or float(row["weight"]) != (.5 if i in (8, 15) else 1.)):
            raise ValueError(f"Unexpected corpus record {k}")
    if sorted(p.name for p in (corpus / "frames").iterdir()) != [row["file"] for row in rows]:
        raise ValueError("Unexpected file in training folder")
    return rows


def source_image(corpus, row):
    path = corpus / "frames" / row["file"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["png_sha256"]:
        raise ValueError(f"Modified training frame {path}")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.shape != (544, 544, 3) or hashlib.sha256(bgr).hexdigest() != row["decoded_bgr_sha256"]:
        raise ValueError(f"Bad frame data {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def prepare(corpus, data, work):
    started = time.perf_counter()
    meta = json.loads(str(data["meta_json"]))
    rows = inventory(corpus, meta)
    if (file_sha256(portrait_path()) != meta["portrait_sha256"]
            or file_sha256(Path(meta["checkpoint_path"])) != meta["checkpoint_sha256"]):
        raise ValueError("Source model or portrait changed")
    if any((work / f).exists() for f in ("source.npy", "motion.npz")):
        raise FileExistsError("Select a fresh output directory for the training records")
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(15)
    engine = VisualEngine()
    model, processor = engine.model, engine.agent.data_processor
    torch.backends.cudnn.benchmark = False
    portrait = processor.default_img_loader(str(portrait_path()))
    box = detect_fixed_crop_box(portrait, processor.fa)
    # A single square crop for the whole corpus keeps the original head
    # travel and avoids per-frame alignment, tracking or face stretching.
    crop = tuple(int(round(v*544/portrait.shape[0])) for v in box)
    image = processor.process_img(portrait)
    ref = processor.transform(image=image)["image"][None].cuda()
    _, ref_code, _ = model.encode_image_into_latent(ref)
    ae = model.motion_autoencoder
    center = ae.dec.direction(ref_code)
    q = ae.dec.direction(None).float()
    data["direction_Q"] = q.cpu().numpy()
    torch.testing.assert_close(center, ref_code @ q.T, rtol=1e-4, atol=1e-4)
    data["portrait_r_s"] = center[0].cpu().numpy()
    data["portrait_r_s_lambda"] = ref_code[0].cpu().numpy()
    print("Portrait", box, "fixed corpus crop", crop, "device", torch.cuda.get_device_name(0))
    shape = (len(rows), 512, 512, 3)
    source = np.lib.format.open_memmap(work / "source.npy", mode="w+", dtype=np.uint8, shape=shape)
    for i, clip in enumerate(meta["clips"]):
        start = i*145
        for j, row in enumerate(rows[start:start+145]):
            if data["valid"][i, j] != bool(int(row["tracked"])):
                raise ValueError("Wrong tracking mask")
            source[start+j] = apply_fixed_crop(source_image(corpus, row), crop)
        data["crop_boxes"][i] = crop
        clip["fixed_crop_box_mx_my_bs"] = list(crop)
        clip["frame_source"] = str(corpus / "frames")
        codes = []
        for j in range(0, 145, 4):
            end = start + min(j+4, 145)
            tensor = torch.from_numpy(source[start+j:end]).cuda().permute(0, 3, 1, 2)
            codes.append(ae.enc.enc_motion((tensor.float()/127.5 - 1.).contiguous()))
        alpha = torch.cat(codes)
        delta = alpha - alpha[int(data["neutral_indices"][i])]
        data["alpha"][i] = alpha.cpu().numpy()
        data["delta_alpha"][i] = delta.cpu().numpy()
        clip["delta_alpha_rms"] = float(delta.square().mean().sqrt())
        print(i, clip["name"], len(alpha), "encoded frames", round(time.perf_counter()-started, 1), flush=True)
    source.flush()
    meta.update(corpus_sha256=file_sha256(corpus / "manifest.csv"), crop_544=crop,
                input_sha256=hashlib.sha256(source).hexdigest(), schema_version="kate_all_frames")
    data["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(work / "motion.npz", **data)
    print("Source SHA-256", meta["input_sha256"])
    print("Encoded", len(source), "frames in", round(time.perf_counter()-started, 1), "s")
