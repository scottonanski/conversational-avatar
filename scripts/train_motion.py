"""Fit KATE's small, regularized motion model. No FLOAT parameters are updated."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from app.animation.recorded_motion import TARGET_FPS, NATIVE_FPS, MAX_RELIABLE_YAW_DEG

HOLDOUT = (5, 11, 14)


def weights(valid, omit=()):
    """Separate visual evidence from tracking. Never join different runs."""
    w = np.ones(valid.shape, np.float64)
    w[[8, 15]] = .5
    w[list(omit)] = 0.
    edge = np.zeros_like(w)
    edge[:, 1:] = w[:, 1:] * (valid[:, 1:] == valid[:, :-1])
    return w, edge, w * valid


def ridge(x, y, w, penalty):
    keep = w > 0
    x, y = x[keep], y[keep]
    wx = x.T * w[keep]
    return np.linalg.solve(wx @ x + penalty*np.eye(x.shape[-1]), wx @ y)


def features(data):
    names = list(data["score_names"])
    scores = data["scores"].astype(float)

    def pair(key):
        return scores[:, :, [names.index(key + side) for side in ("Left", "Right")]].mean(-1)

    # Geometry stays in source pixels. Fit changes relative to the same
    # neutral frame used by the frozen encoder, not absolute pose offsets.
    g = data["geometry"].astype(float)
    labels = np.dstack([g[:, :, :3], scores[:, :, names.index("mouthPucker")],
                        scores[:, :, names.index("mouthFunnel")], data["euler_deg"],
                        g[:, :, 3:], data["blink_avg"], scores[:, :, names.index("browInnerUp")],
                        pair("browDown"), pair("eyeLookDown"), pair("eyeLookUp")])
    anchor = labels[np.arange(len(labels)), data["neutral_indices"]]
    return labels - anchor[:, None]


def fit(data, omit=()):
    x = data["delta_alpha"].astype(float)
    valid = data["valid"]
    w, edge, labelled = weights(valid, omit)
    # The code covariance includes even isolated untracked frames. Shrink
    # high-variance pose axes before learning a damped second-order predictor.
    gram = (x[w > 0].T * w[w > 0]) @ x[w > 0] / w.sum()
    values, vectors = np.linalg.eigh(gram)
    whitening = (vectors * (values + .05)**-.5) @ vectors.T
    velocity = np.zeros_like(x)
    velocity[:, 1:] = np.diff(x, axis=1) * (edge[:, 1:] > 0)[..., None]
    state = np.concatenate([x @ whitening, velocity], axis=-1)
    dynamics = ridge(state[:, :-1], velocity[:, 1:], edge[:, 1:], 15.)
    dynamics[:20] = whitening @ dynamics[:20]
    y = features(data)
    frontal = labelled * (np.abs(data["euler_deg"][:, :, 1]) <= MAX_RELIABLE_YAW_DEG)
    # Full labelled regression for pose, then specialize lip estimates for
    # frontal speech, where foreshortening is small.
    readout = ridge(x, y, labelled, 8.)
    readout[:, :5] = ridge(x, y[:, :, :5], frontal, 15.)
    # Permit pronunciation residuals only in directions that do not
    # change the learned head, gaze, lid or brow readouts.
    upper, _ = np.linalg.qr(readout[:, 5:])
    isolated = np.eye(20) - upper @ upper.T
    mouth, _ = np.linalg.qr(isolated @ readout[:, :5])
    return dict(dynamics=dynamics, readout=readout, mouth=mouth @ mouth.T,
                velocity=velocity, fit_weight=w, edge_weight=edge, label_weight=labelled)


def validate(data, omit):
    withheld = tuple(i for i in HOLDOUT if i not in omit)
    model = fit(data, (*omit, *withheld))
    x = data["delta_alpha"][list(withheld)].astype(float)
    v = np.diff(x, axis=1)
    state = np.concatenate([x[:, 1:-1], v[:, :-1]], axis=-1)
    pred = state @ model["dynamics"]
    gap = (x @ model["readout"])[..., 0]
    true_gap = features(data)[list(withheld), :, 0]
    # All three validation takes are fully tracked. No frames from the
    # validation takes, including their anchors, enter the fitted matrices.
    if not data["valid"][list(withheld)].all():
        raise ValueError("Unexpected missing validation labels")
    def rms(z):
        return float(np.mean(z*z)**.5)
    return dict(withheld=withheld, next_code_rmse=rms(v[:, 1:]-pred),
                hold_rmse=rms(v[:, 1:]), constant_velocity_rmse=rms(v[:, 1:]-v[:, :-1]),
                gap_mae_px=float(np.abs(gap-true_gap).mean()),
                gap_correlation=float(np.corrcoef(gap.ravel(), true_gap.ravel())[0, 1]))


def train(source, output, omit=()):
    if output.suffix != ".npz" or output.resolve() == source.resolve():
        raise ValueError("Keep the encoder cache separate")
    if bool(8 in omit) != bool(15 in omit):
        raise ValueError("Remove both duplicate vowel takes together")
    with np.load(source, allow_pickle=False) as f:
        data = dict(f)
    meta = json.loads(str(data["meta_json"]))
    if output.resolve().is_relative_to(Path(meta["source_videos_dir"]).resolve()):
        raise ValueError("Write the model outside the source footage directory")
    if not set(omit) <= set(range(len(meta["clips"]))) or set(omit) >= set(HOLDOUT):
        raise ValueError("Invalid omission or empty validation set")
    if (data["alpha"].shape != (len(meta["clips"]), 145, 20) or not np.isfinite(data["alpha"]).all()
            or not np.isfinite(data["geometry"][data["valid"]]).all()
            or not np.allclose(data["timestamps"], np.arange(145)/NATIVE_FPS)
            or meta["target_fps"] != TARGET_FPS):
        raise ValueError("Expected a complete verified encoder cache")
    validation = validate(data, omit)
    print("Held out before refit", json.dumps(validation), flush=True)
    model = fit(data, omit)
    meta.update(schema_version="dynamics_fit", validation=validation, excluded=list(omit),
                training_weight=float(model["fit_weight"].sum()))
    for clip in meta["clips"]:
        clip["held_out"] = clip["id"] in omit
    output.parent.mkdir(exist_ok=True, parents=True)
    arrays = {k: data[k] for k in ("timestamps", "valid", "delta_alpha", "direction_Q",
              "portrait_r_s", "neutral_indices", "geometry", "euler_deg", "blink_avg",
              "smile_avg", "brow_up", "scores", "score_names")}
    for key, value in model.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key}")
        arrays[key] = value.astype(np.float32)
    np.savez_compressed(output, meta_json=json.dumps(meta), **arrays)
    with output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "frame_0", "seconds", "tracked", "anchor", "lip_gap_px",
                         "code_weight", "incoming_velocity_weight", "tracking_weight", "frontal_lip_weight"])
        for i, j in np.ndindex(data["valid"].shape):
            tracked = bool(data["valid"][i, j])
            writer.writerow([i, j, j/NATIVE_FPS, int(tracked), int(j==data["neutral_indices"][i]),
                             data["geometry"][i, j, 0] if tracked else "",
                             model["fit_weight"][i, j], model["edge_weight"][i, j],
                             model["label_weight"][i, j],
                             model["label_weight"][i, j] if abs(data["euler_deg"][i, j, 1]) <= MAX_RELIABLE_YAW_DEG else 0])
    print("Final fit", {k: float(a.sum()) for k, a in model.items() if k.endswith("weight")})
