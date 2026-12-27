# Kate's facial motion

Run `./launch-avatar.sh` to see one Kate. The normal launcher loads `.app-data/recorded_motion/performance_v2.npz` when a compatible model is available. A new clone runs Fast-FLOAT on its own until you supply that file. Side-by-side videos are review files.

## What moves her face

* All 2,465 images from 17 recordings go through the frozen visual encoder. A regularized predictor learns the change in Kate's 20 motion coordinates from position and velocity. Training withholds takes 05, 11 and 14 for validation, then refits on every take. The original 08 and 15 contain identical video bytes. Both are included at 0.5 each so that one recorded performance counts once.
* The face tracker supplies 478 points on 2,350 images. A second fit learns the relation between those points and the visual codes. The other 115 images still contribute visual information. They have no invented face labels. A velocity sample never crosses a take or a tracking boundary. A neutral anchor requires measured inner lip separation of at most 0.5 source pixels.
* The 145 rotation images include profiles and the back of the head. Those train visual dynamics. On screen, only contiguous measured forward-facing stretches drive deliberate turns. A soft limit of 9.5 degrees applies to predicted yaw. Actual angles estimated from pixels can differ.
* In listening and thinking, the renderer caches forward gestures with their full motion history. It selects continuations by intent, pose, speed and recent use. Voice pitch, falling cadence, pauses, sustained camera cues and PMM activity can prompt a nod, raised brow, smile, concern or thoughtful look. Reactions are rendered for the current gesture and rejoin its future motion. An expired request cannot replace a later visit to that gesture.
* In speech, a local Wav2Vec2 CTC head aligns English expressions to the synthesized words. The controller checks negation and context. It matches the sampled lip shape and opening or closing direction to the pronunciation recordings. It eases motion before decoding, keeping consonant contacts on the audio clock. A pause between streamed clauses uses a fresh return from the last syllable. Resuming and interrupting use the displayed pose.
* Listening and speech share one GPU worker for the session. It runs Fast-FLOAT's sampler and image decoder in order, delivering at most two images per batch. Interruptions can cancel between solver steps or batches. The next gesture starts from the last frame actually painted. Closing the app joins the worker.
* The recordings teach movement. They contain no paired conversations showing exactly when an interlocutor should react. Timing decisions use rules over live cues. The camera and microphone inputs use the existing capture paths. The controller does not add a recording or a cloud service. In the standard settings, disabling the camera stops camera cues and turning off hands-free input stops acoustic reactions.

## Local model and recovery

Recordings, derived frames, fitted weights and reviews are local files outside version control. The training folder is `.app-data/kate-training-v2/`. It contains `frames/`, `audio/`, `tracks/`, `manifest.csv` and `sources.json`. The app needs the trained NPZ at run time. It checks the schema, portrait and FLOAT checkpoint, motion arrays and clock. If loading fails, the log at `/tmp/her.log` explains why ordinary FLOAT is running. Disabling `recorded_motion` also selects plain FLOAT. There is no old recorded-window implementation to select.

To roll back a model update, restore the matching NPZ and CSV from a previously verified fit, keep the matching portrait and decoder, then restart Kate. To reproduce the original comparison baseline, the code reference is `ff968eb5917768cbbcb06dda0a3696dcad718caf`. That revision requires its original local cache. Git alone cannot restore untracked recordings or caches.

## Rebuilding from the recordings

These instructions reproduce the fit from the original Kate dataset. You can skip this entire section if you already have the verified model. The following inputs are separate from the public repository.

- The tracking bundle `KATE-Gemini-ff968eb.zip`, including `raw/sources.json`, the 16 track files, `frames.csv` and the verifier.
- The corresponding 16 original videos, the matching portrait named `main-portait.jpg` and 145 numbered PNGs per take in `frames/<video stem>/`. The spelling of the portrait filename matches the dataset.
- The 17th recording, `kate-rotate.mp4`, in the same source directory.

Run the blocks in order from the project root in the same Bash session. Adjust the ZIP and source paths for your machine. You need the [installed app](../README.md#install), FFmpeg, `unzip`, and a CUDA GPU. Allow extra space for uncompressed review frames. A single minute at 512 × 512 RGB and 25 fps takes about 1.1 GiB. The helper below records checks when a local evidence recorder is installed and runs the same commands directly on a fresh clone.

```bash
set -eo pipefail
record_motion_check() {
    local label="$1"
    shift
    if [[ -f .harness/record_check.py ]]; then
        .venv/bin/python .harness/record_check.py --ledger .harness/evidence.jsonl \
            --label "$label" --timeout 1800 -- "$@"
    else
        "$@"
    fi
}
export HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
bundle=$(mktemp -d /tmp/kate-motion.XXXXXXXX)
unzip -q "$HOME/Downloads/KATE-Gemini-ff968eb.zip" -d "$bundle"
source_dir="$HOME/Desktop/kate-test"
corpus=.app-data/kate-training-v2
model=.app-data/recorded_motion/performance_v2.npz
mkdir -p runs_live
work=$(mktemp -d runs_live/motion-review.XXXXXXXX)
record_motion_check originals .venv/bin/python "$bundle/verify.py" "$source_dir" --mp4-only
```

The original bundle covers 16 videos. Its full verifier uses OpenCV VideoCapture for color conversion. On this computer its decoded RGB differs from the reference hashes for all 2,320 original frames. FFmpeg's tagged BT.709 decode matches the references and local PNGs exactly. The extraction and verification below require exact agreement. They also check the portrait pixels, file hashes, numeric frame order and inventory.

For a new corpus only, run the next block once. The isolated environment keeps MediaPipe out of Kate's runtime. The face landmark model is needed only when generating the rotation tracks. Skip the block if the complete corpus already exists.

```bash
record_motion_check extract .venv/bin/python -m scripts.extract_kate_training "$source_dir" "$bundle" "$corpus"
uv venv --python .venv/bin/python "$bundle/landmarks"
uv pip install --python "$bundle/landmarks/bin/python" mediapipe==0.10.21
curl --fail --location -o "$bundle/face_landmarker.task" \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
echo "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  $bundle/face_landmarker.task" | sha256sum -c -
record_motion_check rotation env MPLBACKEND=Agg MPLCONFIGDIR="$bundle/mpl" \
    "$bundle/landmarks/bin/python" -m scripts.add_rotation "$source_dir/kate-rotate.mp4" "$corpus" "$bundle/face_landmarker.task"
```

Build a separate candidate. The verification step checks each extracted image against the corresponding decode, checks each crop supplied to the encoder and independently refits the arrays. After a successful check, install the verified files and restart the app.

```bash
record_motion_check encode .venv/bin/python -m scripts.build_motion_cache \
    --videos-dir "$source_dir" --motion-dir "$bundle" --corpus "$corpus" --output "$work/encoded"
record_motion_check fit .venv/bin/python -m scripts.train_performance \
    "$work/encoded/motion.npz" "$corpus" "$work/performance_v2.npz"
record_motion_check verify .venv/bin/python -m scripts.verify_kate_training \
    "$corpus" "$work/encoded" "$work/performance_v2.npz" "$work/coverage.csv"
mkdir -p .app-data/recorded_motion
install -m 600 "$work/performance_v2.csv" "${model%.npz}.csv"
install -m 600 "$work/performance_v2.npz" "$model"
```

## Checking the result

The replay commands use the installed model. They require a CUDA device, the local Kokoro and Whistle assets and the [GNM environment](../README.md#webcam-and-privacy). The first group runs with fixed audio and a simulated playback clock. The desktop checks run at wall-clock speed through Qt offscreen. They do not access actual devices, a real text provider or personal PMM history.

```bash
record_motion_check after .venv/bin/python -m scripts.render_motion_review "$work" after
record_motion_check control .venv/bin/python -m scripts.render_motion_review "$work" control --speech-off
record_motion_check dialogue .venv/bin/python -m scripts.render_motion_review "$work" dialogue --dialogue
record_motion_check listen .venv/bin/python -m scripts.render_listening "$work/listener" --control
record_motion_check video .venv/bin/python -m scripts.render_listening "$work/listener" --encode
record_motion_check second .venv/bin/python -m scripts.verify_motion_review "$work" --dialogue --folder dialogue --name KATE-conversation
record_motion_check landmarks .venv-gnm/bin/python scripts/measure_motion.py \
    "$work/after" "$work/control" "$work/dialogue" "$work/listener/live" "$work/listener/quiet"
record_motion_check behavior .venv/bin/python -m scripts.measure_conversation "$work"
record_motion_check source-angles .venv-gnm/bin/python scripts/track_kate_pairs.py "$work/encoded/source.npy"
record_motion_check camera .venv-gnm/bin/python scripts/check_camera_pose.py \
    "$work/encoded/source.gnm.npz" "$model" "$work/listener/live"
record_motion_check contributions .venv/bin/python -m scripts.ablate_motion \
    "$work/encoded/motion.npz" "$work" --corpus "$corpus"
record_motion_check timings .venv/bin/python -m scripts.benchmark_motion "$work"
record_motion_check playback .venv/bin/python -m scripts.check_motion_playback \
    "$work" --incoming "$work/listener/idea-guest.wav"
record_motion_check conversation .venv/bin/python -m scripts.check_live_conversation \
    "$work/listener" "$work/live-call"
record_motion_check recording .venv/bin/python -m scripts.verify_motion_review \
    "$work" --dialogue --folder live-call --name KATE-live
```

The wall-clock recording uses Qt paint timestamps and a simulated 24 kHz output device. The first four prompts are spoken. The final two are typed. The second reply is interrupted and the fourth includes a deliberately delayed sentence. `paints.csv` records actual frame changes before resampling to 25 fps. `clock.csv` maps the video back to those paints. `metrics.json` contains speech frame counts, handoffs, cue events, transcriptions and timing. `interruption_gap_s` measures the interval from the last displayed syllable until the first recovery frame. `longest_gap_s` covers the reply with the delayed sentence. `max_paint_interval_s` covers the entire recording.

For a paired comparison, start with a `before/` capture from the original revision, its measured faces and its shared WAV files in the review root before rendering the candidate. Run `scripts.compare_motion` and `scripts.verify_motion_review` on that root. The comparison requires equal waveforms, seeds, lengths and speech boundaries. `render-trace.csv` ties takes to output frames. The removal study retrains without each source, grouping the identical recordings together. The same-engine repeat measures the render noise floor. Fresh GPU startup can change individual pixel values.

Glance counts use deviation from Kate's resting iris position. Results vary with the threshold. This is a relative measure of attention, not calibrated eye contact. The lip-gap comparison checks timing against unrefined FLOAT. The onset report separately checks changes in lip shape against the first audible energy in each reply. Neither establishes phoneme accuracy on arbitrary speech.

### After a review

Keep the fitted NPZ, its CSV, the original inputs and any reports or movies you want to compare. The app never reads the uncompressed render arrays or the cropped image array at `$work/encoded/source.npy`. Once verification is complete you can remove those large intermediate files. Repeating pixel-level checks requires regenerating the corresponding arrays.
