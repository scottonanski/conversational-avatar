# Standalone K.A.T.E. responsiveness and facial expression audit

7 December 2026. Application revision `b4d0895` on main. The primary baseline is the local Ollama desktop path on a 10 GiB RTX 3080 and i7-10700K. The test instrumentation and review fixtures are local to this checkout. Production code and settings were left as found.

## What a turn costs

In the desktop session, 4.86 s elapsed between typed submission and the first speaking paint. The first reply spent 2.89 s reaching a speakable text segment, 0.99 s synthesizing it and 0.81 s rendering it. The initially silent PCM delayed the first signal above 0.01 full scale until 5.08 s. In the spoken follow-up, the input callback containing the last voiced fixture sample preceded turn creation by 0.656 s. From that callback it took **4.97 s to the first speaking paint and 5.20 s to estimated output signal onset**. That interval includes endpoint detection and Whisper.

| Working-checkout observation | Desktop typed | Desktop spoken follow-up | Virtual X display typed | Virtual X display spoken follow-up |
|---|---:|---:|---:|---:|
| First speakable text after transcription or typed input, s | 2.891 | 1.000 | 3.287 | 1.788 |
| Whisper, s | — | 0.587 | — | 0.705 |
| First Kokoro segment, s | 0.99 | 1.69 | 1.40 | 1.58 |
| First FLOAT segment, s / frames | 0.810 / 69 | 0.892 / 78 | 0.998 / 92 | 1.159 / 107 |
| First scheduled DAC sample from turn creation, s | 4.856 | 4.308 | 5.827 | 5.310 |
| First speaking paint from turn creation, s | 4.864 | 4.315 | 5.837 | 5.320 |
| Estimated first PCM signal from turn creation, s | 5.085 | 4.546 | 6.072 | 5.563 |
| Distinct painted / expected frames, whole reply | 69 / 69 | 211 / 211 | 92 / 92 | 107 / 107 |
| Speaking paint rate, Hz / p95 spacing, ms | 24.98 / 42.1 | 25.02 / 44.1 | 25.00 / 47.0 | 25.05 / 44.3 |

Both sessions used native Qt and PortAudio. One used the desktop X display and one used Xvfb. The opt-in test mixes a known Kokoro utterance into actual input callbacks after echo cancellation. Input endpoint timing has callback granularity. The signal estimate adds the first above-threshold PCM sample's offset to PortAudio's DAC anchor. Physical speaker onset and panel scanout require independent acoustic and optical capture. Distinct-frame intervals are per speaking turn. The test's separate largest-gap-by-state statistic can span a state change. These are individual turns with different generated texts. In both sessions the local model failed the two-sentence repetition request even though the transport assertions passed. [Desktop data](desktop-run.json) · [Virtual display data](xvfb-run.json)

A second desktop run measured mouth opening on the RGB frames Qt painted. The first sustained opening followed estimated speech onset by 8 ms on the typed turn and 78 ms on the interrupted turn. On the spoken follow-up it preceded onset by 31 ms. The offline detector measures inner-lip separation relative to mouth width over the first 25 distinct speaking slots. It requires an increase of 0.05 over the first frame for two consecutive observed slots. This proxy depends on the opening phoneme and samples frames at 40 ms intervals. [Painted mouth measurements](mouth-run.json) · [Observer](observe.py)

The desktop spoken follow-up comprised two sentences. Its second 133-frame segment finished 6.54 s after turn creation, while the first 78-frame segment was playing. Playback covered all 211 frames with zero reported underruns and a largest DAC segment gap rounded to 0.0 ms. Spoken interruption requested a stop after 150.5 ms, with an estimated 54.8 ms already buffered. The longest gap ending in a listening paint was 432 ms, and the longest ending in a thinking paint was 130 ms. These intervals can cross state boundaries. Paint counts alone cannot establish an attentive gaze or a convincing change of thought.

## Where the work happens

- Whisper tiny runs on CPU/int8 after voice activity detection. Local Ollama uses the configured llama3.2:latest, four CPU threads and zero GPU layers. The chat iterator waits for punctuation and at least five words, or the end of the response. The synthesis worker consumes that iterator and blocks on each Kokoro request. TTS uses six CPU threads and a resident server. A separate thread renders completed WAVs, so later synthesis can overlap the preceding render. [Chat segmentation](../../app/chat/__init__.py) · [Turn preparation](../../app/main.py) · [Voice activity](../../app/audio/voice.py)
- A single resident StatefulFLOAT engine renders one request at a time, including idle motion. Idle requests use one second of silence. Listening and thinking share this path. At speech onset the coordinator reserves already-rendered idle motion, cancels an in-flight idle request and carries motion/audio history and the seam into speech. Kokoro PCM is padded to 25 Hz boundaries, rewritten to WAV, and rendered to completion before that segment can play. Qt selects the displayed slot from the playback clock. The first speaking frame and first voiced phoneme can occur at different times. [Coordinator](../../app/main.py) · [Renderer and indexed motion carry](../../app/animation/visual.py) · [Playback clock](../../app/audio/audio.py)
- The working engine already constructs one stateful model. The portrait preprocessing path caches the crop. Candidates for timing include repeated wave read/write and resampling, GPU-to-host frame copies, and the external VRAM query executed before the renderer lock is released. Their end-to-end contribution remains unmeasured. In particular, the renderer's reported wall time includes workflow overhead and excludes lock acquisition. [Renderer](../../app/animation/visual.py) · [Sampler](../../app/animation/stateful_float.py)

## Utilization and contention

The 4 Hz resource sampler collected 194 samples across the virtual-display session, including startup and shutdown. System-wide GPU utilization ranged up to 100% with a median of 7%. Sampled device memory peaked at 6,700 of 10,240 MiB. The avatar process reached 4,457 MiB RSS high-water and its median sampled CPU use was 88% of one logical CPU (peak interval 784%). The resident Kokoro process reached 1,072 MiB RSS high-water and peaked at 792% CPU by the same interval estimator. CPU interval maxima are sensitive to the sampling period. Device totals include the desktop and its other clients. Resource samples did not isolate Ollama runner CPU. The app's less frequent desktop render-end VRAM observations peaked at 5,964 MiB.

With the same saved 4.075 s WAV, seed and ten sampling steps, three warm trials gave median Kokoro times of 1.375 s alone and 1.460 s concurrent with FLOAT. FLOAT took 1.078 s alone and 1.100 s concurrent. Overlap was productive for different segments with a modest per-stage cost on this host. This test excludes Ollama, idle rendering, voice capture and Qt. Existing research trials measured 57.5–204.6 ms of idle preemption delay on one shared engine, and one of three 400 ms speech windows missed its budget. That historical result warrants measuring lock wait separately in the working app. [Working contention trials](contention-run.json) · [Imported idle contention measurements](contention.json)

## Facial expression

Kokoro spoke “I thought we'd lost the blue box, but here it is, safe and sound.” For the entire 4.075 s recording, the working engine made one speech-emotion prediction. Neutral received probability 0.999874. The sampler computes temporally varying audio features for 102 frames. Its separate emotion embedding is expanded across the time axis and reused across sampling chunks. A naturally moving mouth or head is compatible with a constant conditioning vector. The app supplies no text intent to the renderer. [Recorded prediction](expression-run.json) · [Stateful sampler](../../app/animation/stateful_float.py) · [FLOAT conditioning](../../third_party/fast-float/fast_float/models/float/FMT.py)

The comparison holds audio, portrait, frame count, seed and sample steps fixed. In the video, left is waveform conditioning, centre is explicit sad, and right is explicit happy. In the contact sheet these are the top, middle and bottom rows, each sampled at one quarter, halfway and three quarters. Across the samples I could see lip and lid movement, but the corresponding faces across rows looked similar. A single fixed label did not make the turn from concern to relief obvious in these samples. This is one visual inspection, without a blinded listener evaluation. Cold waveform and warm label timings in the data file cannot establish a speed advantage for explicit labels. [Playable matched comparison](expression-comparison.mp4) · [Sampled frames](expression-samples.jpg) · [Fixed audio](blue-box.wav)

Previous window experiments are copied here as historical comparisons. At slot 19 of the stops fixture the whole render has parted lips. Both 400 ms window variants still have the lips nearly closed. Adding 160 ms of right context improved the plosive fixture's zero-lag mouth-opening correlation with the whole render from 0.395 to 0.489. It also improved both other fixtures. Agreement with the whole render is a regression measure. The phoneme timing in the actual audio remains the perceptual reference. [Plosive frames](stops_seam.png) · [Three-fixture measurements](results.json)

## Experiments in order

1. **Measure the first speakable phrase.** Instrument first token, first stable clause, current segment release and queue wait. Replay identical saved replies through each segmentation rule, followed by live local-model turns. Record first signal, sentence prosody, mistaken breaks, cancellation and both short and long replies. Compare cold and warm separately. This targets the 2.89 s text wait without touching motion.
2. **Test earlier presentation with whole-segment acoustic context.** Keep the same WAV and expression, and compare full buffering with a bounded reserve of already-decoded frames. Time first batch, idle lock wait, queue depth, underruns and p95/p99 paint spacing. Preserve playback-clock selection, frame-indexed cancellation and idle carry. Compare synchronized plosive-heavy clips against baseline before varying acoustic windows. Time WAV conversion and telemetry outside the lock as separate trials before changing them.
3. **Test the meaning of a turn within a sentence.** Use contrast pairs such as concern → relief, delight → doubt, and steady neutral. Annotate the pivot word and align it to the fixed speech audio. Compare waveform-only, one semantic label, a human-timed subtle shift, and an LLM-proposed shift. Keep the utterance waveform and audio-feature context identical. First verify how strongly the current checkpoint responds to a static mixture. Then test interpolating the seven-class condition over phrase time in an isolated adapter. The current model consumes a broadcast embedding, so passing a label list does not implement a timeline. Treat time-varying conditioning as an experiment outside the model's usual input distribution. Keep semantic metadata separate from spoken text, clamp its influence, and fall back to waveform conditioning if unavailable or late. Compare comprehension of the pivot with and without sound, blind and randomized. Measure additional onset delay independently.
4. **Evaluate presence and continuity.** Use 30–60 s quiet listening, a thinking delay, a two-sentence answer, and mid-word interruption. Review actual-speed clips with sound. Track inter-blink intervals, eyelid aperture, eye/head displacement, lip closure at /p,b,m/, mouth motion versus phoneme timing, and changes in brow/cheek pose at the pivot. Compare seam and recovery motion with ordinary adjacent frames. Check for repeated idle cycles, a stare, exaggerated movement, or an emotional reset between sentences. Add state-specific gaze or blink control only if a repeatable deficit survives paired review.
5. **Combine only independently successful changes.** Repeat matched runs and preserve the same PCM and segmentation for renderer comparisons. Require faster end-of-user-speech to reply onset, continuous audio, intact cancellation, no material pacing or articulation regression, and reviewer preference for the intended emotional turn. Record disagreement. Verify final A/V timing with a shared-clock external camera/mic capture. Run the accepted configuration on the actual RTX 5060 Laptop GPU with its power mode, VRAM and thermal state recorded. No laptop performance estimate is implied by the desktop results.

## Reproduction

From the working repository root, with the configured models, local Ollama, the installed environment and an active audio session, run the following individually. The existing integration probe drives typing, interruption and post-echo-cancellation speech input. The expression and contention commands reuse the checked-in WAV. The expression command rewrites the review video and contact sheet. Each invocation can be prefixed with the repository recorder shown in AGENTS.md to preserve a ledger entry.

```bash
export PYTHONPATH=. MALLOC_MMAP_THRESHOLD_=262144 CHAT_BACKEND=ollama
unset AVATAR_OLLAMA_CLOUD_MODEL
QT_QPA_PLATFORM=xcb .venv/bin/python docs/kate-audit/observe.py
QT_QPA_PLATFORM=xcb KATE_AUDIT_LIPS=1 .venv/bin/python docs/kate-audit/observe.py
QT_QPA_PLATFORM=xcb xvfb-run -a .venv/bin/python docs/kate-audit/observe.py
PYTHONPATH=. .venv/bin/python docs/kate-audit/compare_expression.py
PYTHONPATH=. .venv/bin/python docs/kate-audit/contention_probe.py
```

For utilization, run the sampler alongside the desktop probe and stop it when the probe exits.

```bash
python3 docs/kate-audit/sample_resources.py --out /tmp/kate-resources.jsonl --hz 4 \
  --match observe.py --match audiocpp_server --match 'ollama runner'
```

The imported JSON files and plosive frame sheet came from earlier FLOAT window-followup experiments. They are historical artifacts. All working-checkout measurements, review media and commands above can be used without the research checkout.

## Implementation follow-up

Ollama now requests GPU layers with `gpu_layers = -1`, allowing Ollama to fit the model. The first streaming reply may release a clause at a comma, semicolon or colon once it has at least six words. Later segments retain the original sentence rule. These affect standalone local Ollama turns.

The GPU-only desktop trial reached estimated speech onset 3.53 s after the last voiced input callback, versus 5.20 s in the earlier baseline. The combined trial reached 4.09 s with a different reply. Its first segment had no qualifying clause boundary. It delivered 97 of 97 frames at 25.00 Hz, with zero reported audio underruns. The interrupted turn stopped 118 ms after injection, with 53 ms estimated buffered. Render-time device memory peaked at 7,854 MiB in the combined trial and 8,225 MiB in the GPU-only trial. These are individual observations rather than a distribution. [GPU-only run](ollama-gpu-run.json) · [Combined run](combined-run.json)

On the same text, three warm paired trials gave median synthesis plus FLOAT preparation of 1.90 s for the first clause and 3.20 s for the full sentence. This measures preparation after text is available. The separately synthesized clause may change prosody at the boundary. [Preparation measurements](phrase-benchmark-run.json) · [First clause audio](phrase-clause.wav) · [Full sentence audio](phrase-sentence.wav)

Whisper CUDA required the installed cuBLAS and cuDNN directories on the dynamic loader path. On one saved WAV, warm transcription was about 0.08 s on GPU and 0.25 s on CPU with the same text. One desktop run with CPU Ollama measured GPU transcription at 0.293 s. GPU Whisper remains an experiment because the installed loader setup and combined memory/contending workloads require a supported configuration. [Isolated trial](whisper-gpu-libs-run.json) · [Desktop trial](whisper-desktop-run.json)

A matched emotion-guidance trial used the same audio and seed. The video shows sad at guidance 1, sad at guidance 3, and happy at guidance 3 from left to right. The contact sheet samples each condition in a row. Differences remained subtle in sampled images, so this did not establish a clearly distinguishable natural expression change. The application retains its existing conditioning while this remains unresolved. [Guidance comparison](expression-guidance.mp4) · [Sampled frames](expression-guidance.jpg) · [Trial data](guidance-run.json)
