# Real-time conversational avatar

## Objective and baseline

Deliver a continuously present, photorealistic avatar on the local RTX 3080 10 GB. The face keeps moving while the system listens, thinks, and speaks. The microphone remains active during playback, and the user can interrupt speech without hearing obsolete audio or seeing the face jump. Keep the current FLOAT, Kokoro, and recognition models through the feasibility work.

Preserve `v0.1-av-baseline` (`c4504ef`) as the experimental reference. The planning checkout, `311a76b`, adds a frame-count correction for the tested WAVs and calls dispatcher shutdown in a `finally` block. The coordinator still waits for a complete render, selects playback audio by filename, and uses shared turn state. The microphone stream is already persistent when opened, but the UI submits a fixed recent window by button. FLOAT emits frames incrementally after encoding the complete audio request. [Live implementation](live/app.py) · [Motion sampler](stateful_float.py) · [Recorded live results](LIVE.md)

The measured boundary improvement from 9.1× to 2.6× a normal step came from a split-utterance experiment. It establishes a baseline for the motion mechanism. Native listening, speaking, and interruption transitions require human review. [Motion-state results](STATE.md)

## Runtime architecture

| Owner | Contract |
| --- | --- |
| Conversation coordinator | Owns the session and turn state transitions. Assigns a unique ID and cancellation token to each response. Accepts typed input and finalized speech through the same entry point. Workers publish events carrying the turn ID. The coordinator rejects events for superseded turns and owns the policy for queueing or interrupting input. Commit assistant text to conversation history through completed speech units and mark interrupted replies so the backend can account for what was heard. |
| Capture and recognition | Timestamp microphone samples at capture. Feed voice activity detection and recognition with echo-reduced audio. Keep partial transcripts provisional. Commit a single final transcript per utterance, with the speech-end timestamp preserved separately from the recognition completion timestamp. |
| Language and synthesis | Stream response text into speakable units. Keep Kokoro resident and emit ordered PCM spans with sample offsets. Attach both outputs to the originating turn. Where an adapter cannot stop an in-flight operation, discard late results and bound the remaining work. |
| Audio output | Consume PCM from the active turn through a bounded buffer. Track enqueued, submitted, and completed audio separately. Own the partial-buffer cursor and invalidate it on cancellation. Provide the actual output signal, including inserted silence, as the echo-cancellation reference. Keep diagnostic tones outside the turn clock. |
| FLOAT scheduler | Own one model and its GPU schedule. Generate motion for timestamped speech or listening intervals. Give upcoming speech deadlines priority over speculative listening. Bound idle work in flight and measure how much a running inference unit can delay speech or recovery. |
| Presenter | Own the session presentation timeline and GUI-thread updates. While speaking, map the output stream's presentation clock and sample position onto video timestamps. During listening, use the same session timeline with a monotonic clock. Begin playback once synchronized audio and video have a measured reserve, and explicitly handle completion, starvation, and device failure. |

Full-duplex compatibility is mandatory from Phase 1 onward. Capture stays independent of output, including during speech and cancellation. Bound in-flight work, propagate cancellation, and reject obsolete results before they reach playback, presentation, or history. Keep history to turn ownership, completed speech units, and an interruption marker. Phase 1 treats the whole response as one speech unit.

Use monotonic session time for event correlation, sample offsets for audio, and integer frame indices for video. Anchor hardware timing to the session clock and record the uncertainty of that mapping. Track each turn's audio end explicitly and close speaking after its final sample and presentation interval, including fractional-frame durations.

### Motion state and interruption

Maintain speculative generation state and a recoverable motion checkpoint at the presentation position. The checkpoint must contain the aligned motion, audio feature, and seam history that FLOAT needs to resume. Validate a frame-indexed checkpoint or bounded checkpoint-plus-replay approach against the sampler. An end-of-chunk state alone cannot recover a face interrupted midway through that chunk.

When an interruption is confirmed, invalidate the turn and its pending output, remove stale PCM and frames, and request cancellation from language, synthesis, and rendering. Account for audio already submitted to the device and for GPU work that reaches its next cancellation point later. Recover from the last confirmed presented frame, or from the last acknowledged presentation with its measured uncertainty where exact display feedback is unavailable. Resume listening on the session timeline. Test whether the resulting transition is perceptually continuous.

Bound PCM in samples, video in frames and bytes, render jobs in flight, and retained motion history in time. Set explicit limits before enabling each pipeline. Producers wait or yield at high water, cancellable waits wake on invalidation, and speculative idle frames may be discarded. Preserve active speech sample order. If an active stream falls behind, record the underrun or dropped presentation and apply an explicit recovery policy. Record startup reserve and per-buffer high-water marks alongside timing results.

## Implementation phases and gates

### 1. Turn ownership and lifecycle

Keep the current turn-at-a-time engines while introducing explicit response ownership. Pass the response's exact audio and frame sequence to playback. Serialize turn transitions, use a turn-local audio cursor and end marker, and invalidate partial buffers and late events. Bound pending work and reclaim completed workers and dispatchers. Close streams and workers through their owners. Exercise cancellation and shutdown at each stage, including during model startup and failure.

**Gate.** Deterministic tests cover overlapping typed and mic submissions, a directory containing an unrelated newer WAV, fractional frame durations, cancellation partway through an audio block, late producer results, renderer failure, and close during capture, render, or playback. Every accepted response produces at most one playback, returns to listening after completion or failure, and releases its resources. A repeat-turn test verifies bounded buffers and worker counts. Record the commands and results in the local harness ledger.

### Early FLOAT feasibility experiment

Run a separate probe alongside Phase 1 using the unchanged model and inference settings. Compare 200, 400, 800, 1,000, and 2,000 ms speech windows against a whole-utterance render. Hold the portrait, Kokoro waveform, and seed fixed. With motion carry disabled, vary left audio context and right lookahead independently. Include a carry control with neither. Compare seam motion at the same timestamps as the whole render. Measure compute time separately from the input reserve required before work can begin. Count actual renderer frames for native 24 kHz Kokoro audio and crops around a fractional-frame boundary.

Use the initial probe to establish feasible candidates for repeat runs on more utterances. Minimum useful context, reserve, and natural mouth and face motion remain open until measured on representative speech and accepted by the owner. Production playback stays whole-turn during Phase 1.

### 2. Continuous presentation

Make listening and speaking use the same presentation timeline. Isolate the clock and buffering work with prerecorded fixtures and then connect the resident FLOAT engine. Use the explicit producer completion and frame validation introduced in Phase 1. Track scheduled and displayed frames independently and validate restart from an intermediate presentation position. Keep one resident GPU scheduler so a queued listening job cannot silently take precedence over ready speech work.

**Gate.** Timestamped fixtures exercise listening → speaking → listening, cancellation while generation is ahead, delayed frames, and starvation. They verify turn-local clocks, explicit completion, and bounded state. A native smoke session checks cadence and both transitions with the current portrait, with side-by-side review of accepted standalone animation and live presentation from the identical portrait and audio. Check head pose, blinks, listening repetition, mouth timing, and expression continuity at speech and interruption boundaries independently of frame cadence. A fixture pass and native observations are recorded separately.

### 3. Latency and production buffering

Make Kokoro resident first and measure first usable PCM, PCM production rate, and voice quality with the existing voice. Establish whether the pinned integration emits PCM within a synthesis request or needs complete short text units. Extend the isolated FLOAT experiments to characterize reserve and overlap with idle work and PCM arriving over time. Cover short responses, pauses, plosives, long speech, and cuts at different positions in a motion chunk. Measure first usable synchronized segment, sustained production rate, seam motion, lip sync, memory, and the effect of idle work.

**Gate.** Enable overlapping synthesis, rendering, and playback for a windowing strategy only after it maintains the playback reserve on representative turns and passes human review of lip sync, identity, and seams. Record the chosen window, lookahead, overlap, startup reserve, and failure cases. If short windows fail, measure complete phrases as a bounded fallback and carry the resulting latency limit into Phase 4. Sustained 25 FPS and the latency targets remain open if neither strategy passes.

### 4. Full duplex

Feed continuous capture through echo cancellation with the actual playback reference, voice activity detection, and incremental recognition. Use finalized speech to advance the conversation, and confirm interruptions while the avatar is speaking. Wire interruption through every producer and the presentation recovery path. Integrate the intended language backend and give the fixed-window control a diagnostic role.

**Gate.** Native tests cover silence, normal speech, pauses, loud avatar playback with no user speech, user speech over playback, repeated interruptions, and unavailable or stalled backend and audio devices. Verify no self-triggered turn during the playback-only control. Measure interruption from user speech onset to the last audible sample of the old reply and record time to face recovery and detection latency separately. Verify that obsolete producers cannot publish into the next turn.

### 5. Native acceptance

Run a 30-minute native session on the RTX 3080 10 GB with a real mic, speakers, and intended backend on the target configuration. Record the hardware, audio device settings, display refresh, backend, portrait, and capture method. Include ordinary turns, silence, short and long replies, and interruptions. Capture at least 30 completed turns and 10 attempted interruptions for the initial evaluation. Keep startup measurements distinct from the warmed session.

| Measure | Proposed acceptance |
| --- | --- |
| Response onset | Prototype p95 at or below 3 s from end of user speech to both audible reply and first displayed speaking frame. Preferred p95 at or below 2 s. Report the two latencies separately, with p50, p95, maximum, and sample count. Report confirmed speech end and VAD delay separately. |
| Interruption | Old audible speech ends within 300 ms of user speech onset in each planned interruption trial. Report missed interruptions and face recovery latency. |
| Presented animation | Sustain the 25 FPS target at 40 ms per frame. Track unique frames presented, skipped slots, repeated frames, and frame interval p50, p95, and maximum during both listening and speaking. |
| A/V skew | Preferred p95 absolute skew at or below 40 ms when measured independently of the frame-selection clock. Report signed skew, absolute p95 and maximum, and measurement uncertainty. |
| Audio reliability | Zero underruns during active speech in the acceptance session. Count intentional idle silence separately. Report output-device xruns and the reason for any interrupted or failed turn. |
| Resource budget | Within the physical 10 GB VRAM budget without OOM or a second FLOAT model resident. Record process and device memory where available, GPU utilization, CPU/RAM, and queue high-water marks over the session. |
| Human review | The owner is the final authority on visual and audible acceptance. Compare the accepted standalone output and native playback with the same portrait and utterance. Review speech quality, identity stability, lip sync, and listening, speaking, and interruption transitions. Collect timestamps and descriptions for visible jumps or other rejected moments. |

Log timestamps at capture, VAD, recognition, first language output, first synthesized PCM, first rendered frame, audio callback, and visual presentation. Use device timing and a calibrated loopback or microphone capture to validate audible output. Use compositor presentation feedback where available and an external camera or optical capture to validate the screen timing against the audio capture on a common timebase. A synchronized test marker can calibrate pipeline skew. Review natural speech separately for lip-sync quality. Callback counts and GUI paint timestamps are useful diagnostic signals with different observation points from audible sound and visible pixels.

Publish the run configuration, per-turn data, representative clips or review timestamps, and all unmet targets. Headless fixtures establish reproducible behavior. Native acceptance requires direct desktop measurements and human review. Keep the existing models unless measured failures show they cannot meet the requirements.


Keep runtime logs and generated review media local. Retain selected measurements in source control only when they are deliberate benchmark evidence.

## Phase 1 evidence

The lifecycle suite covers exact WAV selection with a newer file present, fractional-frame turn completion, partial PCM cancellation, rejection of overlapping input and obsolete results, recovery after an incomplete render, shutdown during boot, capture, render and playback, and 40 repeat turns. Commands and results are recorded in the local harness ledger. Phase 1 bounds each response to one render and one playback of up to 30 seconds, with at most one response worker in flight. The app has manual cancellation. Native detection of spoken interruptions and recovery from presented motion remain phase work.

On the RTX 3080, the standalone probe emitted 94 frames for the 90,000-sample Kokoro WAV at 24 kHz. The actual counts for 20,159, 20,160, and 20,161 samples were 21, 21, and 22. The following one-utterance measurements include whole-window render work and exclude waiting for input samples. A compute ratio of 1.0 means rendering used as much wall time as the speech duration.

| Window | First window render, carry | Compute ratio, carry | Median seam change, carry | Whole render at those seams |
| --- | ---: | ---: | ---: | ---: |
| 200 ms | 202 ms | 0.973 | 1.50 | 2.73 |
| 400 ms | 209 ms | 0.569 | 2.31 | 2.53 |
| 800 ms | 289 ms | 0.391 | 2.55 | 2.97 |
| 1,000 ms | 336 ms | 0.346 | 3.59 | 2.88 |
| 2,000 ms | 538 ms | 0.285 | 2.39 | 1.82 |

Seam change is mean absolute RGB difference between adjacent frames, summarized by the median at joins. Among reset variants, adding 200 ms of audio history, lookahead, or both still left the median seam changes between 8.94 and 17.01 on this fixture. This metric can surface jumps for review. Mouth naturalness, expression continuity, minimum context, and playback reserve require additional evidence. See the [probe results](runs_state/window_probe/results.json) and [standalone reference](runs_state/window_probe/whole.mp4).

Two matched native Qt/PortAudio smoke runs used that exact WAV and portrait after listening animation was active. Both callbacks submitted all 90,000 output samples and the microphone callback received 60,743 and 61,438 samples across the speaking interval. Both runs reported zero playback underruns and returned to listening. The renderer produced all 94 frames each time. The GUI submitted 63 and 81 distinct speaking slots before the final tail update. The 1.139 and 1.167 s GUI onset measurements include fixture playback preparation and exclude live Kokoro synthesis. The widget review clip holds the last sampled image over missing slots and uses the original fixture audio. It does not contain an optical display capture or an independent audible-output timing measurement. The cadence and perceptual parity gates remain open. [Latest native metrics](runs_state/window_probe/native_turn.json) · [Live widget clip](runs_state/window_probe/live_widget.mp4) · [Standalone clip](runs_state/window_probe/whole.mp4)

## Phase 2 evidence

### Native presentation

The original 40 ms timer and PortAudio submission cursor delivered 83 of 94 distinct slots in a new instrumented run. Timer p95 was 40.77 ms. The submitted PCM cursor advanced by 768, 832, or 1,040 samples per tick. At 24 kHz each video slot spans 960 samples, so one poll can repeat a slot and another can jump over it. The measured image operations fit well within a frame.

| Original Qt path | p95 |
| --- | ---: |
| Wrap RGB buffer as QImage | 0.021 ms |
| Copy QImage | 0.083 ms |
| Convert QImage to QPixmap | 0.080 ms |
| Smooth-scale QPixmap | 0.560 ms |
| Submit pixmap to QLabel | 0.024 ms |
| QLabel paint handler | 0.101 ms |

The presenter now polls with an 8 ms precise Qt timer and uses the PortAudio DAC timestamps to interpolate sample position within each submitted buffer. It converts and scales when the frame or widget size changes. The presenter correlates the first DAC buffer with the monotonic session clock and records the clock-read bracket. Idle batches follow monotonic session slots. The active idle batch can play through its tail during speech rendering. The handoff uses that tail as the speech start condition. A long render can still leave the face holding the latest pose.

Each live render retains the post-seam motion and aligned audio history in chunks. The idle and speech requests take an explicit starting checkpoint. On cancellation, the coordinator discards queued motion and holds the last acknowledged Qt paint while the resident FLOAT engine renders the recovery batch from that frame's checkpoint. Qt paint and PortAudio DAC estimates are software observations. Display scanout, audible output and perceptual transition acceptance still need calibration and owner review.

The clocked native runs submitted and painted all 94 speaking slots, with all 90,000 PCM samples submitted and zero output underruns. Three runs recorded paint-spacing p95 of 40.70, 48.02, and 40.76 ms, with estimated DAC-to-paint p95 of 2.83, 9.90, and 3.71 ms respectively. The latest session clock read recorded 0.0072 ms of uncertainty. Cancellation at painted slot 35 produced its first recovered idle paint in 374.8 ms. The motion, audio-feature and seam histories supplied to recovery exactly matched the acknowledged slot. [Instrumented baseline](runs_state/window_probe/phase2_baseline.json) · [Latest native report](runs_state/window_probe/phase2_anchored.json) · [Cancellation report](runs_state/window_probe/phase2_interrupted.json) · [Native widget review](runs_state/window_probe/phase2_clocked_widget.mp4)

### Hands-free microphone trial

The enabled-by-default trial reads the persistent capture ring using a sample cursor. Streaming Silero VAD confirms speech onset, retains bounded pre-roll and provisional PCM, and passes one finalized utterance through the existing coordinator and faster-whisper path. Capture continues during avatar output and speaker diagnostics. The VAD drops its provisional capture during those intervals and re-arms after output drain and a 300 ms guard. The UI exposes the trial toggle and the four-second diagnostic microphone button.

A captured-audio fixture test exercised the ring, VAD, coordinator and local Whisper transcription. The fixture was withheld during a simulated output request and produced one transcript after re-arming. Native speaker and microphone used real PortAudio streams in the presentation runs. Live room speech, echo cancellation and voice interruption remain to be verified.

### FLOAT 400 ms feasibility

The isolated probe compared three Kokoro utterances against matched whole-utterance renders. It measured 400 ms windows with zero or 160 ms of right context. Both variants carried state at the retained frame boundary. The right-context variant discarded lookahead frames and their motion state before the next request.

| 400 ms variant | Isolated compute ratio across utterances | Median RGB change at joins | Best mouth-opening lag against whole render |
| --- | ---: | ---: | ---: |
| Zero right context | 0.571–0.635 | 2.10–2.31 | 0–80 ms |
| 160 ms right context | 0.642–0.711 | 2.17–2.42 | 0–40 ms |
| Whole-utterance control at those joins | — | 2.43–3.30 | — |

Mouth opening comes from MediaPipe lip landmarks normalized by mouth width. On the plosive-heavy fixture, the whole render opens the mouth at slot 19 while the windowed variants retain a closed pose around the same slot. Right context improved zero-lag correlation across the fixtures, with added audio lookahead and compute. These measurements compare motion against the matched reference. Natural lip synchronization and quality still need paired audible review. The live app continues to render complete speech requests. [Window results](runs_state/window_followup/results.json) · [Plosive seam frames](runs_state/window_followup/stops_seam.png) · [Whole render](runs_state/window_followup/stops_whole.mp4) · [400 ms with right context](runs_state/window_followup/stops_400_plus_160.mp4)

On the shared resident engine, cancelling a running idle request delayed a 400 ms candidate by 57.5–204.6 ms before speech inference could start. The window was ready in 287.3, 341.3, and 438.2 ms across three trials. One trial missed the 400 ms budget before input wait, synthesis, playback reserve or GUI overhead. Production headroom remains unverified. [Idle contention results](runs_state/window_followup/contention.json)
