# Live conversational application

## Setup and operation

Follow the [root README](../README.md#set-up-kate) to install the environment,
models, and audio.cpp server. Run the launcher from that guide to start the app.

The launcher defaults to Qwen 2.5 1.5B. Set `AVATAR_OLLAMA_MODEL` for a session
with another installed model, `AVATAR_OLLAMA_URL` for a different Ollama endpoint,
or `CHAT_SYSTEM` for a custom prompt. The chat backend also supports `echo` for
diagnostics and `openai_compat` with `LLM_BASE_URL` and `LLM_MODEL`.

If the echo-cancelled route fails, the app reports the failure and falls back
to direct audio I/O. Use the on-screen device tests to check that route.
From the repository root, `./facial-animation/launch-avatar.sh --selftest`
runs the model-free smoke check. The desktop session logs to `/tmp/her.log`.

## Experimental PMM backend

Set up the standalone `persistent-mind-model-v1.0` repository alongside Kate and install PMM in that checkout's `.venv`. Then run this command from the Kate repository root.

```bash
./facial-animation/launch-pmm.sh
```

The adapter uses the standalone PMM checkout and its Python environment. The
launcher defaults to `ollama:granite4.2:8b`, which requires a running Ollama
instance with that model installed and a PMM checkout with `pmm-turn --spoken`
support. PMM gives Kate the short conversational reply and processes its
structured controls separately. Set `PMM_MODEL` to use a different PMM
model. Models with the `openai:` or `opencode-go:` prefixes also require
the `openai` Python package in the environment PMM runs in.

For a checkout in another location, set `PMM_ROOT` to its path. Set
`PMM_PYTHON` if that checkout uses a Python executable outside `.venv`.

The experimental ledger defaults to `$XDG_STATE_HOME/kate-pmm/experiment.db`
(`~/.local/state/kate-pmm/experiment.db` when unset). To start fresh, set
`PMM_DB` to a new file or point it at a verified copy of an existing ledger.
Use the same path on restart to retain recorded turns. K.A.T.E. serializes its
PMM calls for each ledger. Use a local filesystem.

PMM returns the complete visible reply before synthesis begins. The transcript
shows the recorded reply as soon as PMM returns it and reports playback
completion separately. Cancelling while PMM is generating skips playback and
lets the managed turn finish. If speech is interrupted, the full generated reply
remains in the ledger. Replies beyond the existing Kokoro input or playback
limits remain recorded and surface a playback error.

## Earlier prototype measurements

The following records describe the earlier echo/OpenAI-compatible prototype
with subprocess-per-utterance synthesis.

Date: 2026-12-05. `live/` in float-eval: Chat (echo/openai_compat) + Visual
(resident StatefulFLOAT, persistent motion state) + Audio (sounddevice mic,
faster-whisper STT, audio.cpp Kokoro bf_emma TTS, clocked A/V playback).
PySide6 window: portrait, transcript, text input, mic control, telemetry.

## What works end to end (measured, resident model)

Scripted turn ("Hello there…", echo backend): TTS 2.69 s (cold CLI load
per call) → render TTFF **0.25 s**, 114 frames, wall 1.25 s → complete
113-frame speaking video with bf_emma voice, identity intact, no seams.
Two-turn resident conversation: turn 1 TTFF 0.60 s / wall 3.56 s (cold
agent + tune + silence-loop GPU contention), turn 2 TTFF **0.25 s** /
wall 0.90 s / **turn total 3.06 s** ≈ the 2–3 s prototype target.

Continuous timeline verified: listening silence renders flow between and
around utterances on the same engine with state carried throughout
(turn1 → thinking-silence → turn2, no restarts). Mic path verified: 29
devices, USB condenser captures (quiet-room level 0.00133 — path, not
speech, proven headless). STT backend loads (faster-whisper tiny CPU).

## Costs and honest gaps

- Turn latency is TTS-dominated (2.2–2.7 s subprocess cold-load per
  utterance) + render. Resident TTS (server mode) is the obvious next
  cut — not implemented.
- Utterance render slows when a listening chunk holds the GPU
  (turn-1 wall 3.56 s vs uncontended ~1.3 s): continuity has a price,
  measured.
- A/V sync, dropped frames, sustained CPU/RAM/VRAM are instrumented in
  the UI tick (audio-clocked display, skip counting, 1 Hz VRAM) — live
  values only exist in an interactive session, not in this headless log.
- LLM is echo: the conversation is real plumbing with a placeholder
  brain. Any OpenAI-compatible endpoint plugs in via env, no new deps.

## Reliability — root-caused and corrected (measured)

SIGABRT cause, proven by GDB backtrace (full stacks on file): exiting the
process while a worker thread sits inside a torch CUDA call
(`pybind11::gil_scoped_release` → `pthread_exit` → forced unwind through
a `noexcept` frame → `std::terminate` → abort). No Python frame, no model
involvement — a pure lifecycle race. Fix: orderly shutdown joins workers
BEFORE interpreter teardown (closeEvent + scripted paths); verified with
an abrupt mid-render exit that previously aborted — now EXIT-OK.

- Single residency: 6800 → 4835 MB (1965 MB recovered).
- Close matrix (offscreen, faulthandler armed): close-during-listening,
  close-during-render, close-during-play, full-turn-then-close — all
  EXIT-OK, no abort, no segfault, RC=0 throughout.
- Paced listening: **9.1% mean GPU** over 14 s (was 81% unpaced — the old
  loop rendered max-speed and discarded ~95% of frames). ~100 W vs 251 W.
- Tap deliver threads now drain-on-shutdown (previously leaked one thread
  per render); frame handoff is synchronous dict-append (no pump thread,
  no queue to fill, non-blocking by construction); _collect has a 45 s
  absolute timeout that reports instead of hanging a turn forever.
- One turn-hang observed once, never reproduced across six subsequent
  runs; the timeouts above convert any recurrence into a logged error,
  and the GDB run is documented for comparison if it reappears.
- Two self-inflicted wounds admitted: a stale repro harness with an old
  unpack arity faked two "zero frame" runs, and the pre-fix Q-buffer
  build order briefly rendered garbage. Both caught by measurement,
  both voided — the numbers above are post-fix.

- **Duplicate FLOAT residency eliminated**: 6800 → 4835 MB VRAM
  (**1965 MB recovered**, nearly a fifth of the card). The stock model
  built inside the agent is now released at startup (collect +
  empty_cache); one resident instance serves the whole session.
- **Orderly shutdown**: closeEvent stops timers, stops audio, joins
  render/listen workers (timeouts), then quits. Headless offscreen
  matrix: close-during-listening, close-during-render,
  close-during-playback — all EXIT-OK, no abort, no segfault.
- **Audio streams explicitly stopped** between turns and on close;
  transcript capped at 200 entries; queues remain bounded.
- **Logging**: FLOAT_LOG_LEVEL=WARNING + warning filters by default;
  per-chunk timing spam gone, periodic telemetry retained.
- No core dump was retained for either native crash (apport holds none
  for this app), so the SIGSEGV vs SIGABRT pair remains un-backtraced.
  Faulthandler is now on by default (`-X faulthandler` baked into the
  launch path); the next native death will carry its own traceback.
  These fixes address confirmed defects; whether they address the
  crashes is unproven until a crash-free run history says so.

## Verdict (updated)

The loop closes: text or mic → reply → her voice → her face moving,
first speaking frame ~0.2–0.6 s after audio is ready, state never reset.
No visual optimization was done to get here. Remaining work is latency
and brains (resident TTS, real LLM backend, interactive-session
telemetry) — not rendering.

## UI orchestration defects (source review, fixed, measured)

1. **Telemetry throttled the GUI to 5 FPS**: `cpu_pct()` slept 200 ms
   inside the 40 ms tick. Telemetry now samples in a 1 Hz background
   thread; the tick reads cached values. Measured: median **40.1 ms**,
   p95 40.2 ms.
2. **Listening discarded 24 of 25 frames** (`fr[-1]` only). Chunks are
   now retained whole and walked in order at 25 FPS (verified 0..24
   monotonic, 25/25 unique).
3. **Two main windows** (timer on the hidden one, dead instance-attribute
   key handlers). Now a single `MainWin` owns the timer, a real
   `keyPressEvent` override, and `closeEvent`.
4. Presentation proof moved to **after** `setPixmap`; `live/test_ui_stages.py`
   (portrait → prerecorded → live, pixel-verified on the widget) passes
   A/B/C; new runs start behind a "warming up" indicator; every stage logs
   to `/tmp/her.log`.

## Audio orchestration defects (source review, fixed with regression test)

- **Requeue scramble**: the output callback put partially consumed chunks
  at the TAIL of the queue, letting later samples play first (verified:
  old logic mismatched 8976/10000 samples). Replaced with a persistent
  cursor; `live/test_audio_order.py` asserts exact order + continuity
  across varying block sizes (30,000/30,000 PASS).
- **No blocking handoff**: the callback never blocks; shortfalls count
  as underruns and are reported, not hidden.
- **Single AudioSystem**: the coordinator and all wrappers share one
  instance; the duplicate telemetry thread is gone.
- **Error surfacing**: TTS/render failures and invalid audio now land in
  the transcript and the log with reasons; playback refuses bad files
  instead of playing silence.
- **Stream clock**: presentation follows callback-counted frames, not
  wall-clock estimates. Device selection + Test mic/speaker buttons in
  the UI; window opens before model load with a warming indicator.

## Persistent motion state: chunk-boundary fix

- **The defect**: `_last_tails` was sliced from the final chunk only. A
  final chunk trimmed to <10 frames (or <2) propagated a short history to
  the next request, which died in the ODE solver (59-vs-60).
- **The fix**: a rolling history of actual generated motion (and its
  aligned audio features) is maintained across all chunks; histories are
  exact-length by construction, front-padded from real frames when short,
  zeros only on a true cold start. No reset paths.
- **The proof**: `live/test_stateful_boundary.py` runs base + 50+1, 50+5
  and single 5-frame final chunks with carry chained throughout —
  125/51/55/5 frames, all tails exactly [B,10]/[B,10]/[B,2],
  BOUNDARY-TEST OK. The same test fails on the old code (short tail
  1-frame, then tensor-size RuntimeError).
