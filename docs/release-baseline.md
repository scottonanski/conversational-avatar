# Release baseline

The running development installation passed 21 conversation lifecycle,
audio-order, animation and frame-retention regressions before migration.
The local recorder entry is `pre-consolidation-regressions`.

The previous checkout's recorded scripted turn took 8.777 s with the
standard Ollama backend (124 frames), and 23.212 s with the PMM backend
(77 frames, 8.572 s for LLM generation). The native PMM probe measured
9.658 s from typed submission to first audio scheduling and frame paint.
These are individual development measurements on the RTX 3080. The native
probe measured software playback events.

The PMM ledger retained turns across a restart. Granite answered two
different requests with the same basil-plant reply in both Kate and a
direct managed-turn replay. This is an open conversational acceptance
problem. Use separate test ledgers for release validation.
