# Interactive engine (Checkpoint 4 follow-on) — measured

App: `app/interactive.py` (PySide6, no new deps). Engine, not sequencer: an idle walk
runs forever; behavior requests take effect via banked morph bridges or instant
crossfades. Sequence selection is runtime; only individual 6f bridges are
precomputed (`library/bridges/`, 51 edges, 47 MB, built once in 69.5 s).

## Capability matrix (measured from the listening pool, not assumed)

| Control | Status | Evidence |
|---|---|---|
| Neutral | ✅ | longest relaxed windows loop |
| Listening | ✅ default | 17-window walk, brow/gaze variety |
| Smile | ✅ subtle | pool max 0.67; restrained, matches asset |
| Blink | ✅ momentary | 25 blink frames; ±12f subwindow; auto-returns |
| Thinking | ⚠️ limited | brow to 0.69; NO gaze aversion exists in assets |
| Look left/right | ❌ disabled | gaze-x span 0.03 — below perception; needs gaze asset |
| Talking | ❌ disabled | dialogue-only bursts; no neutral speech asset |
| Surprise | ❌ disabled | no asset in any category |

Disabled buttons show their reason as a tooltip. Nothing is faked.

## Interaction guarantees (tested)

- Requests engage two ways: fast path (compatible join <9px from the CURRENT frame
  → live 0.16 ms crossfade, ~0.5 s latency, verified fast@5.4px) or at the next
  anchor boundary via banked morph (verified morph-banked; worst latency one window).
- Never restarts, never hard-cuts: every state change passes through a bridge.
- Smile/Thinking hold ~4 s then auto-return to Listening; Blink returns immediately;
  latest request supersedes (logged).
- Unit bug caught in testing: landmarks are stored normalized 0–1 and the gate
  initially compared them against a pixel threshold (everything passed). Fixed with
  `lm_px()` scaling; gate re-verified meaningful (smile correctly deferred, blink fast).

## Live performance (offscreen run, software raster — display GPU path is cheaper)

- 104 frames / 4 s = 26 fps vs 24 target; tick mean 3.4 ms, p95 4.6 ms / 41.7 ms budget.
- System VRAM at idle 2530/10240 MB shared; app adds ~0 on the raster path (Qt 2D
  blit of one 960² texture ≈ tens of MB on a real display — read live in the panel).
- Session log auto-writes to `measurements/interactive_session.json` on close:
  every request/engage/return/window with bridge kinds.

## Verdict mechanism for the owner

Run `venv/bin/python app/interactive.py`, press Smile/Blink/Thinking, watch for pops;
leave it alone and judge whether 60 s of unattended idle repeats visibly (pool is
55 s, so the first repeat lands just past a minute). If control feels real, we have
an engine. If requests feel disconnected from her face, we have a sequencer.
