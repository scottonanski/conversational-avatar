# Runtime layout

`app/main.py` owns the desktop session and turn lifecycle. `app/chat/` selects a conversation provider, `app/audio/` runs microphone capture, Whisper, Kokoro and playback, `app/animation/` maintains continuous StatefulFLOAT motion, and `app/ui/` controls display layout.

On a live turn, Kate passes typed or transcribed input directly to the selected backend, synthesizes its reply, and uses the playback clock to display the corresponding motion. Turning or cancelling a reply follows the existing turn lifecycle. PMM uses a serialized managed turn at the local ledger, with a record of completed generation kept separately from playback status.

`pmm/` is the vendored independent PMM runtime. Its [license](../pmm/LICENSE.md) and provenance travel with the code. `third_party/fast-float/` contains pinned upstream source. `models/`, `third_party/audio.cpp/` and the Python environment are installed locally. Application resource paths resolve from the checkout. The [research archive](research-index.md) preserves the former evaluation workspaces.
