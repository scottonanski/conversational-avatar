# Release verification

This report describes an earlier installation with Whisper and the original PMM command line. The current app uses Cactus Whistle and the bundled PMM mind by default. For current instructions see [installation](../README.md#install), [runtime checks](../README.md#troubleshooting) and [facial motion verification](learned-motion.md#checking-the-result).

The candidate was tested on an Ubuntu 26.04 desktop with an RTX 3080 (10 GiB), NVIDIA driver 595.99.02, CUDA 12.6 from the Python lock, and a PipeWire audio session. The existing research installation was retained. The candidate was cloned into fresh directories whose names contain spaces. Setup used the machine's installed system prerequisites, Ollama models, and shared `uv` download cache, with a new project environment and newly downloaded application assets.

## Release checklist

| Gate | Evidence |
| --- | --- |
| 1. Clean clone into an arbitrary directory | Cloned the candidate into `Kate final install`, outside the development tree. |
| 2. Setup without a development environment | `./setup.sh` completed in 64.7 s in the fresh clone. |
| 3. Setup can be rerun | `./setup.sh --pmm` reverified the same files in 17.8 s with zero application asset downloads. |
| 4. Python dependencies and model files verified | `uv pip check` confirmed 240 compatible packages. The installer verified every asset in `config/models.lock.toml` by size and SHA-256. The install used about 11 GiB, plus shared caches and Ollama weights. |
| 5. Launch from another directory | Ran the root launchers by absolute path from the directory above the clone. |
| 6. Display and animate the supplied portrait | Native Qt paint events recorded throughout playback. Reviewed three frames from a rendered 512×512 clip and confirmed visible facial motion. |
| 7. Typed conversation reaches a real model | Native desktop probes submitted text through the input field. Qwen and Granite generated replies rendered by FLOAT and played through Kokoro. |
| 8. Microphone transcription and speech synthesis | Native PortAudio and PipeWire were active. Whisper transcribed a repeatable 16 kHz utterance injected after echo cancellation. Kokoro played the follow-up with zero reported audio underruns. A person speaking into the physical mic and listening to the speakers remains to be verified. |
| 9. Listening, thinking and speaking | Native paints observed in all three states. The two completed replies painted 118/118 and 94/94 motion frames. |
| 10. Interruption and cancellation | The injected utterance triggered a stop after 180.1 ms. The interrupted stream submitted 15,360 of 121,920 PCM samples, then Whisper's transcript started a follow-up turn. |
| 11. Configure a different model | Changed `[ollama].model` to `phi4-mini:3.8b-q4_K_M`. Ollama reported the model at 100% CPU with the configured 1024-token context. |
| 12. Configure a different voice | Changed `[voice]` to `af_heart` and `en-us`. Kokoro returned a 2.38 s clip using `af_heart`. |
| 13. PMM runs independently | Launched Kate and its bundled PMM with the entire development directory hidden using `bwrap`. An empty user cache stayed free of face-alignment weights because the installer had already verified both local files. |
| 14. Experiences and commitments survive restarts and upgrades | Granite recalled “Cedar Lantern” in a new desktop process, and the matching `commitment_open` event exists. A copied old ledger grew from 162 to 177 events with every old row unchanged. The new turn recalled the bright blue paper. |
| 15. RAM and VRAM envelope | On this RTX 3080, 2 s samples across desktop runs peaked at 9,750 MiB of total GPU usage and 4,398 MiB RSS for an avatar process. See the comparison below. |
| 16. Repeated shutdowns leave no orphans | After multiple desktop and scripted launches, the process table showed zero remaining candidate Python or Kokoro processes. Ollama showed zero loaded models after the final PMM and Qwen closes. |
| 17. Sustained conversation | One desktop process completed six coherent PMM turns in 150 s with 408,600 PCM samples submitted for playback and no resource exhaustion. |
| 18. Missing dependencies give an actionable error | In an uninstalled clone, `launch-avatar.sh` exited with status 1 and directed the user to run `./setup.sh` from its application root. |
| 19. No dependency on the archived research tree | The archive remains outside the installed layout. The isolated launch hid both research and standalone PMM directories. |
| 20. README reproduced independently on supported hardware | The documented setup and launch commands ran from a local clone of the candidate on the RTX 3080. Reproduction by a second operator on another supported system and the public GitHub clone remain pending. |

## Comparison with the prior installation

Using the baseline's rain prompt and Qwen model, the candidate's scripted turn took 8.600 s versus 8.777 s for the previous installation. The candidate generated 6.28 s of speech and 157 frames versus 4.92 s and 124 frames in the baseline. The candidate process took 25.022 s including startup and shutdown, with 4,510,732 KiB peak RSS. The baseline process took 25.711 s. Each result is a single run.

The [baseline](release-baseline.md) reported a 9.658 s first-paint time for Granite on the pond-animal prompt. In the candidate the same prompt reached first paint in 9.405 s and recalled the subject of the current question. The candidate's short vegetable reply reached first paint in 10.721 s. The longer commitment and recall turns reached first paint in 23.624 s and 30.228 s respectively. These are individual observations from separate sessions. Model, ledger history and generated reply length affect timings.

The ordinary Qwen model was observed entirely on CPU. Ollama reported Granite at 52–67% GPU across the sampled sessions, with a 4096-token context. Granite and the renderer shared the 10 GiB device. The sampled maximum left 490 MiB available during that run. This is a single-machine operating measurement.

In the sustained PMM session, first paint took 77.849 s for the initial turn and 5.515–7.900 s for the next five. The initial turn is a recorded latency outlier.

K.A.T.E. passes the PMM CLI's `assistant` field to Kokoro. In the commitment recall test, the raw `COMMITMENT_OUTCOME` record stayed out of speech. Granite's visible reply itself mentioned the ledger and commitment ID, and those words were spoken.

## Reproduction and publication

For the automated checks, use the installed Python environment. Run the native probe in a desktop audio session with the configured Qwen model installed.

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests
.venv/bin/python -m tests.integration.test_native_conversation
```

For the PMM restart check, use a disposable test ledger. Ask Granite to remember a new commitment, wait for completed playback, close Kate, and ask about the commitment in a new session. Compare a backup of the initial ledger with the upgraded copy and confirm the original event rows still match. The automated CPU checks are configured in `.github/workflows/release-checks.yml`. The installed suite passed all 27 tests locally. The asset-free simulation passed 26 with the local speech integration skipped. Local runs are recorded in `.harness/evidence.jsonl` under `final-clean-install`, `final-release-regressions`, `final-native-candidate-paint`, `clean-pmm-sustained`, `clean-pmm-ledger-preservation`, `final-pmm-no-dev-checkouts`, `final-matched-ollama-baseline`, and `final-clean-shutdown`.

Public release is pending portrait redistribution confirmation, physical voice validation, and independent reproduction on supported hardware. See [third-party notices](../THIRD_PARTY_NOTICES.md).
