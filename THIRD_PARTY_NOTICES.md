# Third-party notices

| Component | Attribution and terms |
| --- | --- |
| K.A.T.E. application | Scott Onanski, [MIT](LICENSE). |
| Embedded Persistent Mind Model | Scott Onanski, [PMM-1.0](pmm/LICENSE.md). See the [original PMM project](https://github.com/scottonanski/persistent-mind-model-v1.0). |
| Fast-FLOAT | [mohamed-em2m/fast-float](https://github.com/mohamed-em2m/fast-float/tree/6c3d36068d86029f87cf107b75f80c2164b08f19), MIT for its implementation, with the upstream FLOAT license preserved as `third_party/fast-float/LICENSE.md`. |
| Face alignment | [Adrian Bulat's face-alignment library](https://github.com/1adrianb/face-alignment/blob/master/LICENSE) uses BSD 3-Clause. Setup verifies the two upstream S3FD and 2DFAN4 downloads against pinned hashes. |
| FLOAT checkpoint and encoder files | [DeepBrain AI FLOAT](https://github.com/deepbrainai-research/float) is released under CC BY-NC-ND 4.0. Setup downloads the checkpoint and encoder bundle from a [pinned mirror](https://huggingface.co/yuvraj108c/float/tree/91fe8ad510ca97ebd75bdfadb16b973daa1c903c). The original Wav2Vec2 and speech-emotion projects have separate terms. Consult their model cards for reuse. [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h), [speech-emotion encoder](https://huggingface.co/r-f/wav2vec-english-speech-emotion-recognition). |
| Kokoro-82M | [Hexgrad](https://huggingface.co/hexgrad/Kokoro-82M), Apache-2.0. Setup uses the [audio.cpp quantization](https://huggingface.co/audio-cpp/audio.cpp-gguf). |
| audio.cpp | [ShugoAI LLC, v0.9.7](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.7), Apache-2.0. Setup installs the release license alongside the binary. |
| Cactus Whistle and runtime | [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) and [Cactus](https://github.com/cactus-compute/cactus), Apache 2.0. |
| Ollama and language models | Ollama supplies the separately installed model. See the terms for your selected model. [Qwen 2.5](https://ollama.com/library/qwen2.5:1.5b), [Granite 4.2](https://ollama.com/library/granite4.2:8b). |
| Portrait and desktop screenshot | The portrait was carried over from the prior Kate demonstration. Owner confirmation of rights and public redistribution is pending. The screenshot contains this same portrait. |
| Additional Python packages | The installed packages carry their own licenses. The resolved versions are in [uv.lock](uv.lock). |

The application Git tree contains no downloaded model weights.
