# Third-party models, runtimes and licenses

Dictate's own source code is MIT-licensed; because the binary statically links
`tinyasr` (GPL-3.0-or-later), distributed binaries of Dictate are licensed
under the GNU General Public License v3.0 or later (see `LICENSE`). The
following are separate works, downloaded at runtime or compiled in; they are
not relicensed by Dictate.

## Bundled in the binary

### tinyasr

- Project: <https://github.com/dkaraush/tinyasr>
- Version: 0.1.0 (crates.io)
- License: GNU General Public License v3.0 or later (GPL-3.0-or-later)
- Pure Rust on-device speech recognition engine (Zipformer / Zapformer INT4 +
  Silero VAD). Statically linked into Dictate for Persian speech recognition.

### whisper.cpp / whisper-rs

- Project: <https://github.com/ggml-org/whisper.cpp>
- Rust bindings: `whisper-rs` 0.16.0 and `whisper-rs-sys` 0.15.0
- Bundled whisper.cpp version: 1.8.3 (as recorded by
  `whisper-rs-sys` 0.15.0's `whisper.cpp/CMakeLists.txt`)
- License: MIT
- Copyright notice: `Copyright (c) 2023-2024 The ggml authors`
- Built with `GGML_NATIVE=OFF` and AVX/AVX2/FMA/F16C/AVX512/SSE4.2 disabled,
  so the binary runs on the x86_64 baseline. It is statically linked into
  Dictate.

### Symphonia audio decoder

- Project and corresponding source: <https://github.com/pdeljanov/Symphonia/tree/v0.5.5>
- Version: 0.5.5, including its codec, format, metadata, core and Xiph helper crates
- License: MPL-2.0, <https://www.mozilla.org/MPL/2.0/>
- Copyright: `Copyright (c) 2019-2022 The Project Symphonia Developers.`
- Enabled codecs: AAC, MP3, FLAC, Vorbis, PCM and ADPCM; containers: ISO MP4,
  Matroska/WebM, OGG and WAV. No ffmpeg or native decoder is linked.
- Unmodified MPL source files remain MPL-2.0; the separate Dictate code remains
  MIT. Source for the bundled library is available at the versioned link above
  and from crates.io under the same crate versions recorded in Cargo.lock.

### Rust dependencies

Cargo dependencies and their licenses are listed by
`cargo metadata` / `cargo deny` tooling. The direct dependencies introduced
for file transcription include `tempfile` (MIT/Apache-2.0; also used for Linux
platform integration). Dependencies for the small engines are `flate2` (MIT/Apache-2.0), `libloading` (ISC),
`sha2` (MIT/Apache-2.0), `tar` (MIT/Apache-2.0), and `whisper-rs` /
`whisper-rs-sys` (Unlicense, <https://unlicense.org>; Rust bindings to the
MIT-licensed whisper.cpp above).

## Bundled beside the binary

### Vulkan loader (Linux and Windows)

- Project and corresponding source: <https://github.com/KhronosGroup/Vulkan-Loader/tree/v1.4.363>
- Version: 1.4.363 (Windows SDK/runtime 1.4.363.0)
- License: Apache-2.0, with permissive exceptions; complete upstream license
  texts are shipped as `LICENSE-vulkan-loader.txt`.
- Linux builds use the unmodified Khronos source and matching Vulkan-Headers
  v1.4.363 on Ubuntu 24.04 (x86_64 and aarch64), preserving the release's
  glibc 2.39 floor. Source tarball SHA-256:
  - Vulkan-Loader: `cc520304a4d8de9a6a1699553d6090aef0c25f87ef6cbc16b7c84ebd99093264`
  - Vulkan-Headers: `cbaf687d3c59b9666fe080e7f8396b6b4f4d344a768ee6b337c59852f4526b68`
- Windows uses `runtime/x64/vulkan-1.dll` from the pinned LunarG SDK installed
  by CI, with an exact DLL version check before packaging.
- The application directory loader takes precedence over system directories
  on both platforms. A recent loader supports older ICDs; GPU drivers are
  supplied by the user, not bundled. No ICD means a visible CPU fallback.

## Downloaded models and runtimes

### Fluid Speech Pro INT8 ONNX

- Attribution: Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra.
- License: CC BY 4.0. [Upstream license](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/blob/fa588e9f87f1b9ad0ca2e2d8f7eaf84dc3803581/LICENSE) and [notice](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/blob/fa588e9f87f1b9ad0ca2e2d8f7eaf84dc3803581/NOTICE).
- [Pinned export](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/tree/fa588e9f87f1b9ad0ca2e2d8f7eaf84dc3803581) downloads with `dictate download --fluid-pro`.

### TinyASR Persian (Telegram Zapformer INT4)

- Project: <https://huggingface.co/TelegramMessenger/TinyASR>
- Pinned revision: `7a22af6ecb5b28aab96afb92be6b528b079a4d7d`
- File: `models/fa.tzf.gz` (35,815,690 bytes, SHA-256
  `88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f`), unpacked
  to `fa.tzf` (40,114,515 bytes, SHA-256
  `a80a02ad9ebf8d07b44ab748f7117a76406dab060b4db24d919095e4aab18d8e`).
- License: GNU General Public License v3.0 or later (GPL-3.0-or-later).
  Trained primarily on YODAS v3 (ESPnet, CC BY 3.0).
- Downloads with `dictate download --tinyasr-persian` (reuses the shared Silero
  VAD v6 file).

### Persian Nano (Cohere Transcribe 2.0 Nano fine-tune)

- Attribution: Cohere Transcribe 2.0 Nano by Cohere Labs, fine-tuned for Persian (Farsi) by saostad on `shekar-ai/Neyshekar`, Mozilla Common Voice and `MahtaFetrat/Mana-TTS` (all CC0-1.0) and the Persian part of [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) (© Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); text spelling normalized).
- License: Apache 2.0.
- [Pinned export](https://huggingface.co/saostad/cohere-transcribe-2.0-nano-fa/tree/2413484ffaf91d05f6d468907229040d1fe05fae/onnx) downloads with `dictate download --persian-nano`.

### BuzzASR English and BuzzASR Persian (Whisper-large-v3 fine-tunes)

- Attribution: BuzzASR by Lemn Lab with EleutherAI ([paper](https://arxiv.org/abs/2609.09554)), full fine-tunes of OpenAI Whisper-large-v3 ([BuzzASR/english](https://huggingface.co/BuzzASR/english), [BuzzASR/persian](https://huggingface.co/BuzzASR/persian)). Converted to INT8 ONNX with `scripts/export-buzzasr-onnx.py`.
- License: MIT (BuzzASR models and Whisper).
- [Pinned English export](https://huggingface.co/saostad/buzzasr-english-onnx/tree/ec7d775e4926a664774932ed97600b870de760ff) downloads with `dictate download --buzz-english`.
- [Pinned Persian export](https://huggingface.co/saostad/buzzasr-persian-onnx/tree/3cf173cd8cdfc9aae79da724ba1d08ee3fb1a582) downloads with `dictate download --buzz-persian`.

### Whisper Tiny English

- File: `ggml-tiny.en-q8_0.bin` (Q8_0 quantization)
- Source repository: <https://huggingface.co/ggerganov/whisper.cpp>
- Pinned revision: `5359861c739e955e79d9a303bcbc70fb988958b1`
- URL used by Dictate:
  <https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.en-q8_0.bin>
- Size: 43,550,795 bytes
- SHA-256:
  `5bc2b3860aa151a4c6e7bb095e1fcce7cf12c7b020ca08dcec0c6d018bb7dd94`
- License: MIT. The OpenAI Whisper weights are `Copyright (c) 2022 OpenAI`;
  the GGML conversion/quantization is distributed by the whisper.cpp project
  (`Copyright (c) 2023-2024 The ggml authors`).

### Moonshine Tiny Streaming English

- Model: `tiny-streaming-en`, quantized `quantized_26_08_21`
- Base URL:
  <https://download.moonshine.ai/model/tiny-streaming-en/quantized_26_08_21/>
- Files, exact sizes and SHA-256:

  | File | Bytes | SHA-256 |
  |---|---:|---|
  | `adapter.ort` | 1,319,664 | `22ecc949e146c49667fda28d102d4e30749a107dc88a396292aa8f277ef1347c` |
  | `cross_kv.ort` | 1,287,544 | `143a36667b8d05fd9d04e8c337b7ee121f37ef299aea6b3d82bdb3d3401950b4` |
  | `decoder_kv.ort` | 32,583,720 | `8852553f312adb6c9aa4d17418015049b30f412209ee569d336548c0044627de` |
  | `encoder.ort` | 7,675,440 | `a8414e1a5dedf9f2093d7680601dd8a9b0433e7020260eafe0e370ead91134ca` |
  | `frontend.model.ort` | 23,344 | `5121b561417b638afce0c6c31b760e37c93cf97f80d9b0031aad1fe7b6f25d61` |
  | `frontend.weights.ort` | 2,093,464 | `217da24ac6f522ebf02da8ef288e77d1ac68d50d4a6821433182e4fbf4204bbd` |
  | `streaming_config.json` | 509 | `74fe5ddebd63b17caf59e8a3b18c17547ff7bce1642050edbb1c3962674f8950` |
  | `tokenizer.bin` | 249,974 | `6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d` |

- Model license: MIT (`Copyright (c) 2025 Useful Sensors, Inc. (dba Moonshine AI)`)
- Project: <https://github.com/moonshine-ai/moonshine>
- Model catalog:
  <https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md>

### Moonshine native runtime

- Version: Moonshine v0.1.5
- Release:
  <https://github.com/moonshine-ai/moonshine/releases/tag/v0.1.5>
- Linux x86_64 asset: `moonshine-voice-linux-x86_64.tar.gz`, 14,576,999
  bytes, SHA-256
  `9c3a87fea93ff2ad957938868f95a0a366dce9ff8ad86bde6cdcf5a4cadb51df`
- Linux arm64 asset: `moonshine-voice-linux-arm64.tar.gz`, 13,316,234 bytes,
  SHA-256 `1600c80a0806b7a2582307c98e7a56f4072e4b060498b08a0b75eb20af42def2`
- License: MIT
- The archive also contains ONNX Runtime 1.23.2 (`libonnxruntime.so.1`,
  Microsoft, MIT, `Copyright (c) Microsoft Corporation`). Dictate extracts
  both libraries under `moonshine-runtime-0.1.5/lib/` and loads them with
  `libloading`. The bundled Moonshine runtime code is MIT
  (`Copyright (c) 2025 Useful Sensors, Inc. (dba Moonshine AI)`).
- macOS/Windows upstream assets are static libraries; Dictate does not
  download or claim support for them in this build.

### Silero VAD v6

- Source:
  <https://github.com/snakers4/silero-vad/raw/1e261b036686cd0017d500ee96acd1c4ba572a9d/src/silero_vad/data/silero_vad.onnx>
- Size: 2,327,524 bytes
- SHA-256:
  `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`
- License: MIT (`Copyright (c) 2020-present Silero Team`)

### NVIDIA Parakeet TDT 0.6B v2 (int8 ONNX export)

- Project: <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2>
- ONNX export: <https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx>
- License: CC-BY-4.0
- Downloaded by `dictate download`; not bundled.

### Fluid Speech Mini

- Project: <https://huggingface.co/FluidInference/FluidSpeechMini>
- Upstream models: NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra
- License: CC BY 4.0
- Downloaded by `dictate download --fluid`; not bundled.

### NVIDIA Nemotron streaming 0.6B

- Model: `nemotron-streaming-en-0.6b-int8`
- Source: <https://huggingface.co/lokkju/nemotron-speech-streaming-en-0.6b-int8>
- Pinned revision: `95df6c82aa796a3fc793f87633dcdb017ac12c07`
- License: PolyForm Shield 1.0.0
  (<https://polyformproject.org/licenses/shield/1.0.0/>), as stated by the
  model card
- Downloaded by `dictate download --live`; not bundled.

## Upstream copyright notices

These notices are reproduced from the upstream license files listed above.

- whisper.cpp: `Copyright (c) 2023-2024 The ggml authors`
- Moonshine code, runtime and models: `Copyright (c) 2025 Useful Sensors,
  Inc. (dba Moonshine AI)`
- ONNX Runtime (shipped inside the Moonshine runtime archive):
  `Copyright (c) Microsoft Corporation`
- OpenAI Whisper weights: `Copyright (c) 2022 OpenAI`
- Silero VAD: `Copyright (c) 2020-present Silero Team` (MIT), see
  <https://github.com/snakers4/silero-vad/blob/master/LICENSE>
- `whisper-rs` and `whisper-rs-sys`: Unlicense, see
  <https://unlicense.org> and each crate's `LICENSE` file

## MIT license text (applies to the MIT-licensed works above)

```text
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
