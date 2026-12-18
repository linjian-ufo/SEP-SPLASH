# SEP-SPLASH notices

SEP-SPLASH is an independent Windows and Linux x86-64 port for the NVIDIA GeForce RTX 4090 D 48 GB. Each component retains its original copyright and license. Read the linked terms before using, modifying or redistributing the software.

## Seppia

**[Business Source License 1.1 and Additional Use Grant](vendor/seppia/LICENSE)** · [Third-party notices](vendor/seppia/THIRD_PARTY_NOTICES.txt) · [Upstream revision](https://github.com/sfumato-ai/seppia/tree/932d2f6de92dc2c5eeebd982a2b8afccfe14d6eb)

Seppia Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI).

The modified copy in `vendor/seppia` changes Qwen4 loading and inference, sparse attention and indexing, MoE kernels, routing, dense operations, prefill, dequantization, DFlash2 tree verification, cost feedback and the build configuration. Changes include Q8_0 and Q5_1 PLE support, draft output reordering, a hot-token table, variable verification sizes and full-vocabulary verification. The video path adds timestamped prompt segments and two-frame temporal patch projection in the Qwen4 vision encoder. The audio path adds feature placement during Qwen4 prefill.

The embedded library retains the sampling defaults and omits the standalone Seppia CLI and upstream test targets. The original Inkling2 token ID ranking is stored in the same order as integer constants in `shortlist.cpp`. Some SM89 kernels use Seppia helper code for format decoding, routing, reductions and convolutions. The Seppia license applies to Seppia and its derivatives. See the Additional Use Grant for production terms.

## Splash

[Apache License 2.0](LICENSE-Splash) · [Third-party notices](NOTICE-Splash.txt) · [Upstream revision](https://github.com/incoai/splash/tree/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d)

The Rust port in `src/budget.rs` adapts VerifyBudget and the StepCosts estimator for online calibration and greedy verification. The scheduler in `src/scheduler.rs` adapts priority aging and idle release for one GPU. The browser client and icons in `assets/` come from Splash with changes for video preview and commentary, local model switching, sampling controls, GPU memory use and SM89 execution statistics. The Splash notices include markdown-it, Highlight.js and their dependencies.

## Toolchain and model weights

The build uses Rust, MSVC or GCC, NVIDIA CUDA Toolkit 13.5 Update 1 and cuBLASLt. The Windows build scripts check components against the [NVIDIA redistribution manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.1.json). [Cargo.lock](Cargo.lock) records Rust dependency versions. The local build collects notices in `dist/licenses/`.

Model weights, draft models and vision projectors must be obtained separately under their respective licenses. NVIDIA, CUDA and other names and trademarks belong to their respective owners.

## Optional media tools

[FFmpeg and FFprobe](https://ffmpeg.org/) are installed separately. Check the license and enabled codecs of your build. See the [video guide](docs/VIDEO.md).

## Direct audio

The project includes acoustic processing code and an offline packer. The model files, converted adapter and ONNX Runtime binaries are separate downloads or local build outputs. The source licenses do not replace the terms of these components. See the [audio guide](docs/AUDIO.md) for the pinned inputs.

- [SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) by FunAudioLLM and Alibaba Group uses the [FunASR Model Open Source License Agreement](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE). The packer uses the [mlx-community conversion](https://huggingface.co/mlx-community/SenseVoiceSmall), official normalization data and vocabulary to build an independent BF16 acoustic projection.
- The [Audio Spectrogram Transformer](https://github.com/YuanGongND/ast) by Yuan Gong and collaborators supplies [sound event features](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593). See its [BSD 3-Clause license](https://github.com/YuanGongND/ast/blob/master/LICENSE).
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) supplies the compatible tokenizer and embedding basis. Check the license for your particular weights, conversions and derivatives.
- Optional [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) speaker isolation uses the CPU version of [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2). The ONNX Runtime C API headers under `vendor/ort` retain the [MIT license](vendor/ort/LICENSE). The optional installer also copies the runtime notices and VoxLock license to the local speaker directory.
