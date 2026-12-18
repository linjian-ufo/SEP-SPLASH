# Direct audio and live listening

[Project overview](../README.md) · [Platforms and clients](PLATFORMS.md) · [Video soundtrack](VIDEO.md) · [Live video](LIVE.md)

Use **Live listening** beside the message box to ask about a conversation while it is happening. The engine feeds acoustic vectors into Qwen4-35B-A3B during prefill. It never writes an intermediate transcript or calls a speech-to-text service. Answers can change as more audio arrives.

| Source | What to do |
| --- | --- |
| Microphone | Click **Start**, grant access and speak. Close the panel to stop capture. |
| System audio | Share a browser tab or screen and enable audio sharing in the picker. Availability varies with the operating system and browser. You can mix in your microphone. |
| Local file | Select an audio file or video with a soundtrack. Playback controls how much the server hears. A dropped audio-only MP4 opens the audio workflow. |
| External | Start a session, then run the bridge command shown in the panel or send PCM from an application. |

Browser capture requires a secure context such as the loopback address, Web Audio and AudioWorklet. Microphone and screen sharing additionally depend on the corresponding browser capture permissions. Browsers without capture support can use **External**. Copy the generated command, replace `audio.wav` with your file and run it on the client with [the bridge](#send-a-stream-from-a-client). Keep the panel open while receiving results.

For synchronized video and sound, enable **Direct audio** on the [video attachment](VIDEO.md) or in [Live](LIVE.md). The same model receives the visual and acoustic features. Supply only sources you have permission to process.

## Install on the GPU host

Start with a [working server](PLATFORMS.md). The base model, draft and projector are separate from the audio adapter. Install [FFmpeg and FFprobe](https://ffmpeg.org/download.html) in `dist/media-tools/` or on the host's `PATH`. Use a recent FFmpeg build with the `fd` protocol for seekable MP4 and M4A input. The live PCM API itself requires no FFmpeg. Budget about 901 MiB for the adapter file and allow additional GPU memory for the encoder workspace. If memory is tight, reduce the context or free other GPU allocations.

Read [the component licenses](../NOTICE.md#direct-audio) first. From the repository root, use a Python 3.11+ virtual environment with `curl` available. In the examples `python` means that environment's interpreter.

```bash
python -m pip install numpy safetensors sentencepiece tokenizers gguf
python tools/fetch_audio.py
python tools/pack_audio.py --sources build/audio-sources --tokenizer build/audio-sources/qwen/tokenizer.json --qwen "/path/to/model-00001-of-00002.gguf" --out dist/media-tools/qwen4-direct-audio.bin
```

Replace the `--qwen` argument with your compatible Qwen4-35B-A3B first GGUF shard containing `token_embd.weight`, or the BF16 safetensors shard containing `model.language_model.embed_tokens.weight`. On Windows use a path such as `"D:/Models/profile-8/model.gguf"`. The packer refuses to overwrite an existing adapter. Use a fresh output path when testing a replacement.

The [download tool](../tools/fetch_audio.py) requests six fixed public files over HTTPS and checks SHA-256 hashes. It never downloads the base LLM. Use `python tools/fetch_audio.py --offline` to verify an existing cache. The [packer](../tools/pack_audio.py) runs offline. For a manual installation, put these files under `build/audio-sources/`.

| Directory | Files | Pinned source |
| --- | --- | --- |
| `sense/` | `model.safetensors` | [SenseVoiceSmall conversion](https://huggingface.co/mlx-community/SenseVoiceSmall/tree/8ddd966bd96243cff196422f81f0c5d955814792) |
| `sense-info/` | `am.mvn` and `chn_jpn_yue_eng_ko_spectok.bpe.model` | [FunAudioLLM](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/tree/4fc3c8672be577c524b60dc91b119a70f164ded1) |
| `ast/` | `config.json` and `model.safetensors` | [MIT Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902) |
| `qwen/` | `tokenizer.json` from `tokenizer-compat/` | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat) |

The server looks for `dist/media-tools/qwen4-direct-audio.bin` or the absolute path in `SPLASH_AUDIO_MODEL`. Restart the server after installation. Check `GET /v1/audio/live` for `enabled` and `resident`. The first request loads the adapter and verifies its format, size and payload digest. If direct audio is unavailable, a request that requires it fails explicitly. Text and images work independently.

### Optional speaker focus

On the inference host, run the following command with the server stopped.

```bash
python tools/fetch_audio.py --speaker
```

This downloads [VoxLock v2](https://huggingface.co/arbazsiddiqui/voxlock/tree/1df3074af3359070ec1c08d9627f3a28d711b9b9/onnx/v2) and the CPU x64 release of [Microsoft ONNX Runtime 1.23.2](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2). The installer copies `enroll.onnx`, `chunk_int8.onnx`, the runtime library and notices to `dist/media-tools/speaker/`. It checks downloads and preserves existing files. Use `--speaker --offline` to install from the local cache. At runtime the server checks the exact library and model hashes. Check `speaker_focus` in `GET /v1/audio/live` and try a real stream to verify the installation.

## Choose a listening mode

- **Original sound** is the default. Start here for one speaker, music or environmental sounds.
- **Light** or **strong** filtering can help with background noise. Check short names and numbers against the source before relying on them.
- **Speaker focus** uses three seconds of clean speech from the beginning of the stream or an authorized reference sample. Use it for overlapping voices. It can suppress useful speech when the reference is poor. Keep denoising off. This feature isolates a voice without establishing a person's identity.
- **Early preparation** can start processing during a short pause and reuse the result only if the incoming audio still matches. It is off by default. The model receives only observed samples. Provisional answers can be incomplete or wrong.

## Send a stream from a client

The [Python bridge](../tools/audio_bridge.py) uses a [private key file](PLATFORMS.md#use-the-python-clients). It connects only to loopback. Use the documented SSH tunnel for a remote GPU host. Files are paced in real time. Add `--print-results` only if showing the answer in your terminal is appropriate.

```bash
python tools/audio_bridge.py --input meeting.m4a --print-results
python tools/audio_bridge.py --input talk.mp4 --speaker-first --anticipate --print-results
python tools/audio_bridge.py --input talk.mp4 --reference speaker.wav --print-results
python tools/audio_bridge.py --source https://example.org/public/live.m3u8 --print-results
```

Use `--input -` for an existing little-endian PCM16 stream at 16 kHz, mono. The producer should pace raw stdin. For a session opened in the page, add `--session SESSION_ID` and select speaker options in the page. For protected media, keep credentials out of process arguments and use a trusted producer to pipe PCM. Treat unsigned media URLs as public.

### Streaming API

Use the same bearer authentication as the chat API. The engine accepts one active listening session at a time.

1. `POST /v1/audio/live` with a JSON body such as the one below. Save the returned `url` and `events` paths.
2. `POST {url}/chunks/0`, `/chunks/1` and so on, with `Content-Type: audio/pcm` and 1 to 16,000 raw mono PCM16LE samples per request. A 100 ms packet is 3,200 bytes. Check `next_seq` before advancing. Out-of-order and repeated packets return HTTP 409.
3. Read `GET {url}/events` as server-sent events, or poll `GET {url}?after=0` and advance using the returned cursor. `partial` contains text still being generated. `result` completes a window. Handle `quiet`, `unclear`, `error` and `done` separately.
4. `POST {url}/finish` with `{}` to drain the final window and wait for `done`. Use `DELETE {url}` to cancel immediately. End the session before switching models.

```json
{
  "prompt": "Which date and time did they agree on? Mark unresolved details as pending.",
  "interval_ms": 800,
  "window_ms": 8000,
  "max_tokens": 80,
  "denoise": "off",
  "anticipate": false,
  "speaker": "off"
}
```

A `result` applies to its audio window. Later windows may change the answer. In one synthetic color test, the model answered “green” at 1.6 seconds of audio and corrected it to “blue” at 2.3 seconds. The final window at 4.4 seconds also returned “blue.” The times mark positions in the recording. For decisions that depend on exact names, numbers or instructions, wait for the relevant phrase to finish and confirm the answer.

The update interval is 300–5,000 ms. The audio window is 1,000–30,000 ms and must cover at least one interval. Each answer permits 8–256 generated tokens. Choose `off`, `light` or `strong` for `denoise` and `off`, `first` or `reference` for `speaker`. With `reference`, also send `reference_pcm16` as Base64 for exactly 96,000 raw bytes, without a WAV header. Both focus modes require `denoise` set to `off`.

`first_ms` and `completion_ms` start at the packet that triggered an update. Add recording, buffering, transport and display time for perceived latency. A preparation hit reports `prepared: true` and `prepare_ms`. Under load the stream favors the latest window and counts skipped updates in `coalesced`. `audio.audio_tokens` counts acoustic positions. `tokens_per_second` measures generated text.

The server retains up to 100 recent events per session. It discards the audio window at close and retains events for about two minutes. An idle session closes after about 45 seconds. The encoder releases idle GPU allocations after about 20 seconds. Keep reference audio, recordings and answers out of logs and issue reports.

### Short audio questions

Add one `input_audio` block to the final user message in `POST /v1/chat/completions`. Replace `BASE64_AUDIO` with the file contents encoded as Base64. The limit is 30 seconds and 12 MiB of compressed audio. Use the live API for longer recordings.

```json
{
  "model": "8",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "input_audio", "input_audio": {"format": "wav", "data": "BASE64_AUDIO", "denoise": "off"}},
        {"type": "text", "text": "Which color does the speaker mention?"}
      ]
    }
  ],
  "temperature": 0,
  "max_tokens": 32
}
```

Formats include `pcm16`, `wav`, `mp3`, `flac`, `ogg`, `webm`, `m4a`, `mp4` and `aac`. Raw PCM follows the streaming format. Remote audio URLs are disabled. MP4 and M4A use an anonymous temporary handle so the decoder can read an index at the end of a file. The handle is released automatically. The `X-Splash-Audio` response header reports the path, feature count, duration, adapter timing and `intermediate_text` flag.

## How it works

This is an independent acoustic adapter. The published [Qwen4 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and [weight index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json) provide text and vision components. Audio placeholder IDs alone do not provide a trained audio encoder.

The [CUDA encoder](../native/audio_encoder.cu) projects SenseVoiceSmall frame probabilities and AST sound-event features into continuous 2,048-dimensional vectors built from Qwen4 embeddings. It keeps uncertainty across alternatives without decoding a sequence of words. The [bridge](../native/bridge.cpp) reserves positions and [Qwen4 prefill](../vendor/seppia/src/models/qwen4/forward.cpp) consumes the features. The adapter can lose detail about tone, speaker identity and overlapping sounds. Its results depend on the recording, model and question.

## Measured listening results

A Windows test used Qwen4-35B-A3B on one RTX 4090 D 48 GB with a 512K context limit, DFlash2, temperature zero and reasoning off. The same 40 human Chinese-English clips from [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND) and 16 synthetic instructions ran both clean and with simulated office noise at +5 dB SNR. The 112 trials include paired variants of the same 56 clips.

An open-ended question required two details from each clip. Both had to be correct without contradictory alternatives. Codex graded against predefined criteria with configuration labels hidden. This small evaluation is specific to these clips and settings.

| Profile | Earlier CPU transcription | Direct audio, unfiltered | Earlier median time to first text | Direct median time to first text |
| --- | ---: | ---: | ---: | ---: |
| 8 · AD-IQ4_XS | 59/112 | 73/112 | 2,066.2 ms | **397.3 ms** |
| 6 · Q8_0 | 60/112 | 72/112 | 2,091.7 ms | **409.6 ms** |

Both paths received the same completed MP4 with a gray image and AAC audio. Timing covers request processing through the first visible text. It excludes waiting for the speaker and does not predict live microphone latency. These figures came from the original Windows evaluation before the Linux port. The older path used Whisper Small on the CPU.

Accuracy varied by task. In a separate multiple-choice run on the paired inputs, profile 8 went from 93 to 95 correct out of 112. Profile 6 went from 97 to 94. Test critical names, dates and numbers on representative audio.

## Check your installation

On an isolated server, supply a 1.5–30 second, mono 16 kHz PCM16 WAV that you have permission to use. The integration test checks authentication, chunk order, silence, the acoustic input count, event delivery and session cleanup. It never opens a microphone.

```bash
python -X utf8 tests/audio_integration.py --port 8080 --wav sample.wav
node --test tests/audio_stream.test.js
```
