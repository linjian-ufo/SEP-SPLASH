# SEP-SPLASH

**Qwen4-35B-A3B inference on Windows and Linux, with browser and API access from macOS. The machine-code kernels are optimized exclusively for the NVIDIA GeForce RTX 4090 D 48 GB.**

> I made a wish in **GTP 6.3 Astra’s continuous mode**. I wanted an inference engine built specifically for my RTX 4090 D 48 GB, right down to the GPU machine code. It built one for me!
>
> **Special thanks to GTP 6.3 Astra!**
>
> — linjian-ufo

[Platforms](#platforms) · [Live listening](#live-listening) · [Live streams](#live-streams) · [Video understanding](#video-understanding) · [Build and run](#build-and-run) · [Engine design](#engine-design) · [Licenses](NOTICE.md)

SEP-SPLASH runs Qwen4-35B-A3B on a single GPU. It combines Splash’s request scheduling and adaptive verification with Seppia’s CUDA inference paths. A Rust service hosts the chat interface and API. The native library handles text, images, video, direct audio, DFlash2 speculative decoding and specialized SM89 kernels in the same process.

## Platforms

| Platform | What runs here | Get started |
| --- | --- | --- |
| Windows x64 | CUDA inference, chat, API and Python tools | [Windows setup](#1-build-on-windows) |
| Linux x86-64 | CUDA inference, chat, API and Python tools | [Linux setup](docs/PLATFORMS.md#build-on-linux) |
| macOS · Apple silicon or Intel | Browser, microphone, file input, Python tools and API clients connected to a GPU host | [Connect from a Mac](docs/PLATFORMS.md#connect-from-a-mac) |

On a Mac, use a Windows or Linux NVIDIA host for inference. There is no local Metal backend. Linux validation used Ubuntu 24.04 under WSL2. [See the test scope](docs/PLATFORMS.md#validation-scope).

## Live listening

Click **Live listening** in chat and choose a microphone, shared audio, a file or an external stream. Drop an audio-only MP4 to listen to the recording. Choose **Direct audio** on a video or live stream to ask about the picture and soundtrack together.

A separate acoustic adapter feeds continuous features into Qwen4 during prefill. It skips the intermediate transcript. Optional filters help with background noise. For overlapping voices, try speaker focus with a three-second reference. Early preparation can reuse work started during a short pause.

[Install the adapter](docs/AUDIO.md#install-on-the-gpu-host) · [Stream PCM and read events](docs/AUDIO.md#streaming-api) · [Send `input_audio`](docs/AUDIO.md#short-audio-questions) · [Listening results and limitations](docs/AUDIO.md#measured-listening-results)

> **License notice** · Seppia and its derivatives are covered by the [Business Source License 1.1](vendor/seppia/LICENSE). Review its Additional Use Grant before production use. Splash components retain the [Apache License 2.0](LICENSE-Splash).

## Live streams

Select **Live** in chat to watch a stream with timestamped text commentary and optional direct audio. Choose **Share a tab** for a web player, **Stream URL** for HLS, HTTP-FLV or MPEG-TS, or **OBS** for a local RTMP feed. To connect your own application, use **HTTP push** and subscribe to the results with server-sent events. The [Python bridge](tools/live_bridge.py) can also relay RTMP and RTSP playback streams.

On an RTX 4090 D 48 GB running Ubuntu under WSL2, a local MPEG-TS stream with direct audio produced its first text in **390.5 ms** and a complete line in **480.5 ms**. These are medians from four two-second windows, measured after each window arrived. Add recording, transport and player buffering for viewer latency. [See the Windows and Linux measurements](docs/COMMENTARY.md#live-video-with-direct-audio).

[Connect a stream](docs/LIVE.md) · [HTTP API](docs/LIVE.md#http-api) · [Commentary latency and test conditions](docs/COMMENTARY.md)

## Video understanding

Drag an MP4, MOV, MKV or WebM file into chat. Ask about a time range or compare a still image with the recording. Select **Live commentary** on the attachment to follow playback. **Continuous commentary (beta)** starts checked for each new video. It prepares two-second segments during playback and carries recent frame pairs and dialogue into the next answer. Seeking clears that history. Uncheck the option to analyze each segment independently.

[How continuous commentary works](docs/VIDEO.md#continuous-commentary) · [Compare both modes](docs/COMMENTARY.md#recorded-playback)

**400.6 tok/s** was the text generation speed shown for this response on an RTX 4090 D 48 GB. In this recording, the model identified a reading playlist and summarized the opening speech. The screenshot shows the original Chinese interface. The screenshot predates direct audio. The displayed speed measures text generation only.

![SEP-SPLASH video analysis of a reading playlist, showing 400.6 tok/s below the answer](media/sep-video-understanding.png)

[Set up FFmpeg and direct audio](docs/VIDEO.md#set-up-video-input) · [Send a video via the API](docs/VIDEO.md#send-a-video-with-powershell) · [Measure end-to-end latency](docs/VIDEO.md#timing-and-tests)

## Python code completion benchmark

https://github.com/user-attachments/assets/39bc28bb-dd12-4d8f-bb75-6a185b9d49fe

[Download the original MP4](https://raw.githubusercontent.com/linjian-ufo/SEP-SPLASH/main/media/benchmark-4090d.mp4) · 24.6 seconds

The recording shows two runs of the same Python task. Complete `has_close_elements` so it returns true when two entries at distinct positions differ by less than a given threshold. Both responses sort the input and compare adjacent values.

| Time in video | Run | Generation speed shown in the UI |
| --- | --- | ---: |
| 00:10 | First response | **749.8 tok/s** |
| 00:20 | Second response | **844.6 tok/s** |

The original recording uses the Chinese interface. This release includes an English interface. The video shows a 512K context window with vision and DFlash2 enabled. The prompt itself is short and text-only. These are individual readings for one task. Speed varies with the prompt, reasoning effort, model format, context length and GPU load.

## Build and run

For Linux, follow the [native build instructions](docs/PLATFORMS.md#build-on-linux). For macOS, follow the [client setup](docs/PLATFORMS.md#connect-from-a-mac). The PowerShell steps below are for a Windows GPU host.

### 1. Build on Windows

Use a short checkout path and install the following prerequisites.

- A single RTX 4090 D 48 GB with a driver compatible with CUDA 13.5
- Visual Studio 2022 with the x64 C++ tools and Windows SDK
- Rust for the MSVC target with Edition 2024 support
- PowerShell 7, CMake 3.28 or later, Ninja and Python 3.11 or later

```powershell
git clone https://github.com/linjian-ufo/SEP-SPLASH.git
Set-Location SEP-SPLASH
pwsh -NoProfile -File .\tools\build.ps1 -Jobs 6
```

The build downloads the required CUDA 13.5 Update 1 components to `.cuda/`, checks the archive hashes, runs Rust and GPU tests, and stages the runtime in `dist/`. The SM89 build uses NVCC 13.5.79. Changes to the compiler require revalidating the native kernels. Add `-Offline` once the SDK and Rust dependencies are cached.

### 2. Configure your model

Supply your own GGUF weights, compatible DFlash2 draft and vision projector. Edit `dist/models.json` after building. Keep only entries you intend to use and replace the example paths with your own. For a split model, point to the first shard and keep all shards in the same directory.

```json
[
  {
    "key": "8",
    "id": "qwen4-local-8",
    "label": "Qwen4-35B-A3B · AD-IQ4_XS",
    "model": "D:/Models/profile-8/model.gguf",
    "draft": "D:/Models/DFlash2",
    "vision": "D:/Models/profile-8/mmproj.gguf"
  }
]
```

The `key` field is a short model selector. The draft directory must contain `config.json` and `model.safetensors`. Set `draft` or `vision` to `null` to omit that feature. The automatic memory estimates and vocabulary screening depend on matching the [bundled profiles](config/models.example.json). Custom paths use conservative defaults. Use `--prefill-chunk` to set a batch size explicitly.

For video input, place FFmpeg and FFprobe in `dist/media-tools/` or on `PATH`. See the [video guide](docs/VIDEO.md) for setup and codecs. For sound, install the [direct audio adapter](docs/AUDIO.md#install-on-the-gpu-host). Rebuild the application and native library together when upgrading.

### 3. Create a local API key and start the engine

This example creates a random key under your Windows user profile only if the file does not exist. To use another single-line ASCII key file, pass its path to `serve --api-key-file`.

```powershell
$keyDir = Join-Path $env:APPDATA 'SEP-SPLASH'
$keyFile = Join-Path $keyDir 'api-key.txt'
[System.IO.Directory]::CreateDirectory($keyDir) | Out-Null
if (-not (Test-Path -LiteralPath $keyFile)) {
    $bytes = [byte[]]::new(32)
    [System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
    [System.IO.File]::WriteAllText($keyFile, [Convert]::ToBase64String($bytes))
}
.\dist\splash.exe doctor
.\dist\splash.exe serve --model 8 --host 127.0.0.1 --max-context 512K
```

The [local chat page](http://127.0.0.1:8080/) opens when the model is ready. Use it to attach images, audio or videos, change models and adjust reasoning effort and temperature. Press Ctrl+C in the server console to exit.

The engine keeps one model resident at a time. After 10 idle minutes it releases the weights and reloads them on the next request. The 512K window holds up to 524,288 tokens including the chat template, text, images, video tokens, acoustic features and generated output. Available memory depends on your model and other applications.

### 4. Test the API

Run this in a second PowerShell window. Requests accept the current model number or the ID reported by `/v1/models`.

```powershell
$base = 'http://127.0.0.1:8080'
$keyFile = Join-Path $env:APPDATA 'SEP-SPLASH/api-key.txt'
$auth = @{ Authorization = 'Bearer ' + [System.IO.File]::ReadAllText($keyFile).Trim() }
$id = (Invoke-RestMethod "$base/v1/models" -Headers $auth).data[0].id
$payload = @{
    model = $id
    messages = @(@{
        role = 'user'
        content = 'What is 17 plus 25? Reply with the number only.'
    })
    reasoning_effort = 'none'
    temperature = 0
    max_tokens = 64
} | ConvertTo-Json -Depth 8
$result = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -Headers $auth -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($payload))
$result.choices[0].message.content
$stats = Invoke-RestMethod "$base/v1/stats" -Headers $auth
$stats.splash.machine
$stats.splash.verify_budget
```

`status=loaded` confirms the SM89 module is available. After a generation request, inspect counters such as `up_exec`, `iq_exec`, `gate_exec` and `route_exec` to see which paths ran. The active kernels depend on the weight format, tensor shapes and input length. Use `--machine off` for a comparison with standard CUDA under the same settings.

The server also supports common fields for `/v1/responses`, `/v1/messages`, `/tokenize` and `/metrics`. See [HTTP handling](src/server.rs) and [request conversion](src/protocol.rs) for details.

## Engine design

| Component | Role |
| --- | --- |
| [Scheduler](src/scheduler.rs) | Serializes requests on one GPU. A request blocked by higher-priority work gains one priority level for every 10 seconds of waiting. |
| [VerifyBudget and StepCosts](src/budget.rs) | Calibrates draft acceptance estimates and predicts the cost of another verification row to select a tree size. |
| [DFlash2](vendor/seppia/src/models/qwen4/spec.cpp) | Combines draft probabilities with feedback from the target model to update the verification budget each round. |
| [SM89 kernels](machine/) | Accelerates supported expert projections, gated operations, routing, attention, prefill and vocabulary screening. |
| [Native dispatch](machine/native89.cpp) | Chooses a kernel for each supported weight layout and tensor shape, with execution counters for each path. |
| [Video pipeline](src/video/) | Samples frames around scene changes, fits timestamped pairs into the remaining context and uses NVDEC with CPU fallback. |
| [Rust and CUDA bridge](native/bridge.cpp) | Exposes a versioned in-process API for loading, tokenization, images, temporal frame pairs, streaming and cancellation. |

## Credits and licensing

SEP-SPLASH builds on [Splash](https://github.com/incoai/splash) and a modified copy of [Seppia](https://github.com/sfumato-ai/seppia). Thank you to both teams. [NOTICE.md](NOTICE.md) lists the source revisions, changes, licenses and third-party notices. Model weights, private configuration and prebuilt runtime packages are excluded.
