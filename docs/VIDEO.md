# Video understanding in SEP-SPLASH

[Return to the README](../README.md#video-understanding) · [Continuous commentary](#continuous-commentary) · [Live streams](LIVE.md) · [API example](#send-a-video-with-powershell) · [Timing and tests](#timing-and-tests)

Ask a question about a whole recording, select a time range, or follow an uploaded file as it plays. The service passes timestamped pairs of RGB frames to the Qwen4 vision encoder. Enable [direct audio](AUDIO.md) to include acoustic features from the soundtrack. You can ask about the speaker and the screen in the same request.

## Set up video input

1. [Build the engine](../README.md#build-and-run) and set `vision` in `dist/models.json` to a compatible Qwen4 projector. Rebuild the Rust application and the native library together. The two components use ABI version 7.
2. Install [FFmpeg and FFprobe](https://ffmpeg.org/download.html) on the Windows or Linux GPU host. Place both executables and their required libraries in `dist/media-tools/` or add their directory to `PATH`. For GPU decoding, choose a build with CUDA acceleration, CUVID decoders and `scale_cuda`. For browser preview conversion, include `libx264` and an AAC encoder.
3. For sound, install the [direct audio adapter](AUDIO.md#install-on-the-gpu-host). A microphone or a file without a video track belongs in **Live listening**. A dropped audio-only MP4 opens that workflow automatically.
4. Start the vision profile and open [the chat page](http://127.0.0.1:8080/). An authenticated `GET /v1/models` lists `video` in `input_modalities` when a projector is configured and both FFmpeg tools are available. Check `video.direct_audio` for soundtrack support. These fields describe installed components. Test a clip to confirm that the chosen codec and model work together.

The repository contains source code. Supply your own weights and media tools. Text and still images work independently of the video tools. On macOS, use [the client guide](PLATFORMS.md#connect-from-a-mac). The GPU host decodes and processes the upload.

## In the chat page

Drag a video into the chat or select **+**. Try an MP4, MOV, MKV or WebM file. Support depends on the streams inside the container. Expand **Time range** to set start and end times in seconds. Leave both fields empty to analyze the full duration.

| Quality | API preset | Default sample rate | Frame limit | Tiles per pair | Suggested use |
| --- | --- | ---: | ---: | ---: | --- |
| Low latency | `realtime` | 1 fps | 512 | 288 | A quick overview or commentary |
| Balanced | `balanced` | 2 fps | 1,024 | 768 | General questions about a clip |
| Detail | `detail` | 2 fps | 2,048 | 1,536 | Text on a screen or small objects |

Increase **Rate** for fast motion. **Scene detection** favors cuts within sampling intervals. For a long recording with small text, narrow the time range before increasing the resolution. **Direct audio** starts checked when available. Clear it for visuals only. For speech in noise, compare the original signal with the light and strong filters.

For example, ask *What changed on screen after the speaker started reading? Separate visible actions from the spoken words and include timestamps.* Replay the recording to check names, numbers and words spoken across segment boundaries.

### Continuous commentary

1. Add a recording. **Continuous commentary (beta)** starts checked when you add a video. Leave it checked for questions that depend on what happened earlier. Uncheck it to analyze segments independently.
2. Choose a range, quality and optional speech settings. Click **Live commentary** on the attachment. Playback starts muted. The player uses two-second segments, disables reasoning and sets temperature to zero for commentary. Chat keeps its own settings.
3. Read each line as it streams. The timing starts when the segment ends. The engine can decode frame pairs and prepare audio samples while the segment plays, so some work has already finished by then. The first-text and completion times reflect the remaining wait. If preparation fails, the request can still process the segment on demand.
4. Seek to jump to a different point. The player cancels pending work and clears its visual and text history. Close the dialog to stop. If playback gets ahead of the model, it pauses at the next boundary and resumes when the previous result arrives. The dialog displays up to 120 results.

For a live source, select **Live** next to the message box. [Stream commentary](LIVE.md) favors recent footage and can skip segments if the model falls behind.

The vision encoder sees timestamped pairs of frames in playback order. With **Scene detection** on, continuous mode can sample fewer frames in still scenes and adjust pairs around cuts. The player preserves earlier turns so the model can reuse the matching part of its context. After eight segments, it keeps the last visual segment and up to ten short text excerpts of up to 96 characters each. Earlier descriptions can contain mistakes.

Browsers that cannot play the original stream can use a converted H.264/AAC preview of up to 30 seconds. Commentary can follow only the playable portion. **Send** analyzes the original upload, including any selected range beyond the preview. The timeline tool below can also cover the full file.

## Send a video with PowerShell

Use the key created during [setup](../README.md#build-and-run). Change `$path` to a local recording. Upload the original bytes once, then pass the returned `url` in a `video_url` content part. This example releases the handle after the response.

```powershell
$base = 'http://127.0.0.1:8080'
$path = (Resolve-Path -LiteralPath '.\sample.mp4').Path
$keyFile = Join-Path $env:APPDATA 'SEP-SPLASH/api-key.txt'
$headers = @{ Authorization = 'Bearer ' + [IO.File]::ReadAllText($keyFile).Trim() }
$model = (Invoke-RestMethod "$base/v1/models" -Headers $headers).data[0]
if ('video' -notin $model.input_modalities) { throw 'Check your projector and FFmpeg installation.' }
$clip = Invoke-RestMethod "$base/v1/videos" -Method Post -Headers $headers -InFile $path -ContentType 'application/octet-stream'
try {
    $body = @{
        model = $model.id
        messages = @(@{
            role = 'user'
            content = @(
                @{ type = 'video_url'; video_url = @{ url = $clip.url } }
                @{ type = 'text'; text = 'Describe the changes in chronological order. Include timestamps.' }
            )
        })
        video_options = @{
            preset = 'balanced'
            fps = 2
            scene_detection = $true
            decoder = 'auto'
            direct_audio = $false
            denoise = 'off'
        }
        enable_thinking = $false
        temperature = 0
        max_tokens = 300
    } | ConvertTo-Json -Depth 10
    $result = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -Headers $headers `
        -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body)) `
        -ResponseHeadersVariable responseHeaders
    $result.choices[0].message.content
    ($responseHeaders['X-Splash-Video'] -join '') | ConvertFrom-Json
} finally {
    Invoke-RestMethod "$base/v1/videos/$($clip.id)" -Method Delete -Headers $headers | Out-Null
}
```

To include sound with an installed adapter, set `direct_audio` to `$true`. The API default is off. The `denoise` values are `off`, `light` and `strong`. Older clients can still send `transcribe: true` to request direct audio. No transcription process runs. To analyze part of the recording, set `start_seconds` and `end_seconds` in `video_options`. Each `video_url` object can override request settings for its own clip.

### Sources and endpoints

| Source | How to provide it |
| --- | --- |
| Local upload | `POST /v1/videos` with raw video bytes and a `video/*` or `application/octet-stream` content type. Reuse the returned `splash-video:…` URL in subsequent turns. |
| Inline data | Use a `data:video/mp4;base64,…` URI. The entire JSON request must fit in 32 MiB after encoding. |
| Public link | Use a direct, downloadable HTTPS URL on port 443. The server makes an outbound request to the public host. It rejects private addresses, redirects, local paths and playlists. It sends no chat credentials or cookies and uses no system proxy. |

All video endpoints require authentication. Use `GET /v1/videos/{id}/preview` for a compatible MP4 preview. The old `/transcript` endpoint is gone. Inspect `audio`, `audio_tokens`, `audio_ms` and `audio_cached` in the clip report. Release the handle with `DELETE /v1/videos/{id}`.

For streaming, set `stream` to `true` on the chat request. For `/v1/responses` use `{"type":"input_video","video_url":"…"}`. For `/v1/messages` use `{"type":"video","source":{"type":"url","url":"…"}}`. The token counter at `/v1/chat/completions/count_tokens` and `/apply-template` perform the media processing needed to calculate visual tokens.

### Continuous commentary over HTTP

Upload a recording once as in the example above. Send `"video_options": {"continuous": true}` at the top level of a chat request. In each user turn, supply a `video_url` part for one segment. The following object is the value of `video_url`. Replace the placeholder with the upload URL.

```json
{
  "url": "splash-video:<upload-id>",
  "start_seconds": 0,
  "end_seconds": 2,
  "preset": "realtime",
  "fps": 1,
  "scene_detection": true,
  "adaptive_fps": true
}
```

- To prepare the segment early, POST the same object as JSON to `/v1/videos/{id}/prepare` with authentication. The result contains `ready`, `prepare_ms`, `cached` and `audio_cached`. Preparation caches media for the requested interval without generating an answer. Use the same settings when requesting the answer.
- Set `stream` to `true` to receive text as it is generated. Include previous user and assistant turns on the next request. Keep up to eight ordered, non-overlapping segments from a single upload, each longer than zero and at most four seconds. Reset the turns after seeking. The [timeline client](../tools/video_timeline.py) shows how to manage the history.
- Each segment has a ceiling of 1,792 visual tokens including timestamps and delimiters. The per-upload caches hold up to 96 MiB of decoded media and 6 MiB of audio samples. Memory pressure or a change in sampling settings can require another decode.

### Limits and sampling

- An ordinary request can include up to four videos across user turns. The continuous mode above has its own segment limit. Each source is limited to 1 GiB and two hours. The store holds up to eight uploads totaling 4 GiB. Handles expire after 30 minutes without access. Two analyses and two transfers or previews can be active at once.
- `decoder` accepts `auto`, `nvdec` or `cpu`. Automatic decoding tries NVDEC with GPU scaling when possible, then NVDEC with host scaling and finally CPU decoding. Strict `nvdec` returns an error when hardware decoding fails.
- `fps` accepts 0.01 to 60. `scene_threshold` accepts 0 to 1 and defaults to 0.18. Set `scene_detection` to `false` for uniform sampling. `max_frames` accepts 2 to 2,048 and `max_tiles` accepts 16 to 4,096.
- The [planner](../src/video/plan.rs) uses the available context after counting the prompt, chat history and acoustic features and reserving space for the answer. It adapts resolution and sampling across the chosen time range. `max_video_tokens` sets a request ceiling from 32 to 131,072. Up to 1,024 temporal pairs share this budget, including space for timestamps and delimiters.
- The [vision encoder](../vendor/seppia/src/models/qwen4/vision.cpp) projects two successive sampled frames together. An odd final frame is repeated. Each pair receives a timestamp in the original timeline. One merged 32 × 32 tile contributes one visual token.

The browser omits uploaded files, handles and preview URLs from saved chats. Questions and generated answers still follow the chat history settings. Use `store: false` with the Responses API when you do not want to retain the response. Treat uploaded media and model answers as potentially sensitive.

## Timing and tests

The number next to a chat answer is generated text tokens per second. Measure upload, time to first text and total response time separately. The `X-Splash-Video` response header reports the decoder, sampled frames, dimensions, visual tokens and cache state for each clip. `GET /v1/stats` includes `last_request.video` and `video_jobs`. These summaries omit filenames, source URLs, upload IDs and raw audio. The encoder processes longer soundtracks in chunks of up to 30 seconds. Choose a narrower time range if the features exceed the available context.

With the server running, use the Python tools from the repository root. They connect to loopback and read the same default key file as SEP-SPLASH. If the service uses `--api-key-file`, set `SPLASH_API_KEY_FILE` to that file path for the Python clients.

```powershell
python -X utf8 tools/video_timeline.py .\sample.mp4 --window 2 --pace --continuous
python -X utf8 tools/benchmark_commentary.py .\sample.mp4 --repeat 3
python -X utf8 tools/benchmark_video.py .\sample.mp4 --preset balanced --repeat 3
```

Add `--direct-audio` to include sound. The [commentary benchmark](../tools/benchmark_commentary.py) compares independent and continuous playback. See [latency measurements](COMMENTARY.md) for metric definitions. The whole-video benchmark warms up the model, uploads a fresh copy per run and reports median first-text and completion latency including upload. Use an idle server and keep the prompt, clip, model, preset and speech settings fixed between runs.

For a CPU-only check, put FFmpeg and FFprobe on `PATH` and run the following command. It creates a short test clip, verifies frame order, timestamps, cache reuse, preview conversion and handle deletion, then removes temporary files. It requires FFV1 and libx264 support.

```powershell
cargo test --release --locked video_cpu_round_trip -- --ignored
```

The Windows and Linux builds run the [CUDA temporal patch test](../native/test_video.cpp). For [model integration tests](../tests/video_integration.py), start a separate 512K vision server on port 18089 with NVDEC available. The test creates temporary files using FFmpeg with libx264, libvpx-vp9 and FFV1. It checks reversed color sequences, mixed image and video input, multiple containers, token counts, streaming, authentication and deletion.

```powershell
node --test tests/video_stream.test.js tests/live_stream.test.js
python -X utf8 tests/video_integration.py --port 18089
python -B -X utf8 tests/video_continuity.py --port 18089
```

To check the direct audio path too, append `--speech-sample .\voice.mp4` with a local recording containing clear speech in its first 15 seconds.
