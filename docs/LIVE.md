# Live stream commentary

[SEP-SPLASH](../README.md) · [Recorded video](VIDEO.md) · [Latency measurements](COMMENTARY.md)

Click **Live** beside the message box to follow a stream. The engine shows a preview, generates text as the action unfolds and can send the soundtrack to the model as [direct acoustic input](AUDIO.md).

## Choose an input

[Set up video input](VIDEO.md#set-up-video-input), load a vision profile and open the [local page](http://127.0.0.1:8080/). Choose an FFmpeg build with H.264 and AAC encoders. The default preview uses NVENC. Select **Customize commentary → Use CPU encoding for compatibility** for libx264. For a remote browser, follow the [macOS or Linux client instructions](PLATFORMS.md#connect-from-a-mac).

| Your source | Choose | Next step |
| --- | --- | --- |
| A live player in a browser | **Share a tab** | Play the stream in another tab. Click **Choose a tab**, select the player and share tab audio to include sound. |
| A public HLS, HTTP-FLV or MPEG-TS feed | **Stream URL** | Paste its direct media address and click **Start commentary**. For a web page containing the player, use tab sharing. |
| OBS on the GPU host | **OBS** | Click **Wait for OBS** and configure the [local receiver](#local-obs-receiver). |
| Your own publisher or an RTMP or RTSP playback URL | **HTTP push** | Click **Create endpoint**. Copy the ingest URL or the [local bridge](#local-bridge) command. |
| A file on disk | **+** or drag and drop | Select **Live commentary** on the attachment. [Continuous commentary](VIDEO.md#continuous-commentary) starts selected. |

Try **Low latency** and **2 s** for a speaker. Choose **1 s** with **Direct audio** off to prioritize motion, or **4 s** when words are split across segments. Under **Customize commentary**, try *Describe the software actions on screen and the speaker’s instructions in one sentence per segment.* Use [Live listening](AUDIO.md) for a sound-only source.

The preview starts muted. Pausing it leaves analysis running. **Go live** returns to the latest buffered video. Another viewer can select **View active stream** and **Leave preview** without stopping the original session. The owner can select **Stop commentary** to end it. Stop the session before switching or unloading the model.

### Browser capture and direct URLs

- Use the loopback page in a browser with display capture and WebM recording, such as Chrome or Edge. Keep it in front during selection. Capture requires your choice and browser permission. The Live tab capture does not require a microphone. Audio availability depends on the source. Protected players may block capture.
- Direct playback accepts public HTTP on port 80 or HTTPS on port 443. The source must work without login cookies or custom headers. The engine validates redirects and playlist addresses. It does not send engine credentials to the media origin.
- HLS requires complete, unencrypted segments. For speech, use a stream with audio and video together. Separate audio renditions, byte ranges and playlists containing only low-latency parts are unsupported. Playlist and sequence handling follow the relevant parts of [RFC 8216](https://www.rfc-editor.org/rfc/rfc8216.html).
- Private addresses are blocked by default. An operator may set `SPLASH_LIVE_ORIGIN` before starting the engine to allow one trusted numeric IPv4 loopback or LAN origin, such as `http://127.0.0.1:19182`. The scheme, address and port must match. HTTP push is another option. Only process sources you have permission to use.

### Local OBS receiver

1. Select **Live → OBS → Wait for OBS**. TCP port 1935 must be free.
2. In OBS choose **Settings → Stream → Custom**. Set **Server** to `rtmp://127.0.0.1:1935/live` and **Stream key** to `splash`. This is a local stream name. Keep your platform and engine credentials private.
3. Start streaming H.264 video and AAC audio. The preview appears as media arrives. Reconnecting starts a fresh timeline. **Stop commentary** closes the loopback receiver.

Changing an active OBS destination can interrupt a public broadcast. If you are already broadcasting, use a separate output or share the player tab.

### Local bridge

[`tools/live_bridge.py`](../tools/live_bridge.py) uses Python 3.10+ and the key in `%APPDATA%\SEP-SPLASH\api-key.txt`. For a custom key file, set `SPLASH_API_KEY_FILE` to its path. The bridge talks to the engine over loopback.

For a session created in the page, copy the **Local bridge** command from **Connection details** and run it from the repository root. Enter the RTMP(S) or RTSP(S) playback URL when prompted. The bridge uses TCP for RTSP, copies video into MPEG-TS and converts audio to AAC. Use a compatible codec such as H.264. Disconnecting leaves a page-owned session waiting for another publisher.

To start a session from the terminal, use the following command. The bridge prints each completed segment and closes its own session on Ctrl+C.

```powershell
python -X utf8 tools/live_bridge.py --port 8080 --seconds 2 --direct-audio
```

Omit `--direct-audio` for visuals only. Use `--denoise light` to filter background noise. FFmpeg input URLs are visible in the local process list. Keep credentials and private URLs out of commands. Use your own authenticated source adapter and `--stdin` for a protected stream.

### Try it with a test pattern

Run this from the checkout root with the engine on port 8080. It generates a moving test pattern locally. No platform account or video file is needed. The Python pipe preserves binary media on Windows, Linux and macOS.

```python
from pathlib import Path
import shutil
import subprocess
import sys

ffmpeg = Path("dist/media-tools") / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
if not ffmpeg.is_file():
    ffmpeg = shutil.which("ffmpeg")
if not ffmpeg:
    raise SystemExit("Install FFmpeg first")

source = [
    str(ffmpeg), "-nostdin", "-v", "error", "-re", "-f", "lavfi",
    "-i", "testsrc2=size=640x360:rate=24", "-t", "12", "-an",
    "-c:v", "libx264", "-g", "24", "-tune", "zerolatency",
    "-f", "mpegts", "pipe:1",
]
with subprocess.Popen(source, stdout=subprocess.PIPE) as media:
    try:
        subprocess.run(
            [sys.executable, "-X", "utf8", "tools/live_bridge.py", "--stdin"],
            stdin=media.stdout,
            check=True,
        )
    finally:
        media.stdout.close()
```

## HTTP API

Use `Authorization: Bearer <engine-key>` on each request. The local browser uses its existing same-origin session. The default server listens on loopback. Remote clients on a separately configured trusted network can use `push`. Capture, direct URLs and OBS control require a local client. Keep the engine off the public Internet and protect remote traffic with TLS.

| Method and path | Result |
| --- | --- |
| `GET /v1/live` | Capabilities and the accessible active session. Each engine supports one stream at a time. |
| `POST /v1/live` | Create a session. Returns `id`, `events` and an `ingest` path for push sessions. |
| `POST /v1/live/{id}/ingest` | One continuous binary request. Chunked transfer is supported. The response reports `received_bytes` when the request ends. |
| `GET /v1/live/{id}/events?after=0` | Server-sent `state` events with partial text, completed results and preview metadata. |
| `GET /v1/live/{id}?after=0` | Poll the same state. |
| `GET /v1/live/{id}/preview/init` and `GET /v1/live/{id}/preview/{n}` | Fragmented MP4 initialization and media segments. |
| `POST /v1/live/{id}/chunks/{n}` | Tab capture only. Send successive WebM chunks from one MediaRecorder starting at 0. Wait for each acknowledgement. Limit 4 MiB per chunk. |
| `DELETE /v1/live/{id}` | Stop reception and release session history and preview data. |

### Example session

Post this JSON to `/v1/live` with `Content-Type: application/json`. Load a vision model first.

```json
{
  "source": "push",
  "seconds": 2,
  "preset": "realtime",
  "direct_audio": false,
  "denoise": "off",
  "prompt": "Describe the main action in one short sentence."
}
```

1. On one connection, subscribe to the returned `events` path. On another, send media bytes to `ingest`. Use `video/mp2t`, `video/x-flv`, `video/webm`, `video/x-matroska`, `video/mp4` or `application/octet-stream`. MP4 must be streamable. A second simultaneous publisher is rejected.
2. Render `partial` as a provisional line. Complete a line when it appears in `results`. Remember the highest completed `sequence` and reconnect with `?after=<sequence>`. The SSE event ID tracks state revisions. Check `earliest_result` for missed history.
3. Use `start_ms` and `end_ms` on the current stream timeline. A new `generation` restarts that timeline and resets visual memory. Fetch a fresh preview initialization segment. `first_ms` and `completion_ms` start when a complete analysis segment reaches the engine.
4. Direct playback retries network interruptions. A disconnected publisher may POST a fresh stream to the same ingest path. Reselect a tab if sharing ends. Keep a viewer or subscriber attached. The engine reclaims sessions after about 120 seconds without status reads, preview requests or event subscriptions.
5. Delete the session when finished.

Choose `source` from `push`, `pull`, `obs` or `capture`. Only `pull` takes a `url`. The optional `model` must match the loaded model. Set `seconds` to 1, 2 (default) or 4. Select `realtime` (default), `balanced` or `detail` for `preset`. Use `software: true` for CPU preview encoding. The optional `prompt` is limited to 512 characters. The API defaults to `direct_audio: false`. The page enables sound when the acoustic adapter is present. For noisy inputs choose `off`, `light` or `strong` for `denoise`. Older clients can send `transcribe` as an alias for `direct_audio`. Only direct acoustic features reach the model.

## Limits and privacy

Preview output is at most 1280 × 720 at 24 fps, in roughly half-second fragments. The engine retains 16 preview fragments and 48 completed results. At most eight visual segments enter a model request. Recent visuals and short excerpts carry over between groups. If inference falls behind, the engine favors the newest pending segment, reports skips and resets history on gaps. Platform latency, segment duration, transport and preview buffering all affect perceived delay.

Media decoding and segmentation can use temporary files. The engine releases them after processing. The browser excludes live recordings, URLs and commentary from saved chat history. The bridge prints commentary in its terminal. Avoid posting private media, credentials or answers in logs or issues.

## Tests

Run these from the checkout root. Use an idle vision server on port 18089 for the integration test. The test generates media locally with FFmpeg and requires libx264, libvpx and lavfi.

```powershell
node --test tests/video_stream.test.js tests/live_stream.test.js
python -B -X utf8 tests/live_integration.py --port 18089
```

Add `--obs` to test the RTMP receiver when loopback port 1935 is free. Add `--speech-sample .\voice.mp4` for a recording containing at least eight seconds of speech.
