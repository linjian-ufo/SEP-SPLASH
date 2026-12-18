# Commentary latency on an RTX 4090 D 48 GB

[SEP-SPLASH](../README.md) · [Live stream setup](LIVE.md) · [Recorded video](VIDEO.md)

## Live video with direct audio

The [live integration test](../tests/live_integration.py) sent H.264 video and AAC audio through the authenticated push endpoint. The local fixture paired a moving FFmpeg test pattern with a synthetic English voice. FFmpeg sent 24 frames per second at 768 pixels wide. The engine processed the soundtrack as acoustic features. No speech transcript was produced.

| GPU host | Input | First text | Complete line | Generated text (tok/s) |
| --- | --- | ---: | ---: | ---: |
| Windows x64 | MPEG-TS | 420.0 ms | 516.0 ms | 474.5 |
| Windows x64 | FLV | 393.5 ms | 498.0 ms | 500.0 |
| Ubuntu 24.04 on WSL2 | MPEG-TS | 390.5 ms | 480.5 ms | 535.0 |
| Ubuntu 24.04 on WSL2 | FLV | 405.0 ms | 501.0 ms | 483.4 |

Each row is the median of four two-second windows on one RTX 4090 D 48 GB with profile 8, DFlash2 and a 524,288-token context limit. The model was loaded before the stream started. NVDEC and CUDA scaling were active. Timing starts at the arrival of each complete window and excludes capture, transport and playback buffering. These brief functional tests ran alongside build activity and do not establish an operating system speed ranking. Other sources and prompts will give different results.

To test a local recording with at least eight seconds of speech, use an idle server with vision and [the audio adapter](AUDIO.md#install-on-the-gpu-host). The test also exercises a separate silent WebM input, reconnects, authentication and teardown.

```bash
python -X utf8 tests/live_integration.py --port 8080 --speech-sample sample.mp4
```

> **Earlier Windows measurements.** The tables below cover the original video pipeline. Speech-enabled runs used local transcription. The current release uses [direct audio](AUDIO.md) and has [separate listening measurements](AUDIO.md#measured-listening-results). Running the current tools exercises the new path.

## Live inputs

The English build completed a line in a median **1.29 seconds** after a full two-second RTMP segment arrived. A viewer also waits for the segment to fill and for the stream to reach the engine. See [startup timing](#startup-and-live-delay) for a measurement that includes those steps on loopback.

These tests used Windows x64, a single RTX 4090 D 48 GB, Qwen4-35B-A3B AD-IQ4_XS, DFlash2, a 524,288-token context limit and the low-latency preset. Each row shows the median of four results collected by the [integration test](../tests/live_integration.py). Both time columns start when the complete segment enters the analysis queue. Text throughput measures generated tokens per second. The model was already loaded.

| Source | Window | Local speech | First text (ms) | Complete (ms) | Text (tok/s) |
| --- | ---: | --- | ---: | ---: | ---: |
| MPEG-TS over HTTP | 2 s | On | 1,130.5 | 1,359.5 | 364.9 |
| FLV over HTTP | 2 s | On | 1,134.5 | 1,314.0 | 342.2 |
| WebM capture chunks | 1 s | Off | 367.0 | 445.5 | 430.4 |
| Local RTMP receiver | 2 s | On | 1,117.5 | 1,288.5 | 373.8 |

A second run after a clean build used the same inputs and settings. Each row covers four more results.

| Repeat run | First text (ms) | Complete (ms) | Text (tok/s) |
| --- | ---: | ---: | ---: |
| MPEG-TS over HTTP | 1,227.0 | 1,365.0 | 334.6 |
| FLV over HTTP | 1,191.0 | 1,339.5 | 339.7 |
| WebM capture chunks | 372.5 | 460.5 | 404.1 |
| Local RTMP receiver | 1,115.0 | 1,315.5 | 344.5 |

FFmpeg sent local footage at 24 fps and 768 pixels wide. The speech runs used H.264 and AAC with local Whisper set to Chinese. The WebM test used a generated VP8 test pattern, no audio and CPU preview encoding. Different source content and speech settings affect these numbers. All streams stayed on loopback. A public platform can introduce substantially more delay.

With an idle vision server on port 18089, FFmpeg available and TCP port 1935 free, run the following command from the repository root. Supply at least eight seconds of clear speech and adjust the language to match the recording. Omit the two speech options to generate all inputs locally.

```powershell
python -B -X utf8 tests/live_integration.py --port 18089 --obs --speech-sample .\voice.mp4
```

## Startup and live delay

These additional measurements used the original Chinese build and short Chinese prompts. FFmpeg paced an 11.7-second recording at its original speed and sent 960-pixel-wide MPEG-TS video at 24 fps via HTTP push. Each setting ran once. The two-second runs included speech. The one-second runs used video alone.

- **First line** measures the wait from starting the publisher to receiving the first complete answer over server-sent events.
- **After source end** measures when the client received each answer relative to the segment's scheduled end on the publisher timeline. It includes pipeline startup, buffering, analysis and event delivery.
- **Analysis** starts when the complete segment enters the analysis queue. Both median columns exclude the last partial window, leaving five or eleven full segments per row. Counts include the final partial segment.

| Profile | Window | Speech | First line (s) | Median after source end (ms) | Median analysis (ms) | Completed / skipped |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| AD-IQ4_XS | 2 s | On | 4.222 | 1,820 | 1,202 | 6 / 0 |
| AD-IQ4_XS | 1 s | Off | 2.546 | 1,191 | 458 | 12 / 0 |
| Q8_0 | 2 s | On | 4.469 | 1,889 | 1,291 | 6 / 0 |
| Q8_0 | 1 s | Off | 2.628 | 1,229 | 492 | 12 / 0 |

These short runs do not establish a sustained frame rate. The engine prioritizes the latest segment if analysis falls behind. Monitor `skipped` in the event stream when testing a longer feed.

## Recorded playback

For files already uploaded, continuous mode could decode frames and transcribe speech **during playback**. These measurements start at each scheduled segment end and include any backlog. Work completed while the recording was playing overlaps that interval and reduces the remaining wait. A live source cannot provide future frames in advance.

The original Chinese build processed the same recording in both modes with NVDEC, reasoning off, temperature zero and a 96-token answer limit. Each setting used three passes of six windows each. The independent mode analyzed one window at a time. Continuous mode prepared media, kept recent context and streamed the answer. The table compares median time to **complete** the answer for all 18 windows per mode.

| Profile | Quality | Speech | Independent (ms) | Continuous (ms) | Wait reduced by | Text tok/s (independent → continuous) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| AD-IQ4_XS | Low latency | On | 1,139.2 | 175.0 | 84.6% | 297.3 → 382.2 |
| AD-IQ4_XS | Low latency | Off | 466.4 | 200.3 | 57.1% | 276.6 → 277.6 |
| AD-IQ4_XS | Balanced | On | 1,988.7 | 395.9 | 80.1% | 324.0 → 355.1 |
| AD-IQ4_XS | Balanced | Off | 594.0 | 344.6 | 42.0% | 316.4 → 312.3 |
| Q8_0 | Low latency | On | 1,142.2 | 217.1 | 81.0% | 250.8 → 310.0 |
| Q8_0 | Low latency | Off | 513.4 | 232.7 | 54.7% | 212.8 → 254.0 |
| Q8_0 | Balanced | On | 2,018.8 | 420.8 | 79.2% | 260.0 → 304.8 |
| Q8_0 | Balanced | Off | 629.6 | 371.9 | 40.9% | 237.3 → 253.1 |

Shorter waits can coincide with slower text generation because media preparation overlaps playback. Prompt language, answer length, motion, speech and background GPU load all affect the result. The English tools use English prompts, so expect different numbers.

Run the [comparison](../tools/benchmark_commentary.py) on an idle server with your own clip. Add `--direct-audio` to include sound or `--preset balanced` to change the quality.

```powershell
python -X utf8 tools/benchmark_commentary.py .\sample.mp4 --repeat 3
```

For a separate check of temporal order, [the continuity test](../tests/video_continuity.py) creates two color sequences with identical final frames and reverses the earlier colors. It checks whether the model distinguishes them, then verifies cache reuse and request validation. It tests one specific kind of temporal recall.
