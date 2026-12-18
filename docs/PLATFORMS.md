# Windows, Linux and macOS

[Project overview](../README.md) · [Direct audio](AUDIO.md) · [Video](VIDEO.md) · [Live streams](LIVE.md)

SEP-SPLASH has a CUDA inference server, a browser interface and Python clients. Choose where the model will run first. The server reads the weights, loads DFlash2 and runs the vision and audio encoders. A client can live on a different machine.

| System | Where the model runs | How to use it |
| --- | --- | --- |
| Windows x64 | Locally on NVIDIA CUDA or on another host | [Build on Windows](../README.md#1-build-on-windows), open chat or use the API |
| Linux x86-64 | Locally on NVIDIA CUDA or on another host | [Build on Linux](#build-on-linux), open chat or use the API |
| macOS on Apple silicon or Intel | On a connected Windows or Linux CUDA host | [Connect from a Mac](#connect-from-a-mac) with the browser, Python tools or an API client |

The native kernels target the **NVIDIA GeForce RTX 4090 D 48 GB** exclusively. The Mac client needs no CUDA toolkit or model files. Local Metal, MPS and CPU inference are outside this backend. NVIDIA lists [CUDA 10.2 as the final release for macOS](https://docs.nvidia.com/cuda/archive/10.2/cuda-toolkit-release-notes/).

## Build on Linux

Use an x86-64 environment with an NVIDIA driver, [CUDA Toolkit 13.5 Update 1](https://developer.nvidia.com/cuda-toolkit-archive), cuBLASLt, a CUDA-compatible C++20 compiler, Git, CMake 3.28 or newer, Ninja, Python 3.11+ and current stable Rust with Edition 2024 support. The Linux build uses the installed toolkit. This build checks for NVCC **13.5.79**. Keep the matching NVIDIA tools in the same toolkit directory.

The tested Ubuntu setup used GCC 13. On WSL2 use the CUDA driver exposed by the Windows host. Check `nvidia-smi` inside the distribution. Build in the Linux filesystem. Loading large memory-mapped model shards through a Windows drive mount can be much slower.

```bash
git clone https://github.com/linjian-ufo/SEP-SPLASH.git
cd SEP-SPLASH
# Adjust the toolkit path for your installation.
export CUDA_HOME=/usr/local/cuda-13.5
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvidia-smi
nvcc --version
python3 tools/build_linux.py --jobs 4
```

The SM89 validation suite checks the embedded machine code against reference calculations on the target GPU.

The build runs Rust tests, builds the CUDA library and checks GPU kernels before staging `dist/splash` and `dist/libsplash_cuda.so`. It preserves an existing `dist/models.json`. Use `--offline` with a populated Cargo cache, `--no-stage` to leave the runtime alone or `--no-gpu-tests` to build on a host without an available GPU. A build without GPU tests still needs the toolkit. Verify the runtime on the deployment GPU.

Keep the CUDA libraries visible to the dynamic linker when starting in a new terminal. If loading fails, check `ldd dist/libsplash_cuda.so`. The executable and native library must come from the same build.

### Configure and start

Edit `dist/models.json`. The [catalog example](../config/models.example.json) uses Windows paths. On Linux use absolute paths for the first shard, draft directory and projector, for example

```json
[
  {
    "key": "8",
    "id": "qwen4-local-8",
    "label": "Qwen4-35B-A3B",
    "model": "/srv/models/qwen4/model-00001-of-00002.gguf",
    "draft": "/srv/models/DFlash2",
    "vision": "/srv/models/qwen4/mmproj.gguf"
  }
]
```

Create the API key once. The following command creates a private file and preserves any existing key. Set `SPLASH_API_KEY_FILE` to use a different file in the server and CLI clients.

```bash
export SPLASH_API_KEY_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/SEP-SPLASH/api-key.txt"
python3 - <<'PY'
import os
from pathlib import Path
import secrets

p = Path(os.environ["SPLASH_API_KEY_FILE"])
p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
if not p.exists():
    with os.fdopen(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
        f.write(secrets.token_urlsafe(32))
PY
./dist/splash doctor
./dist/splash serve --model 8 --host 127.0.0.1 --port 8080 --no-browser --max-context 512K
```

Choose a smaller context if the model and its working memory do not fit. Visit [local chat](http://127.0.0.1:8080/) after the server reports ready. For video and direct audio, install the [media dependencies](AUDIO.md#install-on-the-gpu-host) on the server. Stop the server with Ctrl+C.

## Connect from a Mac

1. Run the engine on a Windows or Linux CUDA host you control. Leave the engine bound to `127.0.0.1`. Confirm chat works there and SSH access to that host is available.
2. Open Terminal on macOS. Replace `user@gpu-host` with your SSH destination and leave this connection open.

   ```bash
   ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8080:127.0.0.1:8080 user@gpu-host
   ```

3. Open [chat on the Mac](http://127.0.0.1:8080/). The page uses the server’s loopback session. Use the same port on both ends so that the browser Host and Origin checks pass. If 8080 is taken, choose another port on the server, in both places in the tunnel command and in the browser URL.
4. Choose **Live listening** for a microphone, a file or a shared tab. Grant access only to an intended source. Tab audio depends on the browser and OS. Use a current desktop Chromium browser for sharing. A browser with no Web Audio capture can still receive live results. Choose **External**, click **Start listening** and use the Python bridge on the client. For a video call or screen recording, use **Live** for the combined picture and soundtrack.
5. Close the SSH connection with Ctrl+C when finished. This closes the tunnel and leaves the remote engine running.

A forwarded browser can control the server as a local user, including changing models. Bind the client end to loopback and keep the computer private. Media you send is processed by the remote GPU host. A source URL is fetched by the host. Local file selection, microphone capture and screen sharing happen on the client.

### Use the Python clients

Install Python 3.11+ on the client and FFmpeg for local file or stream conversion. Clone the same repository on the client. The Python tools connect to loopback, including a forwarded port. They use a bearer key. Arrange a private copy of the server's key on a trusted client or point `SPLASH_API_KEY_FILE` to an existing one. Keep credentials out of command arguments and version control.

| Client | Default key file |
| --- | --- |
| Windows | `%APPDATA%\SEP-SPLASH\api-key.txt` |
| Linux | `$XDG_CONFIG_HOME/SEP-SPLASH/api-key.txt` or `~/.config/SEP-SPLASH/api-key.txt` |
| macOS | `~/Library/Application Support/SEP-SPLASH/api-key.txt` |

```bash
python3 tools/audio_bridge.py --input sample.m4a --print-results
python3 tools/video_timeline.py sample.mp4 --window 2 --continuous --pace --direct-audio
```

For an OpenAI-compatible client, use `http://127.0.0.1:8080/v1`, the same bearer key and a model ID returned by `GET /v1/models`. Model number `8` is an example from the catalog above. To check server access without printing the key, run this inside the client checkout.

```bash
python3 - <<'PY'
import http.client
import json
import sys
sys.path.insert(0, "tools")
from client_paths import key_file

conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=10)
headers = {"Authorization": "Bearer " + key_file().read_text("utf-8-sig").strip()}
conn.request("GET", "/v1/models", headers=headers)
response = conn.getresponse()
if response.status != 200:
    raise SystemExit(f"HTTP {response.status}")
print([m["id"] for m in json.load(response)["data"]])
conn.close()
PY
```

## Validation scope

The Windows and Linux x86-64 builds were exercised on one RTX 4090 D 48 GB. Linux testing used Ubuntu 24.04 under WSL2 with CUDA 13.5.79. The tests included a 512K configuration with profile 8, DFlash2, a WAV file, an audio-only MP4, streaming PCM, video and live commentary.

On Windows, Chromium handled a synthetic microphone, tab audio, WAV and an audio-only MP4. A WebKit build without capture support used **External** and the Python bridge to send the recording. Both browser engines returned the expected color.

The remote test used Windows OpenSSH to forward the browser and Python client to the Ubuntu server over loopback. Chromium received audio from an MP4 and a shared tab. WebKit received live results through the Python bridge. The test covered the connection used by the macOS instructions. No physical Mac or bare-metal Linux test was performed.
