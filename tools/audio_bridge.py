"""Push live audio to a loopback Splash session. Python standard library only.

Use --input FILE for paced file playback, --input - for an existing raw mono
16 kHz PCM16LE pipe, or --source for a trusted media stream without credentials.
The key is read only by this process. No transcript is involved.
"""
import argparse
import base64
import contextlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit

from client_paths import ffmpeg_path, key_file

ENDPOINT = "/v1/audio/live"


def loopback(base):
    u = urlsplit(base)
    if (u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost")
            or u.path not in ("", "/") or u.query or u.fragment
            or u.username is not None or u.password is not None):
        raise ValueError("Use a loopback Splash base, e.g. http://127.0.0.1:8080")
    return u.port or 80


class Client:
    def __init__(self, base):
        self.port = loopback(base)
        self._auth = "Bearer " + key_file().read_text("utf-8-sig").strip()
        self.cursor = 0

    def request(self, method, path, data=None):
        h = {"Authorization": self._auth}
        if isinstance(data, bytes):
            h["Content-Type"] = "audio/pcm"
        elif data is not None:
            data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            h["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request(method, path, body=data, headers=h)
            response = conn.getresponse()
            payload = json.loads(response.read())
            if response.status != 200:
                reason = payload.get("error", {}).get("message", "Direct audio unavailable")
                raise RuntimeError(f"HTTP {response.status} {reason}")
            return payload
        finally:
            conn.close()

    def poll(self, path, show):
        state = self.request("GET", f"{path}?after={self.cursor}")
        for evt in state["events"]:
            self.cursor = evt["id"]
            if evt["type"] == "error":
                raise RuntimeError(evt["message"])
            if show and evt["type"] == "result":
                print(f'{evt["end_ms"]/1000:7.2f}s  {evt["text"]}', flush=True)
        return state["state"] == "closed"


def command(args):
    ffmpeg = str(ffmpeg_path())
    cmd = [ffmpeg, "-loglevel", "error", "-nostdin", "-threads", "2"]
    if args.source is not None:
        u = urlsplit(args.source)
        if (u.scheme not in ("http", "https", "rtmp", "rtmps", "rtsp", "rtsps")
                or not u.hostname or u.username is not None or u.password is not None
                or u.query or u.fragment or any(ord(c) <= 32 for c in args.source)):
            raise ValueError("Use trusted, unsigned stream URLs. Pipe private sources as PCM.")
        cmd += ["-protocol_whitelist", "http,https,tcp,tls,rtmp,rtmps,rtsp,rtsps,udp,rtp,crypto",
                "-rw_timeout", "15000000", "-i", args.source]
    else:
        path = Path(args.input).resolve(strict=True)
        if not path.is_file():
            raise ValueError("A media file is required")
        cmd += ["-re", "-protocol_whitelist", "file,pipe", "-i", str(path)]
    return cmd + ["-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]


def media_env():
    return {k: v for k, v in os.environ.items()
            if k.upper() not in {"FFREPORT", "SPLASH_API_KEY", "SPLASH_API_KEY_FILE"}}


@contextlib.contextmanager
def source(args):
    if args.input == "-":
        if os.name == "nt":
            import msvcrt
            msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
        yield sys.stdin.buffer
        return
    env = media_env()
    process = subprocess.Popen(command(args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, env=env,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        yield process.stdout
        if process.wait(timeout=5):
            raise RuntimeError("Unable to decode audio from the selected source")
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def speaker_options(args):
    if not args.reference and not args.speaker_first:
        return {}
    if args.session:
        raise ValueError("Select the speaker in the browser when reusing a session")
    if args.denoise != "off":
        raise ValueError("Use speaker focus without denoising")
    if args.speaker_first:
        return {"speaker": "first"}
    # Read a local file only. Decode just the first 3 s, never copy the
    # source path to the service, and retain no sample on disk.
    ref = argparse.Namespace(input=args.reference, source=None)
    cmd = [arg for arg in command(ref) if arg != "-re"]
    cmd[-1:-1] = ["-t", "3"]
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, timeout=15, env=media_env(),
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise ValueError("Speaker sample timed out") from None
    if proc.returncode or len(proc.stdout) != 96000:
        raise ValueError("Supply at least three seconds of clear solo speech")
    return {"speaker": "reference", "reference_pcm16": base64.b64encode(proc.stdout).decode("ascii")}


def run(args):
    speaker = speaker_options(args)
    client = Client(args.base)
    if args.session is not None:
        if not re.fullmatch(r"[0-9a-f]{32}", args.session):
            raise ValueError("Invalid session id")
        path = ENDPOINT + "/" + args.session
        state = client.request("GET", path)
        if state["state"] != "listening" or state["next_seq"]:
            raise ValueError("Select an unused audio session")
    else:
        info = client.request("POST", ENDPOINT, {
            **speaker, "prompt": args.prompt, "interval_ms": args.interval_ms,
            "anticipate": args.anticipate, "window_ms": args.window_ms, "denoise": args.denoise,
        })
        path = ENDPOINT + "/" + info["id"]
    closed = False
    show = not args.session or args.print_results
    try:
        with source(args) as fd:
            seq = 0
            while block := fd.read(3200):
                if len(block) % 2:
                    raise ValueError("Incomplete PCM16 sample")
                ack = client.request("POST", f"{path}/chunks/{seq}", block)
                seq += 1
                if ack["next_seq"] != seq:
                    raise RuntimeError("Out-of-order acknowledgement")
                if seq % 3 == 0 and client.poll(path, show):
                    closed = True
                    return
        if not seq:
            raise ValueError("The source supplied no audio")
        client.request("POST", path + "/finish", {})
        limit = time.monotonic() + 125
        while time.monotonic() < limit:
            if client.poll(path, show):
                closed = True
                return
            time.sleep(.07)
        raise TimeoutError("The audio session did not finish")
    finally:
        if not closed:
            with contextlib.suppress(Exception):
                client.request("DELETE", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--session", help="Use an unused session opened in the Listen panel")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--input", help="Audio/video file, or - for real-time s16le stdin")
    choice.add_argument("--source", help="Trusted public live stream (visible to local processes)")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--interval-ms", type=int, default=800)
    parser.add_argument("--window-ms", type=int, default=8000)
    parser.add_argument("--denoise", choices=("off", "light", "strong"), default="off")
    focus = parser.add_mutually_exclusive_group()
    focus.add_argument("--speaker-first", action="store_true", help="Focus on the voice heard alone in the first 3 s")
    focus.add_argument("--reference", metavar="FILE", help="Focus on this speaker using the first 3 s of an authorized local sample")
    parser.add_argument("--anticipate", action="store_true", help="Prepare on short pauses and verify against actual sound")
    parser.add_argument("--print-results", action="store_true")
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException, subprocess.SubprocessError) as exc:
        print(f"Audio bridge error: {exc}", file=sys.stderr)
        raise SystemExit(1)
