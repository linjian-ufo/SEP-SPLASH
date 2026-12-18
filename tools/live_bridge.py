"""Feed a running Splash live session from RTMP(S), RTSP(S), or binary stdin.

The shared API credential is read only in this process. It is sent only in
HTTP headers to the loopback engine, never to FFmpeg or the media origin.
The source URL (if any) is an FFmpeg argument. For credentials, prefer
--stdin with your own authenticated source adapter.
"""
from __future__ import annotations
import argparse
from contextlib import suppress
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from client_paths import ffmpeg_path
from video_timeline import LocalVideo

ROOT = "/v1/live"


def adapter_command(source, ffmpeg):
    parts = urlsplit(source)
    if (parts.scheme not in ("rtmp", "rtmps", "rtsp", "rtsps") or not parts.hostname
            or parts.username is not None or parts.password is not None or parts.fragment
            or any(ord(c) <= 32 for c in source) or len(source) > 8192):
        raise ValueError("Enter an RTMP(S) or RTSP(S) playback URL without credentials. Use --stdin for protected sources.")
    cmd = [str(ffmpeg), "-nostdin", "-v", "error", "-hide_banner",
           "-protocol_whitelist", "rtmp,rtmps,rtsp,rtsps,tcp,tls,rtp",
           "-probesize", "1048576", "-analyzeduration", "800000"]
    if parts.scheme.startswith("rtsp"):
        # The RTSP demuxer takes -timeout. FFmpeg rejects the RTMP protocol option here.
        cmd.extend(["-rtsp_transport", "tcp", "-timeout", "12000000", "-f", "rtsp"])
    else:
        cmd.extend(["-rw_timeout", "12000000", "-f", "flv"])
    cmd += ["-i", source, "-map", "0:V:0", "-map", "0:a:0?", "-sn", "-dn", "-c:v", "copy",
            "-c:a", "aac", "-ac", "2", "-ar", "48000", "-b:a", "96k",
            "-muxdelay", "0", "-flush_packets", "1", "-f", "mpegts", "pipe:1"]
    return cmd


def adapter(source):
    ffmpeg = ffmpeg_path()
    cmd = adapter_command(source, ffmpeg)
    env = os.environ.copy()
    for name in ("SPLASH_API_KEY_FILE", "FFREPORT", "http_proxy", "https_proxy", "ALL_PROXY"):
        env.pop(name, None)
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, env=env,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def transmit(api, path, fd, closed, errors):
    conn = http.client.HTTPConnection("127.0.0.1", api.port, timeout=20)
    try:
        # Explicit chunking forwards every read immediately, including WebM
        # headers shorter than the default http.client block size.
        conn.putrequest("POST", path + "/ingest")
        for name, value in api._auth.items():
            conn.putheader(name, value)
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        total = 0
        while not closed.is_set():
            data = os.read(fd, 65536)
            if not data:
                break
            total += len(data)
            conn.send(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        if closed.is_set():
            return
        conn.send(b"0\r\n\r\n")
        reply = conn.getresponse()
        if reply.status != 200 or not total or json.loads(reply.read())["received_bytes"] != total:
            raise RuntimeError("Incomplete transfer")
    except (KeyError, ValueError, RuntimeError, OSError, http.client.HTTPException):
        if not closed.is_set():
            errors.append("Stream interrupted. Check the input and the receiver.")
    finally:
        conn.close()


def run(args):
    api = LocalVideo(args.port, timeout=8)
    proc = None
    stop = threading.Event()
    failures = []
    path = None
    worker = None
    if not args.stdin and not args.source:
        print("Use a trusted source. The URL will be visible in the local FFmpeg command line.", file=sys.stderr)
        args.source = input("RTMP(S) / RTSP(S) playback URL > ").strip()
    if args.session:
        if not re.fullmatch("[0-9a-f]{32}", args.session):
            raise ValueError("Invalid live session ID")
        path = ROOT + "/" + args.session
        active = api.request("GET", path)[0]
        if active["source"] != "push" or active["state"] not in ("waiting", "reconnecting"):
            raise ValueError("Choose an HTTP push session that is waiting for a publisher.")
    try:
        if args.stdin:
            fd = sys.stdin.fileno()
            if os.name == "nt":
                import msvcrt
                msvcrt.setmode(fd, os.O_BINARY)
        else:
            proc = adapter(args.source)
            fd = proc.stdout.fileno()
        if path is None:
            active = api.request("POST", ROOT, {"source": "push", "seconds": args.seconds,
                "preset": args.preset, "direct_audio": bool(args.direct_audio or args.speech), "denoise": args.denoise})[0]
            path = ROOT + "/" + active["id"]
        print(f"Connected to {path}. Click Live in the web interface to preview. Press Ctrl+C to stop the bridge.", file=sys.stderr, flush=True)
        cursor = active.get("received", 0)
        worker = threading.Thread(target=transmit, args=(api, path, fd, stop, failures), daemon=True)
        worker.start()
        last, eof, began = "", None, time.monotonic()
        while True:
            state = api.request("GET", path + f"?after={cursor}")[0]
            for row in state["results"]:
                cursor = row["sequence"]
                print(f"[{row['start_ms']/1000:.1f}–{row['end_ms']/1000:.1f}s] {row['text']}", flush=True)
            notice = state["warning"] or state["notice"]
            if notice and notice != last:
                print(notice, file=sys.stderr, flush=True)
            last = notice
            if not worker.is_alive():
                if failures:
                    raise RuntimeError(failures[0])
                eof = eof or time.monotonic()
                if state["state"] == "waiting" and not state["processing"] and (
                        state["completed"] + state["skipped"] >= state["received"]):
                    if state["received"] <= active.get("received", 0):
                        raise RuntimeError("No segments received. Check the codec and stream duration.")
                    break
                if time.monotonic() - eof > 90:
                    raise RuntimeError("Timed out waiting for the final segment.")
            elif not state["received"] and time.monotonic()-began > 35:
                raise RuntimeError("Bridge stopped after a timeout waiting for video.")
            time.sleep(0.2)
    finally:
        stop.set()
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        if worker is not None:
            worker.join(timeout=1)
        if not args.session and path:
            with suppress(Exception):
                api.request("DELETE", path)


def main():
    p = argparse.ArgumentParser(description="Forward live video to a local Splash engine")
    p.add_argument("--session", help="Existing HTTP push session ID. Omit to create a temporary session.")
    p.add_argument("--port", type=int, default=8080)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--source", help="Trusted RTMP(S) or RTSP(S) playback URL")
    choice.add_argument("--stdin", action="store_true", help="Read MPEG-TS, WebM or FLV from stdin")
    p.add_argument("--direct-audio", action="store_true", help="Send sound to the model as acoustic features.")
    p.add_argument("--denoise", choices=("off", "light", "strong"), default="off",
                   help="Filter speech while preserving the original sound for acoustic events.")
    p.add_argument("--speech", metavar="LANG", help="Compatibility alias for --direct-audio. LANG is ignored.")
    p.add_argument("--seconds", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--preset", choices=("realtime", "balanced", "detail"), default="realtime")
    args = p.parse_args()
    if not 1 <= args.port <= 65535:
        p.error("port must be between 1 and 65535")
    try:
        run(args)
    except KeyboardInterrupt:
        print("Bridge stopped.", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException, EOFError) as exc:
        msg = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else "Check the local service, port and media source."
        print(msg, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
