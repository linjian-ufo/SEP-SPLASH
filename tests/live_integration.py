"""Opt-in live HTTP/OBS integration checks for an idle loopback server.
Run with --port 18089 and a loaded vision model. No public network required.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import http.client
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess as sp
import sys
import time

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tools"))
from client_paths import ffmpeg_path
from video_timeline import LocalVideo
from live_bridge import adapter_command


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def raw(api, method, path, body=b"", mime="application/octet-stream", auth=True, headers=None):
    fields = {"Content-Type": mime, **(api._auth if auth else {}), **(headers or {})}
    with closing(http.client.HTTPConnection("127.0.0.1", api.port, timeout=30)) as c:
        c.request(method, path, body, fields, encode_chunked=hasattr(body, "read"))
        r = c.getresponse()
        return r.status, r.read()


def status(api, path):
    return api.request("GET", path)[0]


@contextmanager
def session(api, **config):
    s = api.request("POST", "/v1/live", config)[0]
    path = "/v1/live/" + s["id"]
    try:
        check(s["source"] == config["source"] and not s["transcribe"] and s["direct_audio"] == config.get("direct_audio", False), "session flags")
        check(status(api, "/v1/live")["active"]["id"] == s["id"], "discovery")
        check(raw(api, "GET", path, auth=False)[0] == 401, "missing auth")
        check(raw(api, "GET", path + "/events", auth=False)[0] == 401, "SSE missing auth")
        check(raw(api, "GET", path, headers={"Origin": "https://invalid.example"})[0] == 403, "cross origin")
        check(raw(api, "GET", path + "/preview/1", auth=False)[0] == 401, "preview missing auth")
        api.request("POST", "/v1/live", {"source": "push"}, expected=409)
        api.request("POST", "/v1/memory/release", {}, expected=409)
        yield path
    finally:
        check(api.request("DELETE", path)[0]["ended"], "termination")
        check(status(api, "/v1/live")["active"] is None, "session still live")
        check(raw(api, "GET", path)[0] in (404, 410), "expired session")
        for _ in range(125):
            state = status(api, "/v1/stats")
            if not (state["video_jobs"]["active"] or state["queue"]["waiting"] or state["queue"]["running"]):
                break
            time.sleep(0.04)
        else:
            raise AssertionError("model/decoder not idle after stop")


def command(args, kind, length, sample=None, sound=False, out="pipe:1"):
    cmd = [str(args.ffmpeg), "-nostdin", "-v", "error", "-threads", "3", "-filter_threads", "2", "-re"]
    if sample:
        cmd.extend(["-i", str(sample)])
    else:
        cmd.extend(["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24"])
    cmd.extend(["-t", str(length), "-vf", "fps=24,scale=768:-2", "-pix_fmt", "yuv420p"])
    if kind == "webm":
        cmd.extend(["-c:v", "libvpx", "-threads", "4", "-deadline", "realtime", "-cpu-used", "6",
                    "-g", "24", "-b:v", "900k", "-cluster_time_limit", "250"])
    else:
        cmd.extend(["-c:v", "libx264", "-threads", "4", "-g", "24", "-preset", "ultrafast", "-tune", "zerolatency"])
    cmd.extend(["-c:a", "aac", "-b:a", "96k"] if sound else ["-an"])
    return cmd + ["-flush_packets", "1", "-f", kind, out]


def supply(api, path, cmd, split=False):
    with sp.Popen(cmd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.DEVNULL,
                  creationflags=getattr(sp, "CREATE_NO_WINDOW", 0)) as proc:
        try:
            if split:
                n = 0
                while data := proc.stdout.read(32768):
                    code, response = raw(api, "POST", f"{path}/chunks/{n}", data, "video/webm")
                    check(code == 200 and json.loads(response)["next"] == n + 1, "WebM chunk")
                    n += 1
            else:
                code, response = raw(api, "POST", path + "/ingest", proc.stdout)
                check(code == 200 and json.loads(response)["received_bytes"] > 1024, "ingest")
            check(proc.wait(timeout=4) == 0, "source failed")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def receive(api, path, count, after=0, seconds=40):
    begin = time.monotonic()
    rows = []
    with closing(http.client.HTTPConnection("127.0.0.1", api.port, timeout=15)) as c:
        c.request("GET", f"{path}/events?after={after}", headers=api._auth)
        stream = c.getresponse()
        check(stream.status == 200 and stream.getheader("Content-Type").startswith("text/event-stream"), "SSE header")
        checked = False
        for line in stream:
            if time.monotonic() - begin > seconds:
                break
            if not line.startswith(b"data: "):
                continue
            s = json.loads(line[6:])
            check(s["state"] != "error", "input failed")
            if s["preview"]["last"] and not checked:
                codec = s["preview"]["codecs"]
                check("avc1." in codec and s["preview"]["part_ms"] == 500, "preview type")
                for n, label in [("init", b"ftyp"), (s["preview"]["last"], b"moof")]:
                    code, data = raw(api, "GET", path + "/preview/" + str(n))
                    check(code == 200 and data[4:8] == label, "invalid fMP4 preview")
                checked = True
            for row in s["results"]:
                check(row["sequence"] > after and row["text"].strip(), "duplicate or empty commentary")
                check(row["first_ms"] <= row["completion_ms"] and row["frames"] > 0, "timing or frame count")
                check(row["end_ms"] > row["start_ms"] and row["tokens_per_second"] > 0, "time or throughput")
                check(row["history"] < 8, "unbounded history")
                after = row["sequence"]
                rows.append(row)
            if len(rows) >= count:
                break
    check(len(rows) >= count and checked, "expected more replies")
    return rows


def show(label, rows):
    def median(name):
        return round(statistics.median(x[name] for x in rows), 1)
    print(label, "segments", len(rows), "first ms", median("first_ms"), "finish ms", median("completion_ms"),
          "tok/s", median("tokens_per_second"), "decoder", rows[0]["decoder"], flush=True)


def bridge_options(ffmpeg):
    for scheme in ("rtsp", "rtsps", "rtmp", "rtmps"):
        cmd = adapter_command(scheme + "://127.0.0.1/demo", ffmpeg)
        if scheme.startswith("rtsp"):
            check("-timeout" in cmd and "-rw_timeout" not in cmd and "-rtsp_transport" in cmd, "RTSP options")
        else:
            check("-rw_timeout" in cmd and "-timeout" not in cmd and "-rtsp_transport" not in cmd, "RTMP options")
    for source in ("file:///no", "rtsp://user:password@example.test/live", "rtmp://host/\noption"):
        try:
            adapter_command(source, ffmpeg)
        except ValueError:
            continue
        raise AssertionError("invalid bridge source accepted")


def run(args):
    bridge_options(args.ffmpeg)
    api = LocalVideo(args.port, timeout=30)
    stats = status(api, "/v1/stats")
    check(not stats.get("live_active") and not stats["queue"]["running"] and not stats["queue"]["waiting"], "server busy")
    check(status(api, "/v1/models")["data"][0]["video"]["live"], "live video unavailable")
    check(status(api, "/v1/live")["active"] is None, "stream already active")
    api.chat([{"type": "text", "text": "Respond only OK."}], {}, max_tokens=8)
    for wrong in [{"source": "pull", "url": "file:///video"}, {"source": "push", "seconds": 5},
                  {"source": "pull", "url": "http://127.0.0.1:1/"}, {"source": "capture", "seconds": 0},
                  {"source": "unknown"}, {"source": "push", "unexpected": "x"}]:
        api.request("POST", "/v1/live", wrong, expected=400)
    with ThreadPoolExecutor(max_workers=2) as pool:
        voice = bool(args.speech_sample)
        with session(api, source="push", seconds=2, direct_audio=voice, language=args.speech_language) as path:
            check(raw(api, "POST", path + "/ingest", b"invalid", "text/plain")[0] == 415, "wrong MIME")
            check(raw(api, "POST", path + "/ingest", b"data", auth=False)[0] == 401, "unauthorized push")
            n = 0
            for generation, kind in enumerate(("mpegts", "flv"), 1):
                future = pool.submit(supply, api, path, command(args, kind, 8, args.speech_sample, voice))
                rows = receive(api, path, 4, n)
                future.result(timeout=10)
                check(all(x["generation"] == generation for x in rows), "incorrect connection generation")
                check(rows[0]["history"] == 0 and rows[1]["reused_tokens"] > 0, "boundary or KV reuse")
                if voice:
                    check(all(r["asr"] == "disabled" and "transcript" not in r for r in rows), "no transcript")
                    check(any(r["audio"] == "direct" and r["direct"] for r in rows), "expected direct audio")
                check(not status(api, path)["skipped"], "unexpected dropped windows")
                n = rows[-1]["sequence"]
                check(not status(api, path + f"?after={n}")["results"], "result cursor")
                show(kind, rows)
        with session(api, source="capture", seconds=1, software=True) as path:
            check(raw(api, "POST", path + "/chunks/1", b"abc")[0] == 409, "chunk ordering")
            future = pool.submit(supply, api, path, command(args, "webm", 6.5), True)
            rows = receive(api, path, 4)
            future.result(timeout=12)
            check(status(api, path)["preview"]["encoder"] == "libx264", "CPU fallback")
            show("WebM", rows)
        if args.obs:
            with socket.socket() as check_port:
                check_port.bind(("127.0.0.1", 1935))
            with session(api, source="obs", seconds=2, direct_audio=voice, language=args.speech_language) as path:
                time.sleep(0.7)
                cmd = command(args, "flv", 8, args.speech_sample, voice, "rtmp://127.0.0.1:1935/live/splash")
                future = pool.submit(sp.run, cmd, check=True, timeout=24, creationflags=getattr(sp, "CREATE_NO_WINDOW", 0))
                rows = receive(api, path, 4)
                future.result(timeout=10)
                show("RTMP", rows)
            time.sleep(0.3)
            with socket.socket() as closed:
                check(closed.connect_ex(("127.0.0.1", 1935)) != 0, "RTMP port still accepting")
    check(not status(api, "/v1/stats")["live_active"], "cleanup")
    print("Live session, stream, reconnect, permissions, media, and cleanup checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--ffmpeg", type=Path, help="Full path to FFmpeg")
    parser.add_argument("--speech-sample", type=Path, help="Local clip with at least eight seconds of speech")
    parser.add_argument("--speech-language", default="auto", help="Language of the sample, e.g. en or zh")
    parser.add_argument("--obs", action="store_true", help="Also test temporary loopback RTMP port 1935")
    options = parser.parse_args()
    if not 1 <= options.port <= 65535:
        parser.error("Provide a valid local port")
    if options.ffmpeg is None:
        options.ffmpeg = ffmpeg_path()
    if not options.ffmpeg.is_file():
        parser.error("Provide --ffmpeg or add FFmpeg to PATH")
    run(options)
