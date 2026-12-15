"""Local, timestamped video Q&A. Upload once, seek the original in windows.

Example: python tools/video_timeline.py demo.mp4 --window 2 --pace --speech zh
No service is started, no model is switched and no files are sent off-machine.
"""
from __future__ import annotations
import argparse
import http.client
import json
import os
import sys
import time
from pathlib import Path


class LocalVideo:
    def __init__(self, port: int, timeout: float = 600):
        self.port = port
        self.timeout = timeout
        override = os.environ.get("SPLASH_API_KEY_FILE")
        key = Path(override) if override else Path(os.environ["APPDATA"]) / "SEP-SPLASH" / "api-key.txt"
        self._auth = {"Authorization": "Bearer " + key.read_text("utf-8-sig").strip()}

    def request(self, method, route, data=None, *, on_text=None, expected=200):
        # Deliberately use the loopback socket without a proxy or redirect.
        if not route.startswith("/") or route.startswith("//"):
            raise ValueError("A local API route is required")
        headers = dict(self._auth)
        if isinstance(data, Path):
            payload = data.open("rb")
            headers.update({"Content-Length": str(data.stat().st_size),
                            "Content-Type": "application/octet-stream"})
        elif data is not None:
            payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        else:
            payload = None
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            conn.request(method, route, body=payload, headers=headers)
            reply = conn.getresponse()
            if reply.status != expected:
                raise RuntimeError(f"HTTP {reply.status} " + reply.read(384).decode("utf-8", "replace"))
            report = json.loads(reply.getheader("X-Splash-Video") or "{}")
            if on_text is None:
                return json.loads(reply.read()), report
            answer = []
            for line in reply:
                if not line.startswith(b"data: "):
                    continue
                part = line[6:].strip()
                if part == b"[DONE]":
                    return "".join(answer), report
                event = json.loads(part)
                if "error" in event:
                    raise RuntimeError(event["error"].get("message", "Inference failed"))
                for choice in event.get("choices", []):
                    text = choice.get("delta", {}).get("content")
                    if text:
                        answer.append(text)
                        on_text(text)
            raise RuntimeError("Premature end of stream")
        finally:
            conn.close()
            if isinstance(data, Path):
                payload.close()

    def upload(self, path):
        return self.request("POST", "/v1/videos", Path(path))[0]

    def remove(self, video):
        self.request("DELETE", "/v1/videos/" + video["id"])

    def chat(self, parts, options, max_tokens=120, on_text=None):
        body = {"messages": [{"role": "user", "content": parts}], "stream": on_text is not None,
                "enable_thinking": False, "temperature": 0, "max_tokens": max_tokens,
                "video_options": options}
        result, report = self.request("POST", "/v1/chat/completions", body, on_text=on_text)
        if on_text is None:
            result = result["choices"][0]["message"]["content"]
        return result, report


def timeline():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--window", type=float, default=2.0, help="Seconds per segment. Use 0 for one whole clip.")
    p.add_argument("--pace", action="store_true", help="Simulate the time a live source needs to collect each window.")
    p.add_argument("--speech", metavar="LANG", help="Offline ASR language, such as zh, en or auto.")
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--preset", choices=["realtime", "balanced", "detail"], default="realtime")
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--question", help="Optional custom prompt for each window.")
    args = p.parse_args()
    if not ((args.window == 0 or 0.25 <= args.window <= 7200) and 0.01 <= args.fps <= 60 and 1 <= args.port <= 65535 and args.tokens > 0):
        p.error("Invalid window, frame rate, token limit or local port")
    api = LocalVideo(args.port)
    started = time.monotonic()
    video = api.upload(args.path)
    try:
        length = float(video["info"]["seconds"])
        now = time.monotonic()
        print(f"Duration {length:.2f} s · upload and probe {(now-started)*1000:.0f} ms")
        question = args.question or (
            "Use two short lines. Describe visible changes on the first line. Summarize audible speech on the second. Say when speech is unclear and do not fill in missing words."
            if args.speech and video["info"]["audio"] else
            "Describe the main scene and any visible changes in one short sentence."
        )
        start = 0.
        while start < length:
            end = min(start + (args.window or length), length)
            if length - end < 0.12:
                end = length
            if args.pace:
                remaining = now + end - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
            first = None

            def emit(text):
                nonlocal first
                if first is None:
                    first = time.monotonic()
                print(text, end="", flush=True)

            print(f"\n[{start:.2f}–{end:.2f}s] ", end="", flush=True)
            options = {"preset": args.preset, "fps": args.fps, "start_seconds": start, "end_seconds": end,
                       "transcribe": bool(args.speech), "language": args.speech or "auto"}
            before = time.monotonic()
            _, report = api.chat([{"type": "video_url", "video_url": {"url": video["url"]}},
                                  {"type": "text", "text": question}], options, args.tokens, emit)
            done = time.monotonic()
            c = report["clips"][0]
            first_ms = f"{(first-before)*1000:.0f}" if first else "—"
            lag = f" · playback lag {(done-now-end):.2f} s" if args.pace else ""
            print(f"\n{c['decoder']} · {c['sampled_frames']} frames · first text {first_ms} ms · completed in {(done-before)*1000:.0f} ms{lag}")
            start = end
    finally:
        api.remove(video)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    timeline()
