"""Run a repeatable local video benchmark on the selected model.

No model switching, remote requests, media logging, or stored transcripts.
Example: python -X utf8 tools/benchmark_video.py demo.mp4 --direct-audio
"""
from __future__ import annotations

import argparse
import csv
import secrets
import sys
import time
from pathlib import Path
from statistics import median

from video_timeline import LocalVideo


def idle(api):
    for _ in range(50):
        data, _ = api.request("GET", "/v1/stats")
        q = data["queue"]
        if not (q["running"] or q["waiting"] or any(data["video_jobs"].values())):
            return data
        time.sleep(0.1)
    raise RuntimeError("The server is busy. Wait for other requests to finish.")


def run(args):
    api = LocalVideo(args.port, timeout=1800)
    opt = {"preset": args.preset,
           "direct_audio": bool(args.direct_audio or args.speech), "decoder": args.decoder}
    if args.fps is not None:
        opt["fps"] = args.fps
    selected = idle(api)["key"]
    series = secrets.token_hex(5)
    rows = []
    for step in range(1, args.repeat + 1):
        # Wake a released model outside the measurement. A small intervening
        # text prompt also clears an active visual prefix between repetitions.
        label = f"{series}-{step}"
        api.chat([{"type": "text", "text": f"Answer OK. Local warmup {label}."}], {}, max_tokens=12)
        before = idle(api)
        if before["state"] != "ready" or before["key"] != selected:
            raise RuntimeError("The active model changed. Benchmark stopped.")
        start = time.perf_counter()
        video = api.upload(args.path)
        uploaded = time.perf_counter()
        try:
            first = None

            def on_text(value):
                nonlocal first
                if first is None and value:
                    first = time.perf_counter()

            parts = [{"type": "text", "text": f"[{label}] {args.question}"},
                     {"type": "video_url", "video_url": {"url": video["url"]}}]
            _, meta = api.chat(parts, opt, max_tokens=args.tokens, on_text=on_text)
            end = time.perf_counter()
            after = idle(api)
            if (after["key"] != selected or
                    after["totals"]["requests"] != before["totals"]["requests"] + 1):
                raise RuntimeError("Another request or model switch invalidated this run.")
            last = after["last_request"]
            clip = meta["clips"][0]
            if first is None or last["finish"] == "cancelled":
                raise RuntimeError("No complete text response received.")
            if last["reused_tokens"] or clip["cached"] or clip["audio_cached"]:
                raise RuntimeError("Input reuse detected. This run does not qualify as uncached.")
            row = {"model": selected, "run": step, "seconds": round(clip["duration"], 4),
                   "preset": args.preset, "decoder": clip["decoder"], "audio": clip["audio"],
                   "frames": clip["sampled_frames"], "visual_tokens": clip["video_tokens"],
                   "output_tokens": last["generated_tokens"], "finish": last["finish"],
                   "upload_ms": round((uploaded - start) * 1000),
                   "first_ms": round((first - start) * 1000),
                   "end_ms": round((end - start) * 1000)}
            rows.append(row)
            print(f"Profile {selected} · run {step} · {row['decoder']} · {row['audio']} · "
                  f"{row['frames']} frames · {row['visual_tokens']} visual tokens · "
                  f"first text {row['first_ms']} ms · completed in {row['end_ms']} ms", flush=True)
        finally:
            api.remove(video)
    first = median(v["first_ms"] for v in rows)
    total = median(v["end_ms"] for v in rows)
    print(f"Median including upload · first text {first/1000:.3f} s · completed in {total/1000:.3f} s")
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            output = csv.DictWriter(f, fieldnames=list(rows[0]))
            output.writeheader()
            output.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--preset", choices=["realtime", "balanced", "detail"], default="realtime")
    p.add_argument("--fps", type=float)
    p.add_argument("--direct-audio", action="store_true", help="Include acoustic features in the prompt.")
    p.add_argument("--speech", metavar="LANG", help="Compatibility alias for --direct-audio. LANG is ignored.")
    p.add_argument("--decoder", choices=["auto", "nvdec", "cpu"], default="auto")
    p.add_argument("--question", default="Summarize the visuals and speech in two sentences. If there is no speech, describe the visuals only.")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--tokens", type=int, default=180)
    p.add_argument("--csv", type=Path, help="Write numeric measurements to a new CSV file.")
    args = p.parse_args()
    if not args.path.is_file() or not 1 <= args.port <= 65535:
        p.error("Provide an existing local file and a valid port.")
    if not (1 <= args.repeat <= 20 and args.tokens > 0 and
            (args.fps is None or 0.01 <= args.fps <= 60)):
        p.error("Check the repeat count, sample rate and output length.")
    if args.csv and args.csv.exists():
        p.error("The CSV already exists. Choose another file name.")
    run(args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
