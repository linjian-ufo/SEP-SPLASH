"""Compare independent and continuous commentary on an existing local server.

Example: python -X utf8 tools/benchmark_commentary.py clip.mp4 --direct-audio --repeat 3
Both methods run at playback speed. Use a short clip and a dedicated server.
The optional CSV holds timings and counters only. No prompts, media, or answers.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import time
import secrets
import sys

from video_timeline import LocalVideo, Commentary


def idle(api, completed=None):
    for _ in range(250):
        data, _ = api.request("GET", "/v1/stats")
        q = data["queue"]
        n = data["totals"]["requests"]
        if not (q["running"] or q["waiting"]) and (completed is None or n >= completed):
            if completed is not None and n != completed:
                raise RuntimeError("Another request affected the benchmark")
            return data
        time.sleep(0.02)
    raise RuntimeError("Server busy or statistics unavailable")


def segments(length):
    start = 0.
    while start < length:
        end = min(length, start+2)
        if length-end < .12:
            end = length
        yield start, end
        start = end


def measure(api, video, args, run, live, pool):
    audio = bool((args.direct_audio or args.speech) and video["info"]["audio"])
    question = ("Write two short sentences. Describe the visible scene or change, then summarize the speech. Say when speech is unclear. Do not invent missing words."
                if audio else "In one short sentence, describe the current scene and any visible changes.")
    windows = list(segments(video["info"]["seconds"]))
    fps = args.fps or (1 if args.preset == "realtime" else 2)
    history = Commentary()
    state = idle(api)
    key = state["key"]
    rows = []
    pending = None

    def part(a, b):
        meta = {"url": video["url"], "preset": args.preset, "fps": fps,
                "direct_audio": audio, "scene_detection": True, "start_seconds": a, "end_seconds": b}
        if live:
            meta["adaptive_fps"] = True
        return {"type": "video_url", "video_url": meta}

    def prep(a, b):
        result, _ = api.request("POST", "/v1/videos/"+video["id"]+"/prepare", part(a, b)["video_url"])
        return result["prepare_ms"]

    origin = time.perf_counter()
    for i, (a, b) in enumerate(windows):
        user = {"role": "user", "content": [part(a, b), {"type": "text", "text": question}]}
        payload = {"model": str(key), "temperature": 0, "enable_thinking": False, "max_tokens": 96,
                   "stream": live, "messages": history.messages(user) if live else [user]}
        if live:
            payload["video_options"] = {"continuous": True}
            if pending is None:
                pending = pool.submit(prep, a, b)
        deadline = origin + b
        time.sleep(max(0., deadline - time.perf_counter()))
        prep_ms = pending.result() if pending else 0
        pending = None
        if live and i+1 < len(windows):
            na, nb = windows[i+1]
            if prep_ms > 700 * (nb-na):
                pending = pool.submit(prep, na, nb)
        first = None

        def delta(text):
            nonlocal first
            if text and first is None:
                first = time.perf_counter()

        answer, meta = api.request("POST", "/v1/chat/completions", payload, on_text=delta if live else None)
        end = time.perf_counter()
        after = idle(api, state["totals"]["requests"]+1)
        if after["key"] != key:
            raise RuntimeError("The model changed during the benchmark")
        last = after["last_request"]
        if not live:
            answer = answer["choices"][0]["message"]["content"]
        if not answer.strip() or last["finish"] == "cancelled":
            raise RuntimeError("Incomplete commentary")
        if live:
            history.commit(user, answer, f"{a:g}–{b:g} s")
        if len(meta["clips"]) != (len(payload["messages"])+1)//2:
            raise RuntimeError("Unexpected number of video segments")
        clip = meta["clips"][-1]
        if abs(clip["start_seconds"]-a) > .001:
            raise RuntimeError("The returned time range does not match the request")
        rows.append(dict(model=key, context=after["context_limit"], run=run, mode="continuous" if live else "independent",
                         preset=args.preset, fps=fps, audio=audio, start=round(a, 4), end=round(b, 4),
                         decoder=clip["decoder"], frames=clip["sampled_frames"], video_tokens=clip["video_tokens"],
                         preload_ms=prep_ms, prepare_ms=meta["prepare_ms"], cached=clip["cached"],
                         speech_cached=clip["audio_cached"], reused_tokens=last["reused_tokens"],
                         first_visible_ms=round(((first or end)-deadline)*1000, 2),
                         complete_ms=round((end-deadline)*1000, 2), output_tokens=last["generated_tokens"],
                         decode_s=last["decode_s"], decode_tok_s=round(last["decode_tok_s"], 2)))
        state = after
    return rows


def run(args):
    api = LocalVideo(args.port)
    all_rows = []
    selected = idle(api)["key"]
    for n in range(1, args.repeat+1):
        for live in ([False, True] if n % 2 else [True, False]):
            api.chat([{"type": "text", "text": "Answer OK. Warmup "+secrets.token_hex(5)}], {}, max_tokens=10)
            before = idle(api)
            if before["key"] != selected or any(before["video_jobs"].values()):
                raise RuntimeError("The model changed or another video task is running")
            video = api.upload(args.path)
            try:
                if (args.direct_audio or args.speech) and not video["info"]["audio"]:
                    raise RuntimeError("Direct audio requires a video with an audio track")
                with ThreadPoolExecutor(max_workers=1) as pool:
                    rows = measure(api, video, args, n, live, pool)
            finally:
                api.remove(video)
            all_rows.extend(rows)
            print(f"Run {n} · {'continuous' if live else 'independent'} · {len(rows)} segments · "
                  f"median completion {median(r['complete_ms'] for r in rows):.1f} ms", flush=True)
    for mode in ["independent", "continuous"]:
        rows = [r for r in all_rows if r["mode"] == mode]
        decode = sum(r["decode_s"] for r in rows)
        rate = sum(max(r["output_tokens"]-1, 0) for r in rows)/decode if decode else 0
        print(f"{mode} · first visible text {median(r['first_visible_ms'] for r in rows):.1f} ms · "
              f"completed in {median(r['complete_ms'] for r in rows):.1f} ms · generation {rate:.1f} tok/s")
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=all_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_rows)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--preset", choices=["realtime", "balanced", "detail"], default="realtime")
    p.add_argument("--direct-audio", action="store_true", help="Include acoustic features in the prompt.")
    p.add_argument("--speech", metavar="LANG", help="Compatibility alias for --direct-audio. LANG is ignored.")
    p.add_argument("--fps", type=float)
    p.add_argument("--csv", type=Path)
    options = p.parse_args()
    if not (1 <= options.port <= 65535 and options.repeat >= 1
            and (options.fps is None or .01 <= options.fps <= 60)):
        p.error("Invalid frame rate, repeat count or local port")
    if options.csv and options.csv.exists():
        p.error("Choose a new CSV file")
    run(options)
