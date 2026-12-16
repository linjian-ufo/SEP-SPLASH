"""Check ordered local video memory without giving the model earlier colors as text.

Run against a dedicated local server, e.g. python tests/video_continuity.py --port 18089
Add --speech-sample path.mp4 for an optional check of transcript isolation.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
import argparse
import http.client
import json
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from video_timeline import LocalVideo, Commentary

CHAT = "/v1/chat/completions"
COUNT = CHAT + "/count_tokens"


def user(clip, index, query, **kw):
    options = {"url": clip["url"], "preset": "realtime", "fps": 2, "adaptive_fps": True,
               "start_seconds": index * 2, "end_seconds": index * 2 + 2, **kw}
    return {"role": "user", "content": [{"type": "video_url", "video_url": options},
                                        {"type": "text", "text": query}]}


def body(messages, continuous=True):
    return {"messages": messages, "stream": True, "temperature": 0, "enable_thinking": False,
            "max_tokens": 48, "video_options": {"continuous": continuous}}


def make(ff, path, colors):
    # Each two-second interval is one solid color. Last frame is identical
    # between the two files. No subtitles, audio, prompt hints or filenames.
    cmd = [str(ff), "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "384x256", "-r", "8", "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt",
           "yuv420p", "-crf", "12", "-threads", "2", "-g", "16", "-y", str(path)]
    subprocess.run(cmd, input=b"".join(bytes(c)*(384*256*16) for c in colors), check=True, timeout=35)


def check(api, ff, folder):
    red, green, blue, gray = (255, 0, 0), (0, 255, 0), (0, 0, 255), (128, 128, 128)
    for sequence, expected in [([red, green, blue, gray], ["red", "green", "blue"]),
                               ([blue, green, red, gray], ["blue", "green", "red"])]:
        file = folder / "sample.mp4"
        make(ff, file, sequence)
        clip = api.upload(file)
        route = "/v1/videos/" + clip["id"]
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", api.port, timeout=5)) as conn:
                conn.request("POST", route + "/prepare", b"{}")
                assert conn.getresponse().status == 401
            for invalid in [{}, {"end_seconds": 8}, {"url": "https://example.com/", "end_seconds": 2},
                            {"start_seconds": 4, "end_seconds": 3}, {"end_seconds": 2, "adaptive_fps": 1}]:
                api.request("POST", route + "/prepare", invalid, expected=400)
            history = Commentary()
            for i in range(4):
                q = ("Remember the color. Respond only OK." if i < 3 else
                     "Which three colors appeared in the PREVIOUS three clips, in chronological order? "
                     "Exclude the current gray clip. Give only three English color names.")
                turn = user(clip, i, q)
                params = turn["content"][0]["video_url"]
                result, _ = api.request("POST", route + "/prepare", params)
                assert result["ready"] and "text" not in result
                msg = history.messages(turn)
                before = api.request("GET", "/v1/stats")[0]["totals"]["requests"]
                answer, report = api.request("POST", CHAT, body(msg), on_text=lambda _: None)
                # The final SSE bytes can arrive just before the worker
                # commits its statistics. Wait for this exact completed job.
                for _ in range(100):
                    data = api.request("GET", "/v1/stats")[0]
                    if data["totals"]["requests"] > before and not data["queue"]["running"]:
                        break
                    time.sleep(0.02)
                assert data["totals"]["requests"] == before+1, "Server changed during test"
                stats = data["last_request"]
                assert len(report["clips"]) == i + 1 and all(c["cached"] for c in report["clips"])
                assert all(c["sampled_frames"] == 2 and c["adaptive_dropped"] == 2 for c in report["clips"])
                if i:
                    assert stats["reused_tokens"] >= 96 * i, stats["reused_tokens"]
                if i < 3:
                    assert re.fullmatch(r"ok[.!]?", answer.strip(), re.I), answer
                    history.commit(turn, answer, str(i))
                else:
                    colors = re.findall(r"\b(?:red|green|blue)\b", answer.lower())
                    assert colors[:3] == expected, (colors, expected, answer)
                    print("Prior colors with identical last screen, neutral history:", colors[:3],
                          "reused:", stats["reused_tokens"], flush=True)
            # Make sure the same interval with different parameters cannot hit
            # an incompatible cache entry. A color cut must retain all pairs.
            for opts in [dict(adaptive_fps=False), dict(start_seconds=1, end_seconds=3)]:
                _, meta = api.request("POST", COUNT, body([user(clip, 0, "OK", **opts)]))
                c = meta["clips"][0]
                assert c["sampled_frames"] == 4 and not c["cached"], c
            # A hard cut inside a pair gets a separate, timestamped group
            # when space permits. A strict frame cap must still be respected.
            for max_frames, groups in [(8,2), (2,1)]:
                turn = user(clip, 0, "OK", start_seconds=1.25, end_seconds=3.25,
                            fps=1, max_frames=max_frames)
                _, meta = api.request("POST", COUNT, body([turn]))
                c = meta["clips"][0]
                assert c["temporal_pairs"] == groups and c["cut_pairs"] == groups-1, c
                assert c["video_tokens"] <= 96*groups and c["sampled_frames"] <= max_frames
            many = [user(clip, i, "OK", start_seconds=i, end_seconds=i+1) for i in range(8)]
            api.request("POST", COUNT, body(many, False), expected=400)
            api.request("POST", COUNT, body(many[::-1]), expected=400)
            _, meta = api.request("POST", COUNT, body(many))
            assert len(meta["clips"]) == 8
            api.request("POST", COUNT, body(many + [many[0]]), expected=400)
        finally:
            api.remove(clip)
        api.request("POST", route + "/prepare", {"end_seconds": 2}, expected=400)
    print("Ordered windows, bounded history, auth, invalidation, sampling and deletion OK", flush=True)


def speech(api, path, language):
    clip = api.upload(path)
    route = "/v1/videos/" + clip["id"]
    try:
        assert clip["info"]["audio"] and clip["info"]["seconds"] >= 4
        history = []
        for i in range(2):
            msg = user(clip, i, "OK", transcribe=True, language=language)
            params = msg["content"][0]["video_url"]
            data, _ = api.request("POST", route + "/prepare", params)
            assert set(data) == {"ready", "prepare_ms", "cached", "asr_cached"}
            if i == 0:
                api.request("GET", route + "/transcript", expected=404)
            else:
                prior = api.request("GET", route + "/transcript")[0]
                assert prior["start_seconds"] == 0
            history.append(msg)
            _, meta = api.request("POST", COUNT, body(history))
            assert all(c["asr_cached"] and c["cached"] for c in meta["clips"])
            transcript = api.request("GET", route + "/transcript")[0]
            assert transcript["start_seconds"] == i*2
            assert not transcript["text"] or transcript["text"] not in json.dumps(meta, ensure_ascii=False)
    finally:
        api.remove(clip)
    api.request("GET", route + "/transcript", expected=404)
    print("Prefetched audio not published early, cache reuse and deletion OK", flush=True)


def rolling():
    memory = Commentary()
    fake = {"url": "splash-video:" + "0"*32}
    for i in range(60):
        u = user(fake, i, "Remember")
        msg = memory.messages(u)
        assert len(msg) <= 15 and msg[-1] == u
        if i:
            assert msg[-3]["content"][-2]["video_url"]["start_seconds"] == 2*(i-1)
        memory.commit(u, "a"*250, str(i))
        assert len(memory.notes) <= 10 and all(len(v) <= 96 for _,v in memory.notes)
    print("Bounded rollover over 60 sequential windows OK", flush=True)


if __name__ == "__main__":
    opts = argparse.ArgumentParser()
    opts.add_argument("--port", type=int, default=18089)
    opts.add_argument("--speech-sample", type=Path)
    opts.add_argument("--speech-language", default="auto", help="Speech language, e.g. en or zh")
    args = opts.parse_args()
    ff = ROOT / "dist/media-tools/ffmpeg.exe"
    api = LocalVideo(args.port)
    rolling()
    with TemporaryDirectory() as tmp:
        check(api, ff if ff.exists() else shutil.which("ffmpeg") or "ffmpeg", Path(tmp))
        if args.speech_sample:
            speech(api, args.speech_sample, args.speech_language)
