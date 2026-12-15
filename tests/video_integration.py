"""Run against an isolated, already started vision profile. No remote media.

    python tests/video_integration.py --port 18089

Synthetic clips are generated in a temporary directory with the local FFmpeg.
All handles are released. The test does not select, stop or unload a model.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import base64
import http.client
import json
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from video_timeline import LocalVideo


def part(url, **kw):
    return {"type": "video_url", "video_url": {"url": url, **kw}}


def text(s):
    return {"type": "text", "text": s}


def inline(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def prompt(url, **kw):
    return {"messages": [{"role": "user", "content": [part(url), text("What colors appear, in order?")]}],
            "temperature": 0, "max_tokens": 64, "enable_thinking": False, "video_options": kw}


def fixture(ff, d):
    def run(args):
        subprocess.run([str(ff), "-nostdin", "-loglevel", "error", "-y", *map(str, args)],
                       stdin=subprocess.DEVNULL, check=True, timeout=60)
    # The still and both clips are synthetic, including the mixed-input test.
    run(["-f", "lavfi", "-i", "color=c=yellow:s=384x256", "-frames:v", "1",
         "-threads", "1", "-update", "1", d/"still.png"])
    for name, colors in [("forward", ("red", "lime", "blue")), ("reverse", ("blue", "lime", "red"))]:
        args = []
        for col in colors:
            args += ["-f", "lavfi", "-i", f"color=c={col}:s=384x256:r=24:d=2.25"]
        run(args + ["-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[out]", "-map", "[out]",
                    "-c:v", "libx264", "-threads", "2", "-g", "24", d/(name+".mp4")])
    for name, codec in [("clip.mov", "copy"), ("clip.mkv", "copy"), ("clip.webm", "libvpx-vp9"),
                        ("cpu.mkv", "ffv1")]:
        run(["-i", d/"forward.mp4", "-c:v", codec, "-threads", "2", d/name])


def check(api, d):
    get = lambda route: api.request("GET", route)[0]
    post = lambda route, data: api.request("POST", route, data)
    model = get("/v1/models")["data"][0]
    assert "video" in model["input_modalities"]
    assert model["video"]["temporal_patch"] == 2
    assert model["context_length"] == 524288
    print("Profile", model["id"], flush=True)

    def reject(route, data, status=400):
        payload, _ = api.request("POST", route, data, expected=status)
        assert "error" in payload

    count = "/v1/chat/completions/count_tokens"
    video = api.upload(d/"forward.mp4")
    url = video["url"]
    try:
        b = prompt(url, decoder="nvdec", fps=2)
        original, stats = post(count, b)
        report = stats["clips"][0]
        assert report["scene_changes"] == 2 and not report["cached"]
        assert report["decoder"].startswith("nvdec")
        assert original["video_groups"] == 7 and original["video_tokens"] == 7*12*8
        template, stats = post("/apply-template", b)
        assert stats["clips"][0]["cached"]
        body = template.pop("prompt")
        assert template == original and "<0.2 seconds><|vision_start|>" in body
        assert body.count("<|video_pad|>") == original["video_tokens"]
        assert "<|image_pad|>" not in body and "splash-" not in body
        window, _ = post("/apply-template", prompt(url, start_seconds=4, end_seconds=6, fps=1,
                                                 scene_detection=False))
        assert window["video_groups"] == 1 and "<4.5 seconds>" in window["prompt"]
        assert "<0.5 seconds>" not in window["prompt"]
        q = prompt(url, max_video_tokens=600)
        q["max_tokens"] = 523900
        limited, report = post(count, q)
        assert limited["input_tokens"] + q["max_tokens"] <= model["context_length"]
        assert report["video_budget"] < 600
        print("Timestamp, cache, context and temporal tokens OK", flush=True)

        for filename, expected in [("clip.mov", "nvdec"), ("clip.mkv", "nvdec"),
                                   ("clip.webm", "nvdec"), ("cpu.mkv", "cpu")]:
            f = api.upload(d/filename)
            try:
                _, data = post(count, prompt(f["url"]))
                clip = data["clips"][0]
                assert clip["decoder"].startswith(expected), (filename, clip)
                if expected == "cpu":
                    reject(count, prompt(f["url"], decoder="nvdec"))
            finally:
                api.remove(f)
        print("MP4, MOV, MKV, WebM, CPU fallback, strict NVDEC OK", flush=True)

        rev = inline(d/"reverse.mp4", "video/mp4")
        for src, order in [(url, ["red", "green", "blue"]), (rev, ["blue", "green", "red"])]:
            stream = []
            answer, _ = api.chat([part(src), text("Give the three background colors in order. Three English words only.")],
                                 {"fps": 2}, on_text=stream.append)
            assert answer == "".join(stream)
            assert re.findall(r"\b(?:red|green|blue)\b", answer.lower())[:3] == order, answer
        image = {"type": "image_url", "image_url": {"url": inline(d/"still.png", "image/png")}}
        query = "Name the still image color, then the three video colors in order. Four English words only."
        answer, _ = api.chat([image, part(url), text(query)], {})
        colors = re.findall(r"\b(?:yellow|red|green|blue)\b", answer.lower())
        assert colors[:4] == ["yellow", "red", "green", "blue"], answer
        multi = prompt(url)
        multi["messages"][0]["content"].insert(1, part(rev))
        counted, rep = post(count, multi)
        assert len(rep["clips"]) == 2 and counted["video_groups"] == 14
        print("Forward and reversed colors, mixed image/video, multi-video, SSE OK", flush=True)
        anthropic = {"model":model["id"], "max_tokens":150, "messages":[{"role":"user","content":[
            {"type":"video","source":{"type":"url","url":url}}, text("List the colors in order.")]}]}
        assert post("/v1/messages/count_tokens",anthropic)[0]["video_groups"] == 7
        assert post("/v1/messages",anthropic)[0]["content"]
        response, meta = post("/v1/responses",{"model":model["id"],"max_output_tokens":128,
            "reasoning":{"effort":"none"},"store":False,"input":[{"role":"user","content":[
                {"type":"input_video","video_url":url},{"type":"input_text","text":"Name three colors."}]}]})
        assert response["output"] and len(meta["clips"]) == 1
        assert url not in json.dumps(get("/v1/stats"))
        print("Chat Completions, Messages, Responses and redacted stats OK", flush=True)

        for bad in ["file:///not-a-video", "http://127.0.0.1/", "https://127.0.0.1/sample",
                    "https://example.invalid:8080/a", "splash-video:invalid", "data:video/mp4;base64,Q==="]:
            reject(count, prompt(bad))
        for option in [dict(fps=0), dict(max_frames=3000), dict(max_tiles=5000), dict(start_seconds=10),
                       dict(end_seconds=2, start_seconds=2), dict(scene_threshold=2), dict(language="-m")]:
            reject(count, prompt(url, **option))
        forged = prompt(url)
        forged["messages"][0]["content"] = [{"type":"image_url","image_url":{"url":"splash-pairs:0"}}]
        reject(count, forged)
        junk = d/"bad.mp4"
        junk.write_bytes(b"#EXTM3U\ninvalid\n")
        reject("/v1/videos",junk)
        from contextlib import closing
        with closing(http.client.HTTPConnection("127.0.0.1",api.port,timeout=3)) as c:
            c.request("POST","/v1/videos",b"test",{"Content-Type":"video/mp4"})
            assert c.getresponse().status == 401
    finally:
        api.remove(video)
    reject(count, prompt(url))
    print("Invalid input, reserved slots, auth and handle deletion OK", flush=True)


def check_speech(api, path, language):
    """Optional voiced fixture supplied by the local operator. No saved transcript."""
    from contextlib import closing
    video = api.upload(path)
    route = "/v1/videos/" + video["id"] + "/transcript"
    try:
        assert video["info"]["audio"], "An audio track is required"
        with closing(http.client.HTTPConnection("127.0.0.1", api.port, timeout=5)) as c:
            c.request("GET", route)
            assert c.getresponse().status == 401
        api.request("GET",route,expected=404)
        end = min(15, video["info"]["seconds"])
        body = prompt(video["url"], preset="realtime",transcribe=True,language=language,end_seconds=end)
        for cached in [False,True]:
            _, telemetry = api.request("POST", "/v1/chat/completions/count_tokens", body)
            clip = telemetry["clips"][0]
            assert clip["asr"] == "local_whisper", "Provide audible speech within the first 15 s"
            assert clip["asr_cached"] is cached
            record, _ = api.request("GET",route)
            assert record["language"] == language and record["realtime"]
            assert record["start_seconds"] == 0 and abs(record["duration"]-end) < 0.001
            assert record["text"].startswith("[")
            stats, _ = api.request("GET","/v1/stats")
            assert record["text"] not in json.dumps([stats,telemetry],ensure_ascii=False)
    finally:
        api.remove(video)
    api.request("GET",route,expected=404)
    print("Authorized local transcript, timestamps, cache, redaction and expiry on deletion OK")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18089)
    p.add_argument("--speech-sample", type=Path, help="Local video containing speech in its first 15 seconds.")
    p.add_argument("--speech-language", default="auto")
    opts = p.parse_args()
    ff = ROOT / "dist/media-tools/ffmpeg.exe"
    if not ff.exists():
        ff = Path(shutil.which("ffmpeg") or "ffmpeg")
    with TemporaryDirectory() as td:
        fixture(ff, Path(td))
        api = LocalVideo(opts.port)
        check(api, Path(td))
        if opts.speech_sample:
            check_speech(api, opts.speech_sample, opts.speech_language)


if __name__ == "__main__":
    main()
