"""Protocol tests against an isolated, idle Splash process.

Supply an optional local 1.5–30 s mono PCM16 WAV at 16 kHz for an inference
check. Only loopback is used. No microphone, desktop capture or transcript.
The server is left on its current model. Example:

    python -X utf8 tests/audio_integration.py --port 18197 --wav example.wav
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import contextlib
import http.client
import json
import sys
import select
from pathlib import Path
import time
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from client_paths import key_file

ROOT = "/v1/audio/live"


def check_session(port, path):
    auth = "Bearer " + key_file().read_text("utf-8-sig").strip()

    def request(route, data=None, *, authenticated=True, expected=(200,), method=None):
        method = method or ("POST" if data is not None else "GET")
        headers = {"Authorization": auth} if authenticated else {}
        if isinstance(data, bytes):
            headers["Content-Type"] = "audio/pcm"
        elif data is not None:
            data = json.dumps(data).encode("utf-8")
            headers["Content-Type"] = "application/json"
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=45)) as conn:
            conn.request(method, route, data, headers)
            reply = conn.getresponse()
            raw = reply.read()
            assert reply.status in expected, (reply.status, expected)
            if reply.status != 200:
                return None
            if route.startswith(ROOT):
                assert "no-store" in reply.getheader("Cache-Control", "")
            if route.endswith("/events"):
                return raw
            return json.loads(raw)

    def complete(url, cursor=0, timeout=10):
        until = time.monotonic() + timeout
        events = []
        while time.monotonic() < until:
            state = request(url + "?after=" + str(cursor))
            events.extend(state["events"])
            cursor = state["cursor"]
            if state["state"] == "closed":
                assert events[-1]["type"] == "done"
                assert not any(e["type"] == "error" for e in events)
                return events
            time.sleep(.03)
        raise TimeoutError("Audio session did not close")

    request(ROOT, authenticated=False, expected=(401,))
    request(ROOT, {}, authenticated=False, expected=(401,))
    caps = request(ROOT)
    assert caps["enabled"] and caps["direct"] and not caps["intermediate_text"]
    assert not caps["active"], "Test on an isolated, idle process"
    for bad in ({"transcribe": True}, {"channels": 2}, {"format": "wav"},
                {"interval_ms": 100}, {"interval_ms": 2000, "window_ms": 1000},
                {"speaker": "first", "denoise": "light"}, {"speaker": "reference"},
                {"speaker": "reference", "reference_pcm16": "AAAA"}):
        request(ROOT, bad, expected=(400,))
    request(ROOT, {"prompt": "a" * (141 * 1024)}, expected=(413,))
    with ThreadPoolExecutor(max_workers=3) as pool:
        sessions = list(pool.map(lambda _: request(ROOT, {}, expected=(200, 409)), range(3)))
    sessions = [s for s in sessions if s]
    try:
        assert len(sessions) == 1
        url = sessions[0]["url"]
        # The client must see the stream open before a publisher sends any PCM.
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=4)) as stream:
            stream.request("GET", url + "/events", headers={"Authorization": auth})
            with stream.getresponse() as response:
                assert response.status == 200
                assert response.readline().strip().lstrip(b":").strip() == b"listening"
        request(url + "/chunks/1", bytes(2), expected=(409,))
        request(url + "/chunks/0", bytes(3), expected=(400,))
        request(url + "/chunks/0", bytes(32002), expected=(413,))
        request(url + "/chunks/0", bytes(3200), authenticated=False, expected=(401,))
        assert request(url + "/chunks/0", bytes(32000))["next_seq"] == 1
        request(url + "/chunks/0", bytes(2), expected=(409,))
        request(url + "/finish", {"unexpected": True}, expected=(400,))
        # Simulate an HTTP client sending the final JSON body after the headers.
        # The server must not close the session until it has received all bytes.
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=8)) as conn:
            conn.putrequest("POST", url + "/finish")
            conn.putheader("Authorization", auth)
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", "2")
            conn.endheaders()
            assert not select.select([conn.sock], [], [], .05)[0]
            conn.send(b"{")
            assert not select.select([conn.sock], [], [], .05)[0]
            conn.send(b"}")
            response = conn.getresponse()
            assert response.status == 200
            assert json.loads(response.read())["finishing"]
            conn.request("GET", ROOT, headers={"Authorization": auth})
            assert json.loads(conn.getresponse().read())["direct"]
        events = complete(url)
        assert not any(e["type"] in ("result", "partial") for e in events)
        request(url + "/chunks/1", bytes(2), expected=(409,))
        assert not request(ROOT)["active"]
    finally:
        for session in sessions:
            request(session["url"], method="DELETE", expected=(200, 404, 409))
    print("OK authentication, options, concurrent admission, PCM order, silence, finish")
    if path is None:
        return
    with wave.open(str(path), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        assert 24000 <= f.getnframes() <= 480000
        data = f.readframes(f.getnframes())
    block = {"type": "input_audio", "input_audio": {
        "format": "pcm16", "data": base64.b64encode(data).decode("ascii")}}
    body = {"messages": [{"role": "user", "content": [block, {"type": "text", "text": "Summarize."}]}]}
    template = request("/apply-template", body)
    assert template["audio_tokens"] > 0 and "<|audio_pad|>" in template["prompt"]
    assert template["prompt"].count("<|audio_pad|>") == template["audio_tokens"]
    assert block["input_audio"]["data"] not in template["prompt"]
    counted = request("/v1/chat/completions/count_tokens", body)
    assert counted["audio_tokens"] == template["audio_tokens"]
    assert counted["input_tokens"] == template["input_tokens"]
    url = request(ROOT, {"interval_ms": 500, "max_tokens": 32, "anticipate": True})["url"]
    try:
        for seq, start in enumerate(range(0, len(data), 16000)):
            ack = request(f"{url}/chunks/{seq}", data[start:start + 16000])
            assert ack["next_seq"] == seq + 1
            if not seq:
                time.sleep(.15)
        request(url + "/finish", {})
        events = complete(url, timeout=45)
        answers = [e for e in events if e["type"] == "result"]
        assert answers and all(e["audio"]["path"] == "direct" and
                               not e["audio"]["intermediate_text"] for e in answers)
        assert all("transcript" not in e for e in events)
        assert request(url)["end_ms"] == len(data) // 32
        sse = request(url + "/events")
        assert b'"type":"result"' in sse and b'"type":"done"' in sse
        assert not request(ROOT)["active"]
        print("OK acoustic prefill, event stream, end time and release")
    finally:
        request(url, method="DELETE", expected=(200, 404, 409))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--wav", type=Path)
    args = p.parse_args()
    check_session(args.port, args.wav)
