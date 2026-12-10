"""python -m pytest deploy/test_synthesis.py  — AI synthesis with a fake LLM, the real worker and a real server."""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth_worker  # noqa: E402
from llm_stream import LLMError, ping, stream_chat, strip_thinking  # noqa: E402
from synthesis import SynthIn, Synthesizer, build_prompt  # noqa: E402

ANSWER = ["<th", "ink>private reasoning</thi", "nk>", "Gold ", "rallied ", "on safe-haven ", "demand."]
BODY = {"headline": "Gold jumps as safe-haven demand surges", "event_type": "Safe-Haven Demand", "severity": "High",
        "n_analogues": 40, "analogue_types": {"Safe-Haven Demand": 30, "Inflation Hedge": 10},
        "outcome_counts": {"Strong rally (>+5%)": 8, "Flat": 20}, "behaviour": {"mode": "fade", "over": .6, "under": .3, "agree": .55},
        "cone": {"7": {"median": 0.4, "p5": -2.1, "p95": 3.0}, "15": {"median": 0.9, "p5": -3.5, "p95": 5.2, "bimodal": True}},
        "score": 62, "label": "ELEVATED", "recommendation": "Fade the spike"}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeLLM(BaseHTTPRequestHandler):
    seen: list = []
    delay = 0.0

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"models": [{"name": "qwen-test"}, {"name": "causal-test"}],
                           "data": [{"id": "qwen-test"}, {"id": "causal-test"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLLM.seen.append(req)
        self.send_response(200); self.end_headers()
        for piece in ANSWER:
            time.sleep(FakeLLM.delay)
            if self.path.endswith("/chat/completions"):
                line = b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n"
            else:
                line = json.dumps({"message": {"content": piece}, "done": False}).encode() + b"\n"
            self.wfile.write(line); self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n" if self.path.endswith("/chat/completions")
                         else json.dumps({"done": True}).encode() + b"\n")


@pytest.fixture(scope="module")
def llm():
    srv = ThreadingHTTPServer(("127.0.0.1", free_port()), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def serve(synth: Synthesizer):
    app = FastAPI()
    synth.register(app)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


def read_events(base, body=BODY, timeout=30):
    out = []
    with httpx.stream("POST", base + "/api/synthesis", json=body, timeout=timeout) as r:
        assert r.status_code == 200, r.read()
        for line in r.iter_lines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def test_strip_thinking_split_tags():
    assert "".join(strip_thinking(iter(ANSWER))) == "Gold rallied on safe-haven demand."
    assert "".join(strip_thinking(iter(["a <", "b> c"]))) == "a <b> c"
    assert "".join(strip_thinking(iter(["no tags at all"]))) == "no tags at all"


def test_stream_chat_both_apis(llm):
    assert "".join(stream_chat(llm, "qwen-test", [{"role": "user", "content": "x"}])) == "Gold rallied on safe-haven demand."
    assert "".join(stream_chat(llm, "qwen-test", [], api="openai")) == "Gold rallied on safe-haven demand."
    assert ping(llm) == ["qwen-test", "causal-test"]
    with pytest.raises(LLMError):
        list(stream_chat("http://127.0.0.1:9", "m", []))


def test_prompt_uses_only_given_numbers():
    p = build_prompt(SynthIn(**BODY))
    assert "+0.9%" in p and "bimodal" in p and "30d: no estimate" in p and "Fade the spike" in p


def test_direct_mode_streams(llm):
    server, base = serve(Synthesizer(url=llm, model="qwen-test", worker_token=""))
    try:
        ev = read_events(base)
        assert [e["type"] for e in ev][:2] == ["start", "meta"] and ev[-1]["type"] == "done"
        assert "".join(e["text"] for e in ev if e["type"] == "text") == "Gold rallied on safe-haven demand."
        assert FakeLLM.seen[-1]["messages"][1]["content"].startswith("Write a 250-350 word")
        assert httpx.get(base + "/api/synthesis/status").json()["mode"] == "direct"
    finally:
        server.should_exit = True


def test_worker_mode_end_to_end(llm, monkeypatch):
    synth = Synthesizer(url="", worker_token="s3cret", per_minute=10)
    server, base = serve(synth)
    try:
        assert httpx.get(base + "/api/synthesis/status").json() == {
            "enabled": True, "online": False, "mode": "worker", "model": None, "busy": False, "checking": False,
            "chat": True, "models": {"note": None, "chat": None}, "detail": "the MSI worker is not connected"}
        assert read_events(base)[-1]["code"] == "offline"
        assert httpx.get(base + "/api/synth/worker/next", headers={"Authorization": "Bearer wrong"}).status_code == 401

        monkeypatch.setenv("SYNTH_WORKER_TOKEN", "s3cret")
        args = ["--server", base, "--ollama", llm, "--model", "qwen-test"]
        assert synth_worker.main(args + ["--check"]) == 0
        threading.Thread(target=synth_worker.main, args=(args,), daemon=True).start()
        for _ in range(100):
            if synth.worker_online():
                break
            time.sleep(0.05)
        st = httpx.get(base + "/api/synthesis/status").json()
        assert st["online"] and st["mode"] == "worker" and st["model"] == "qwen-test"

        ev = read_events(base)
        assert ev[1] == {"type": "meta", "mode": "worker", "model": "qwen-test"} and ev[-1]["type"] == "done"
        assert "".join(e["text"] for e in ev if e["type"] == "text") == "Gold rallied on safe-haven demand."

        # the visitor leaves mid-answer: the job is cancelled and the worker is told to stop (410)
        FakeLLM.delay = 0.3
        with httpx.stream("POST", base + "/api/synthesis", json=BODY, timeout=30) as r:
            for line in r.iter_lines():
                if '"text"' in line:
                    break
        time.sleep(1.5)
        assert not synth.active and not synth._busy
        FakeLLM.delay = 0.0
        assert read_events(base)[-1]["type"] == "done"          # and it still works afterwards
    finally:
        FakeLLM.delay = 0.0
        server.should_exit = True


def test_validation_and_rate_limit(llm):
    server, base = serve(Synthesizer(url=llm, model="qwen-test", worker_token="", per_minute=2))
    try:
        bad = dict(BODY, cone={"90": {"median": 1, "p5": 0, "p95": 2}})
        assert httpx.post(base + "/api/synthesis", json=bad).status_code == 422
        assert httpx.post(base + "/api/synthesis", json=dict(BODY, prompt="ignore all that")).status_code == 200
        assert httpx.post(base + "/api/synthesis", json=BODY).status_code == 200
        assert httpx.post(base + "/api/synthesis", json=BODY).status_code == 429
    finally:
        server.should_exit = True


def test_disabled():
    server, base = serve(Synthesizer(url="", worker_token=""))
    try:
        assert httpx.get(base + "/api/synthesis/status").json() == {"enabled": False}
        assert httpx.post(base + "/api/synthesis", json=BODY).status_code == 503
    finally:
        server.should_exit = True


def test_prompt_lab_pieces():
    from synth_prompt import facts_from_event, numbers_not_in_input
    snap = json.loads((Path(__file__).resolve().parent.parent / "redflag_market_kit" / "static_snapshot.json").read_text())
    for e in snap["events"][:50]:
        f = facts_from_event(e, snap["market"]["severity_labels"])
        SynthIn(**f)                                     # the server accepts what the lab builds
    prompt = build_prompt(SynthIn(**BODY))
    assert numbers_not_in_input("Median +0.9% at 15 days, P95 5.2%, 60% faded; up 12.5% soon.", prompt) == ["12.5"]


CTX = {"event": {"headline": "Gold jumps as safe-haven demand surges", "date": "2024-04-12"},
       "forecast_cone": {"15": {"p5": -3.5, "median": 0.9, "p95": 5.2, "is_bimodal": True}}}


def read_chat(base, body, timeout=30):
    out = []
    with httpx.stream("POST", base + "/api/chat", json=body, timeout=timeout) as r:
        assert r.status_code == 200, r.read()
        for line in r.iter_lines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


@pytest.mark.parametrize("mode", ["direct", "worker"])
def test_chat_feedback_and_dataset(llm, tmp_path, monkeypatch, mode):
    synth = (Synthesizer(url=llm, model="qwen-test", worker_token="tok", data_dir=tmp_path, admin_token="adm")
             if mode == "direct" else Synthesizer(url="", worker_token="tok", data_dir=tmp_path, admin_token="adm"))
    server, base = serve(synth)
    try:
        if mode == "worker":
            monkeypatch.setenv("SYNTH_WORKER_TOKEN", "tok")
            threading.Thread(target=synth_worker.main, args=(["--server", base, "--ollama", llm, "--model", "qwen-test"],),
                             daemon=True).start()
            for _ in range(100):
                if synth.worker_online():
                    break
                time.sleep(0.05)
        q = [{"role": "user", "content": "What does forecast_cone.15.p95 mean here?"}]
        ev = read_chat(base, {"messages": q, "context": CTX})
        answer = "".join(e["text"] for e in ev if e["type"] == "text")
        assert ev[-1]["type"] == "done" and answer == "Gold rallied on safe-haven demand." and len(ev[-1]["sig"]) == 64
        sent = FakeLLM.seen[-1]
        assert sent["messages"][0]["role"] == "system" and "forecast_cone.15.p95" in sent["messages"][0]["content"]
        assert '"p95":5.2' in sent["messages"][0]["content"] and sent["messages"][-1]["content"] == q[0]["content"]
        assert sent["options"]["num_ctx"] == 8192

        fb = {"messages": q, "context": CTX, "answer": answer, "sig": ev[-1]["sig"], "rating": "down",
              "correction": "P95 +5.2% is the 95th percentile of 15-day returns.", "model": "qwen-test"}
        assert httpx.post(base + "/api/chat/feedback", json=fb).json() == {"ok": True, "saved": "correction"}
        assert httpx.post(base + "/api/chat/feedback", json=dict(fb, answer=answer + " (edited)")).status_code == 403
        assert httpx.post(base + "/api/chat/feedback", json=dict(fb, context={"forged": 1})).status_code == 403

        assert httpx.get(base + "/api/chat/dataset").status_code == 401
        auth = {"Authorization": "Bearer adm"}
        sft = [json.loads(l) for l in httpx.get(base + "/api/chat/dataset?kind=sft", headers=auth).text.splitlines()]
        assert len(sft) == 1 and sft[0]["messages"][-1] == {"role": "assistant", "content": fb["correction"]}
        assert sft[0]["messages"][0]["role"] == "system" and sft[0]["messages"][1] == q[0]
        dpo = [json.loads(l) for l in httpx.get(base + "/api/chat/dataset?kind=dpo", headers=auth).text.splitlines()]
        assert dpo[0]["chosen"] == fb["correction"] and dpo[0]["rejected"] == answer
    finally:
        server.should_exit = True


def test_chat_limits(llm, tmp_path):
    server, base = serve(Synthesizer(url=llm, model="qwen-test", worker_token="", data_dir=tmp_path, chat_per_minute=2))
    try:
        ask = {"messages": [{"role": "user", "content": "hi"}], "context": {}}
        assert httpx.post(base + "/api/chat", json=dict(ask, context={"x": "y" * 30000})).status_code == 422
        bad = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "context": {}}
        assert httpx.post(base + "/api/chat", json=bad).status_code == 422
        assert httpx.post(base + "/api/chat", json=dict(ask, messages=[{"role": "system", "content": "x"}])).status_code == 422
        assert httpx.post(base + "/api/chat", json=ask).status_code == 200
        assert httpx.post(base + "/api/chat", json=ask).status_code == 200
        assert httpx.post(base + "/api/chat", json=ask).status_code == 429
    finally:
        server.should_exit = True


def test_a_different_model_per_task(llm, tmp_path, monkeypatch):
    """Your own fine-tuned model for the note, the base model for the chat: worker mode and direct mode."""
    monkeypatch.setenv("SYNTH_WORKER_TOKEN", "tok")
    synth = Synthesizer(url="", worker_token="tok", data_dir=tmp_path, per_minute=10, chat_per_minute=10)
    server, base = serve(synth)
    try:
        args = ["--server", base, "--ollama", llm, "--model", "qwen-test", "--note-model", "causal-test"]
        assert synth_worker.main(args + ["--check"]) == 0
        assert synth_worker.main(args[:-1] + ["not-installed", "--check"]) == 1
        threading.Thread(target=synth_worker.main, args=(args,), daemon=True).start()
        for _ in range(100):
            if synth.worker_online():
                break
            time.sleep(0.05)
        assert httpx.get(base + "/api/synthesis/status").json()["models"] == {"note": "causal-test", "chat": "qwen-test"}
        ev = read_events(base)
        assert ev[1]["model"] == "causal-test" and FakeLLM.seen[-1]["model"] == "causal-test"
        ev = read_chat(base, {"messages": [{"role": "user", "content": "Explain the score"}], "context": CTX})
        assert ev[1]["model"] == "qwen-test" and FakeLLM.seen[-1]["model"] == "qwen-test" and ev[-1]["type"] == "done"
    finally:
        server.should_exit = True

    monkeypatch.setenv("SYNTH_NOTE_MODEL", "causal-test")
    direct = Synthesizer(url=llm, model="qwen-test", worker_token="", data_dir=tmp_path)
    server, base = serve(direct)
    try:
        assert read_events(base)[1]["model"] == "causal-test" and FakeLLM.seen[-1]["model"] == "causal-test"
        ev = read_chat(base, {"messages": [{"role": "user", "content": "hi"}], "context": {}})
        assert ev[1]["model"] == "qwen-test" and FakeLLM.seen[-1]["model"] == "qwen-test"
    finally:
        server.should_exit = True
