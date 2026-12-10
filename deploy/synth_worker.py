#!/usr/bin/env python3
"""Runs on the MSI: takes AI-synthesis requests from the terminal server and answers them with the local LLM.

It only makes outgoing connections (to the server and to Ollama on this machine), so no port has to be opened and it
works on any network. Python 3.8+ standard library only: copy this file and llm_stream.py into one folder.

    set SYNTH_WORKER_TOKEN=<the same value as on the server>          (Windows; macOS/Linux: export ...)
    python synth_worker.py --server https://terminal.brahmanda.com.au --model qwen2.5:7b-instruct --check
    python synth_worker.py --server https://terminal.brahmanda.com.au --model qwen2.5:7b-instruct

--check tests Ollama and the server login, then exits. Leave the second command running; Ctrl+C stops it.

A different model per task (e.g. your own fine-tuned Qwen for the analyst note, the base model for the chat):
    python synth_worker.py --model qwen2.5:7b-instruct --note-model brahmanda-causal
    (or set SYNTH_NOTE_MODEL / SYNTH_CHAT_MODEL; each defaults to --model)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_stream import LLMError, ping, stream_chat  # noqa: E402

FLUSH_S = 0.4          # send the answer to the server in pieces at most this often


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Server:
    def __init__(self, base: str, token: str):
        self.base, self.token = base.rstrip("/"), token

    def call(self, method: str, path: str, body: dict = None, timeout: float = 40):
        req = urllib.request.Request(self.base + path, method=method,
                                     data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json",
                                              "User-Agent": "brahmanda-synth-worker/1"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)


def answer(server: Server, job: dict, a) -> None:
    jid, t0, buf, last, sent = job["id"], time.monotonic(), "", time.monotonic(), 0

    def push(done=False, error=None):
        nonlocal buf, last, sent
        server.call("POST", f"/api/synth/worker/result/{jid}", {"text": buf, "done": done, "error": error}, timeout=20)
        sent += len(buf)
        buf, last = "", time.monotonic()

    try:
        model = task_model(a, job.get("task"))
        for piece in stream_chat(a.ollama, model, job["messages"], a.api, None, a.timeout,
                                 int(job.get("max_tokens") or 700), num_ctx=job.get("num_ctx")):
            buf += piece
            if time.monotonic() - last >= FLUSH_S:
                push()
        push(done=True)
        log(f"answered {jid[:8]} ({job.get('task') or 'note'}, {model}): {sent} characters in {time.monotonic() - t0:.1f}s")
    except urllib.error.HTTPError as e:
        if e.code == 410:
            log(f"request {jid[:8]} was cancelled by the visitor; stopped")
        else:
            raise
    except LLMError as e:
        log(f"LLM error on {jid[:8]}: {e}")
        try:
            push(error=str(e)[:400])
        except urllib.error.URLError:
            pass


def task_model(a, task) -> str:
    return {"note": a.note_model, "chat": a.chat_model}.get(task or "note") or a.model


def poll_query(a, wait) -> str:
    q = {"model": a.model, "note_model": task_model(a, "note"), "chat_model": task_model(a, "chat"), "wait": wait}
    return urllib.parse.urlencode(q)


def check(server: Server, a) -> int:
    ok = True
    try:
        models = ping(a.ollama, a.api)
        log(f"local LLM at {a.ollama}: {len(models)} model(s): {', '.join(models[:8]) or '-'}")
        uses = {}
        for task in ("note", "chat"):
            uses.setdefault(task_model(a, task), []).append(task)
        for m, tasks in uses.items():
            if a.api == "ollama" and m not in models:
                log(f"  ✗ {m} ({' + '.join(tasks)}) is not installed. Run:  ollama pull {m}   (or ollama create for your own model)")
                ok = False
                continue
            text = "".join(stream_chat(a.ollama, m, [{"role": "user", "content": "Reply with the word ready."}],
                                       a.api, None, a.timeout, 10))
            log(f"  ✓ {m} ({' + '.join(tasks)}) answers: {text.strip()[:40]!r}")
    except LLMError as e:
        log(f"  ✗ {e}\n    Is Ollama running? (start the Ollama app, or run: ollama serve)")
        ok = False
    try:
        st, _ = server.call("GET", f"/api/synth/worker/next?{poll_query(a, 1)}", timeout=15)
        log(f"server {server.base}: login ok ({'a request was waiting' if st == 200 else 'no requests waiting'})")
    except urllib.error.HTTPError as e:
        log(f"  ✗ server answered {e.code}: " + {401: "the token does not match SYNTH_WORKER_TOKEN on the server",
                                                 503: "SYNTH_WORKER_TOKEN is not set on the server",
                                                 404: "this server has no synthesis routes yet (redeploy it)"}
            .get(e.code, e.read().decode("utf-8", "replace")[:200]))
        ok = False
    except urllib.error.URLError as e:
        log(f"  ✗ cannot reach {server.base}: {e.reason}")
        ok = False
    log("all good" if ok else "fix the ✗ items above, then run --check again")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AI-synthesis worker for the Brahmanda terminal")
    ap.add_argument("--server", default=os.environ.get("SYNTH_SERVER", "https://terminal.brahmanda.com.au"))
    ap.add_argument("--model", default=os.environ.get("SYNTH_MODEL", "qwen2.5:7b-instruct"), help="model for every task")
    ap.add_argument("--note-model", default=os.environ.get("SYNTH_NOTE_MODEL", ""), help="model for the analyst note")
    ap.add_argument("--chat-model", default=os.environ.get("SYNTH_CHAT_MODEL", ""), help="model for the chat")
    ap.add_argument("--ollama", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
                    help="the local LLM server (Ollama, or an OpenAI-compatible one with --api openai)")
    ap.add_argument("--api", choices=["ollama", "openai"], default=os.environ.get("SYNTH_API", "ollama"))
    ap.add_argument("--timeout", type=float, default=180, help="seconds to wait for the model's first words")
    ap.add_argument("--check", action="store_true", help="test the setup and exit")
    a = ap.parse_args(argv)
    token = os.environ.get("SYNTH_WORKER_TOKEN", "")
    if not token:
        log("Set SYNTH_WORKER_TOKEN first (the same value as on the server).")
        return 2
    server = Server(a.server, token)
    if a.check:
        return check(server, a)

    log(f"worker started: note={task_model(a, 'note')} chat={task_model(a, 'chat')} via {a.ollama} -> {server.base}"
        "  (Ctrl+C to stop)")
    backoff, was_ok, wait = 1, None, 1          # the first call returns at once, so "connected" shows straight away
    while True:
        try:
            st, job = server.call("GET", f"/api/synth/worker/next?{poll_query(a, wait)}", timeout=40)
            wait = 25
            if was_ok is not True:
                log("connected; waiting for requests")
            was_ok, backoff = True, 1
            if st == 200 and job:
                log(f"request {job['id'][:8]}: writing a note")
                answer(server, job, a)
        except KeyboardInterrupt:
            log("stopped")
            return 0
        except urllib.error.HTTPError as e:
            if e.code in (401, 503):
                log(f"server refused the worker ({e.code}): check SYNTH_WORKER_TOKEN on both sides")
                return 1
            was_ok = False
            log(f"server error {e.code}; retrying in {backoff}s")
            time.sleep(backoff); backoff = min(backoff * 2, 60)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if was_ok is not False:
                log(f"lost the server ({getattr(e, 'reason', e)}); retrying with backoff up to 60s")
            was_ok = False
            time.sleep(backoff); backoff = min(backoff * 2, 60)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("stopped")
