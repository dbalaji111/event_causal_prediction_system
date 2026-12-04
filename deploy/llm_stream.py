"""Streams a chat answer from a local LLM server. Standard library only, so the MSI worker needs nothing installed.

Two APIs:
    ollama   POST {url}/api/chat                 (Ollama, the default)
    openai   POST {url}/v1/chat/completions      (LM Studio, llama.cpp server, vLLM, text-generation-webui ...)
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator, Optional


class LLMError(RuntimeError):
    pass


def _post(url: str, body: dict, token: Optional[str], timeout: float):
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise LLMError(f"{url} answered {e.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise LLMError(f"cannot reach {url}: {getattr(e, 'reason', e)}") from None


def stream_chat(base_url: str, model: str, messages: list, api: str = "ollama", token: Optional[str] = None,
                timeout: float = 180.0, max_tokens: int = 700, temperature: float = 0.3,
                num_ctx: Optional[int] = None) -> Iterator[str]:
    """Yields pieces of the answer as they arrive. `timeout` is the longest wait for any single piece
    (the first one includes loading the model into memory). `num_ctx` sets Ollama's context window: its default
    (2-4k tokens) silently cuts long inputs from the front, which would drop the instructions."""
    base = base_url.rstrip("/")
    if api == "openai":
        url = base + ("" if base.endswith("/v1") else "/v1") + "/chat/completions"
        body = {"model": model, "messages": messages, "stream": True, "max_tokens": max_tokens, "temperature": temperature}
        raw = _openai_pieces(_post(url, body, token, timeout))
    else:
        url = base + "/api/chat"
        body = {"model": model, "messages": messages, "stream": True, "think": False,
                "options": {"temperature": temperature, "num_predict": max_tokens, **({"num_ctx": num_ctx} if num_ctx else {})}}
        try:
            resp = _post(url, body, token, timeout)
        except LLMError as e:
            if "think" not in str(e).lower():
                raise
            body.pop("think")          # older Ollama, or a model without a thinking switch
            resp = _post(url, body, token, timeout)
        raw = _ollama_pieces(resp)
    yield from strip_thinking(raw)


def _ollama_pieces(resp) -> Iterator[str]:
    with resp:
        try:
            for line in resp:
                if not line.strip():
                    continue
                msg = json.loads(line)
                if msg.get("error"):
                    raise LLMError(str(msg["error"]))
                piece = (msg.get("message") or {}).get("content") or ""
                if piece:
                    yield piece
                if msg.get("done"):
                    return
        except (TimeoutError, OSError) as e:
            raise LLMError(f"the model stopped answering: {e}") from None


def _openai_pieces(resp) -> Iterator[str]:
    with resp:
        try:
            for line in resp:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                msg = json.loads(data)
                if msg.get("error"):
                    raise LLMError(str(msg["error"]))
                for ch in msg.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        yield piece
        except (TimeoutError, OSError) as e:
            raise LLMError(f"the model stopped answering: {e}") from None


_OPEN, _CLOSE = "<think>", "</think>"


def strip_thinking(pieces: Iterator[str]) -> Iterator[str]:
    """Drops <think>...</think> blocks (Qwen3, DeepSeek-R1) even when the tags are split across pieces."""
    buf, inside = "", False
    for piece in pieces:
        buf += piece
        while True:
            if inside:
                k = buf.find(_CLOSE)
                if k < 0:
                    buf = buf[-len(_CLOSE):]
                    break
                buf, inside = buf[k + len(_CLOSE):].lstrip(), False
            else:
                k = buf.find(_OPEN)
                if k >= 0:
                    if k:
                        yield buf[:k]
                    buf, inside = buf[k + len(_OPEN):], True
                    continue
                keep = _partial_tag(buf)       # hold back a possible start of "<think>"
                if len(buf) > keep:
                    yield buf[:len(buf) - keep]
                    buf = buf[len(buf) - keep:]
                break
    if buf and not inside:
        yield buf


def _partial_tag(s: str) -> int:
    for n in range(min(len(_OPEN) - 1, len(s)), 0, -1):
        if _OPEN.startswith(s[-n:]):
            return n
    return 0


def ping(base_url: str, api: str = "ollama", token: Optional[str] = None, timeout: float = 4.0) -> list:
    """Lists the models the server has; raises LLMError when it cannot be reached."""
    base = base_url.rstrip("/")
    url = base + ("/api/tags" if api == "ollama" else ("" if base.endswith("/v1") else "/v1") + "/models")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise LLMError(f"{url} answered {e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        raise LLMError(f"cannot reach {url}: {getattr(e, 'reason', e)}") from None
    items = data.get("models") if api == "ollama" else data.get("data")
    return [m.get("name") or m.get("model") or m.get("id") for m in items or []]

