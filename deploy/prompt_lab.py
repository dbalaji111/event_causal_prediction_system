#!/usr/bin/env python3
"""Prompt lab: try the terminal's AI-synthesis prompt on your own models before (or instead of) going live.

It takes a real event from the dashboard snapshot, builds exactly the input the live terminal sends, shows the prompt,
runs it on one or more models, and reports speed and any numbers the model made up. Standard library only; run it on
the machine with Ollama (the MSI), from the repo's deploy/ folder.

    python prompt_lab.py --list fed                          # find events whose headline mentions "fed"
    python prompt_lab.py --event 12 --show-prompt            # run event #12 on the default model
    python prompt_lab.py --event "safe-haven" --model qwen2.5:7b-instruct,llama3.1:8b --save compare.md
    python prompt_lab.py --random 3 --model qwen3:8b         # three random events
    python prompt_lab.py --event 12 --template my_prompt.txt # your own wording; put {facts} where the numbers go
    python prompt_lab.py --event 12 --system "You are a terse risk manager."
    python prompt_lab.py --facts my_event.json               # your own numbers (same fields as POST /api/synthesis)

--ollama http://192.168.1.20:11434 points at Ollama on another machine; --api openai for LM Studio, llama.cpp, vLLM.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_stream import LLMError, ping, stream_chat  # noqa: E402
from synth_prompt import DEFAULT_TEMPLATE, SYSTEM, build_prompt, facts_from_event, numbers_not_in_input  # noqa: E402

SNAPSHOT = HERE.parent / "redflag_market_kit" / "static_snapshot.json"


def title(e: dict) -> str:
    lines = [l.strip() for l in str(e.get("text") or "").split("\n") if l.strip()]
    lines = [l for l in lines if not (l[:1] in "Jj" and l[1:].isalnum() and len(l) > 20)]
    return (lines[0] if lines else "")[:110]


def pick(events: list, which: str) -> list:
    if which.isdigit():
        i = int(which)
        if not 0 <= i < len(events):
            raise SystemExit(f"--event must be 0..{len(events) - 1}")
        return [i]
    hits = [i for i, e in enumerate(events) if which.lower() in str(e.get("text") or "").lower()]
    if not hits:
        raise SystemExit(f"no event headline contains {which!r}; try --list {which.split()[0]}")
    return hits[:1]


def run_one(a, model: str, system: str, prompt: str) -> dict:
    print(f"\n── {model} " + "─" * max(4, 60 - len(model)), flush=True)
    t0, first, text = time.monotonic(), None, ""
    try:
        for piece in stream_chat(a.ollama, model, [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                                 a.api, None, a.timeout, a.max_tokens, a.temperature):
            if first is None:
                first = time.monotonic() - t0
            text += piece
            print(piece, end="", flush=True)
    except LLMError as e:
        print(f"\n✗ {e}")
        return {"model": model, "error": str(e)}
    total = time.monotonic() - t0
    words = len(text.split())
    made_up = numbers_not_in_input(text, prompt)
    print(f"\n\n  {words} words · first words after {first or total:.1f}s · {total:.1f}s total"
          f" · {words / max(total - (first or 0), 0.1):.0f} words/s")
    print("  numbers not in the input: " + (", ".join(made_up) if made_up else "none ✓"))
    if not 200 <= words <= 400:
        print(f"  length: {words} words (asked for 250-350)")
    return {"model": model, "text": text, "words": words, "first_s": round(first or total, 1), "total_s": round(total, 1),
            "made_up": made_up}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 2)[2])
    ap.add_argument("--snapshot", default=str(SNAPSHOT), help="the dashboard's static_snapshot.json")
    ap.add_argument("--list", nargs="?", const="", metavar="TEXT", help="list events (optionally only those containing TEXT)")
    ap.add_argument("--event", help="event number from --list, or text to search for in headlines")
    ap.add_argument("--random", type=int, metavar="N", help="N random events")
    ap.add_argument("--facts", help="a JSON file with your own input instead of a snapshot event")
    ap.add_argument("--model", default="qwen2.5:7b-instruct", help="one model, or several separated by commas")
    ap.add_argument("--ollama", default="http://localhost:11434")
    ap.add_argument("--api", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--template", help="a text file with your own prompt; {facts} marks where the numbers go")
    ap.add_argument("--system", help="your own system message (text, or @file.txt)")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--show-prompt", action="store_true", help="print the system message and prompt first")
    ap.add_argument("--save", help="write the prompt and every answer to this Markdown file")
    a = ap.parse_args(argv)

    snap = json.loads(Path(a.snapshot).read_text(encoding="utf-8")) if not a.facts or a.list is not None else None
    events = snap["events"] if snap else []
    if a.list is not None:
        for i, e in enumerate(events):
            if a.list.lower() in str(e.get("text") or "").lower():
                print(f"{i:4d}  {e['date'][:10]}  {(e.get('score') or {}).get('event_type', ''):22.22s}  {title(e)}")
        return 0

    if a.facts:
        cases = [("your facts file", json.loads(Path(a.facts).read_text(encoding="utf-8")))]
    else:
        labels = (snap.get("market") or {}).get("severity_labels")
        idx = (random.sample(range(len(events)), min(a.random, len(events))) if a.random
               else pick(events, a.event) if a.event else [len(events) - 1])
        cases = [(f"event #{i} · {events[i]['date'][:10]} · {title(events[i])}", facts_from_event(events[i], labels)) for i in idx]

    template = Path(a.template).read_text(encoding="utf-8") if a.template else DEFAULT_TEMPLATE
    if "{facts}" not in template:
        raise SystemExit("the template has no {facts} placeholder, so the model would get no numbers")
    system = (Path(a.system[1:]).read_text(encoding="utf-8") if a.system and a.system.startswith("@") else a.system) or SYSTEM
    models = [m.strip() for m in a.model.split(",") if m.strip()]
    try:
        have = ping(a.ollama, a.api)
        missing = [m for m in models if a.api == "ollama" and m not in have]
        if missing:
            print(f"Not installed on {a.ollama}: {', '.join(missing)}. Installed: {', '.join(have) or 'none'}")
            print("Install with:  ollama pull " + missing[0])
            return 1
    except LLMError as e:
        print(f"✗ {e}\n  Is Ollama running? (start the Ollama app, or: ollama serve)")
        return 1

    report = [f"# Prompt lab · {time.strftime('%Y-%m-%d %H:%M')}", "", f"System message:\n\n> {system}", ""]
    for label, facts in cases:
        prompt = build_prompt(facts, template)
        print(f"\n══ {label}")
        if a.show_prompt:
            print(f"\n[system]\n{system}\n\n[prompt]\n{prompt}")
        report += [f"## {label}", "", "```", prompt, "```", ""]
        for m in models:
            r = run_one(a, m, system, prompt)
            report += [f"### {m}", ""]
            if "error" in r:
                report += [f"Error: {r['error']}", ""]
            else:
                report += [r["text"].strip(), "",
                           f"*{r['words']} words · first words {r['first_s']}s · total {r['total_s']}s · numbers not in "
                           f"the input: {', '.join(r['made_up']) or 'none'}*", ""]
    if a.save:
        Path(a.save).write_text("\n".join(report), encoding="utf-8")
        print(f"\nSaved to {a.save}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nstopped")
