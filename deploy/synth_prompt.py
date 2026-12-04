"""The AI-synthesis prompt, shared by the server (synthesis.py) and the prompt lab (prompt_lab.py).
Standard library only. `facts` is the dict the dashboard sends to POST /api/synthesis."""
from __future__ import annotations

import re
from typing import Optional

SYSTEM = ("You are a commodities (gold/XAU) markets analyst. You write concise analyst notes from the numbers you are "
          "given. Never invent numbers, dates or events that are not in the input. Be direct about uncertainty, thin "
          "data and approximations. Plain prose, no headings, no bullet lists.")

INSTRUCTIONS = (
    "Write one flowing narrative: what the event is, what historical precedent it echoes and whether that history "
    "says fade the first reaction or follow it, the realistic range of outcomes at each horizon and how it changes "
    "over time, and what that implies for how a trader should act. Use only the numbers above.")

# A custom template (prompt_lab.py --template) is plain text with {facts} where the numbers go.
DEFAULT_TEMPLATE = ("Write a 250-350 word analyst note on the retrieval-based analysis of one news event below.\n\n"
                    "{facts}\n\n" + INSTRUCTIONS)

OUTCOME_BUCKETS = [("Strong Down (< -5%)", lambda v: v < -5), ("Down", lambda v: -5 <= v < -1),
                   ("Flat (±1%)", lambda v: -1 <= v <= 1), ("Up", lambda v: 1 < v <= 5), ("Strong Up (> 5%)", lambda v: v > 5)]


def _pct(x: float) -> str:
    return f"{x:+.1f}%"


def facts_block(f: dict) -> str:
    cone = []
    for h in ("7", "15", "30"):
        c = (f.get("cone") or {}).get(h)
        cone.append(f"{h}d: no estimate (too few analogues at this horizon)" if c is None else
                    f"{h}d: median {_pct(c['median'])}, P5 {_pct(c['p5'])}, P95 {_pct(c['p95'])}"
                    + (" (bimodal: two distinct scenarios)" if c.get("bimodal") else "")
                    + (" [empirical percentiles, not a full KDE posterior]" if c.get("approx") else ""))
    b = f.get("behaviour")
    beh = (f"{b['mode']}: {b['over']:.0%} of precedents faded (reversed), {b['under']:.0%} extended, "
           f"{b['agree']:.0%} agreed on the sign of the 15-day move" if b else "not computed")
    types = ", ".join(f"{t} ({n})" for t, n in (f.get("analogue_types") or {}).items()) or "-"
    outcomes = "\n".join(f"{k}: {n}" for k, n in (f.get("outcome_counts") or {}).items()) or "-"
    score = "-" if f.get("score") is None else round(f["score"])
    return (f"BASE EVENT:\n\"{f['headline']}\"\nType: {f.get('event_type') or '-'} · Severity: {f.get('severity') or '-'}\n\n"
            f"ANALOGUES: {f.get('n_analogues', 0)} historical headlines retrieved by embedding similarity.\n"
            f"By type: {types}\nBehaviour vs these analogues: {beh}\n\n"
            f"15-DAY OUTCOMES of those analogues (historical returns, bucketed):\n{outcomes}\n\n"
            "FORECAST CONE (KDE posterior over the analogues, or empirical percentiles where noted):\n"
            + "\n".join(cone) + "\n\n"
            f"COMPOSITE DECISION SCORE: {score}/100 ({f.get('label') or '-'}): {f.get('recommendation') or '-'}")


def build_prompt(f: dict, template: str = DEFAULT_TEMPLATE) -> str:
    return template.replace("{facts}", facts_block(f))


def _percentile(sorted_vals: list, p: float) -> float:
    k = (len(sorted_vals) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def facts_from_event(e: dict, severity_labels: Optional[dict] = None) -> dict:
    """What the dashboard sends for a feed event (resultFromEvent + renderBehavioural + buildSynthFacts)."""
    sc = e["score"]
    an = e.get("analogues") or []
    cone = {}
    for h in ("7", "15", "30"):
        c = (e.get("forecast_cone") or {}).get(h)
        if c:
            cone[h] = {"median": c["median"], "p5": c["p5"], "p95": c["p95"], "bimodal": bool(c.get("is_bimodal")), "approx": False}
        else:
            rs = sorted(a["r" + h] for a in an if a.get("r" + h) is not None)
            if len(rs) >= 5:
                cone[h] = {"median": _percentile(rs, 50), "p5": _percentile(rs, 5), "p95": _percentile(rs, 95),
                           "bimodal": False, "approx": True}
    top = an[:40]
    types: dict = {}
    for a in top:
        t = str(a.get("event_type") or "Other")[:60]
        types[t] = types.get(t, 0) + 1
    outcomes = {name: 0 for name, _ in OUTCOME_BUCKETS}
    for a in top:
        if a.get("r15") is not None:
            for name, test in OUTCOME_BUCKETS:
                if test(a["r15"]):
                    outcomes[name] += 1
                    break
    paths = [a for a in an if a.get("r7") is not None and a.get("r15") is not None]
    behaviour = None
    if paths:
        over = sum(abs(a["r7"]) > abs(a["r15"]) * 1.15 for a in paths)
        under = sum(abs(a["r15"]) > abs(a["r7"]) * 1.15 and not abs(a["r7"]) > abs(a["r15"]) * 1.15 for a in paths)
        up = sum(a["r15"] > 0 for a in paths)
        n = len(paths)
        o, u = over / n, under / n
        behaviour = {"mode": "FADE" if o > u * 1.15 else "FOLLOW" if u > o * 1.15 else "MIXED",
                     "over": o, "under": u, "agree": max(up, n - up) / n}
    comp = sc.get("composite") or {}
    return {
        "headline": str(e.get("text") or "")[:1000],
        "event_type": (sc.get("event_type") or e.get("event_type") or None),
        "severity": (severity_labels or {}).get(str(sc.get("severity"))) or None,
        "n_analogues": len(top), "analogue_types": types, "outcome_counts": outcomes, "behaviour": behaviour, "cone": cone,
        "score": comp.get("score"), "label": str(comp.get("label") or "").upper() or None,
        "recommendation": f"Ticket: {sc.get('action')} · Conviction: {comp.get('conviction')} · "
                          f"Behaviour: {(sc.get('behavioural') or {}).get('mode')}",
    }


_NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:[.,]\d+)?(?=%|\b)")


def numbers_not_in_input(answer: str, prompt: str) -> list:
    """Numbers in the answer that appear nowhere in the prompt (allowing rounding to the shown precision and the
    sign written as words, e.g. "down 3.5%"). A quick check for invented figures, not a proof."""
    def nums(text):
        out = []
        for m in _NUM.finditer(text):
            try:
                out.append((m.group(), float(m.group().replace("−", "-").replace(",", "."))))
            except ValueError:
                pass
        return out
    given = {abs(v) for _, v in nums(prompt)}
    given |= {round(v * 100) for v in given if v < 1}          # 0.6 written as 60%
    bad = []
    for raw, v in nums(answer):
        a = abs(v)
        if not any(abs(a - g) <= 0.051 or abs(a - round(g)) < 1e-9 for g in given) and raw not in bad:
            bad.append(raw)
    return bad
