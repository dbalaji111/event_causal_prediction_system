#!/usr/bin/env python3
"""
Causal chains with Bayesian link probabilities, drawn as Graphviz ellipses (the look of helliun/causal-chains).

Input: the cause/effect extraction already in scripts/causal_gold_articles_with_topics_bert.csv (gold_cause, gold_effect,
gold_general_embedding, assigned_topic_bert, Date).

Why not text similarity alone: matching event A's effect text to a later event B's cause text scores exactly as high when
B is EARLIER than A (checked on this data: the score distributions for "B after A" and "B before A" are the same to 3
decimals). So a similarity score says two events are about the same thing, not which led to which. The probabilities here
come from timing instead:

  1. Events are grouped into event types (k-means on the stored embeddings, or the BERT topics with --types bert).
  2. For every pair of types A -> B, over all days an A event occurred:
        forward   how often a B event followed within WINDOW days      k_f of n
        backward  how often a B event preceded it within WINDOW days    k_b of n
        base      how often any WINDOW-day stretch of the record contains a B event
  3. Bayesian estimate: P(B within WINDOW days | A) has a Beta prior centred on the base rate (worth PRIOR_STRENGTH
     observations, so a type seen a handful of times stays near the base rate) and is updated with k_f of n. The same
     is done for the backward rate. confidence = P(forward rate > backward rate AND > base rate), from posterior samples.
  4. A link A -> B is drawn when confidence >= --min-conf and the forward rate is above the base rate.

A chain multiplies the link probabilities along its path (each step assumed to depend only on the step before it). In the
page, a chain from a past event shows the events that actually followed (yellow) where one of the expected type occurred
in the window, and the expected type (white, dashed) where none did.

What this is and is not: it measures "B tends to come after A more than before it or by chance", which is necessary for
A causing B but not proof of it (a third event can drive both). With ~1,000 type pairs tested, about sum(1 - confidence)
of the drawn links are expected to be chance; the script prints that number.

    python causal_chain_bayes.py                              # 30 event types, 15-day window
    python causal_chain_bayes.py --types bert                 # the 7 BERT topics instead
    python causal_chain_bayes.py --window 30 --k 40 --event j000000020240501ek510002x
Outputs (in --out): causal_chains_bayes.html (open in a browser), type_links.csv, event_types.csv, type_graph.dot
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_causal_chains import _headline_or_snippet, load_events  # noqa: E402

VIZ_JS = "https://cdn.jsdelivr.net/npm/@viz-js/viz@3.7.0/lib/viz-standalone.js"
EXTRA_STOP = {"gold", "price", "prices", "said", "market", "markets", "increase", "increased", "demand", "investors",
              "higher", "rise", "rising", "led", "leading", "potential", "due", "ounce", "metal", "precious", "troy",
              "effect", "lead", "year", "just", "mr", "rose", "fell", "cents", "settle", "settled", "contract", "futures",
              "comex", "nymex", "division", "cause", "caused", "causing", "impact", "affect", "resulting", "result"}
_ID_LINE = re.compile(r"^[A-Za-z0-9]{20,}$")


def clean_title(headline, content) -> str:
    lines = [l.strip() for l in str(headline).split("\n") if l.strip()]
    lines = [l for l in lines if not _ID_LINE.match(l) and "....." not in l and len(l) >= 15]
    t = lines[0] if lines else "UNKNOWN"
    if t.upper() == "UNKNOWN":
        t = _headline_or_snippet("UNKNOWN", content)
    t = re.sub(r"^(EXCHANGE|REVIEW|MANSION|OFF DUTY|Markets & Finance|U\.S\. News)\s*(---|--)\s*", "", t)
    return re.sub(r"\s+", " ", t)[:140]


def event_types(df: pd.DataFrame, mode: str, k: int):
    if mode == "bert":
        names = sorted(df["assigned_topic_bert"].astype(str).unique())
        lab = df["assigned_topic_bert"].astype(str).map({n: i for i, n in enumerate(names)}).to_numpy()
        return lab, names
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    X = np.stack(df["gold_general_embedding"].map(lambda s: np.asarray(json.loads(s), dtype=np.float32)))
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    lab = KMeans(k, n_init=4, random_state=0).fit_predict(X)
    # name each type by words that are both common in it and much more common there than elsewhere
    from sklearn.feature_extraction.text import CountVectorizer
    text = df["gold_cause"].astype(str) + " " + df["gold_effect"].astype(str)
    cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | EXTRA_STOP), binary=True, min_df=15,
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b")
    B = cv.fit_transform(text).tocsc()
    vocab = np.array(cv.get_feature_names_out())
    f_all = np.asarray(B.mean(axis=0)).ravel()
    names = []
    for c in range(k):
        f_c = np.asarray(B[lab == c].mean(axis=0)).ravel()
        score = np.where(f_c > 0, f_c * np.log((f_c + 1e-9) / f_all), 0)
        names.append(" · ".join(vocab[np.argsort(-score)[:3]]))
    return lab, names


def type_links(day: np.ndarray, lab: np.ndarray, K: int, window: int, prior: float, samples: int, seed: int = 0):
    d0 = int(day.min())
    T = int(day.max()) - d0 + 1
    occ = np.zeros((K, T), bool)
    occ[lab, day - d0] = True
    cs = np.concatenate([np.zeros((K, 1), np.int64), occ.cumsum(1)], axis=1)

    def any_in(b, s, e):                       # does type b occur on any day s..e (offsets, inclusive)
        s = np.clip(s, 0, T); e = np.clip(e + 1, 0, T)
        return (cs[b, e] - cs[b, s]) > 0

    news_days = np.unique(day - d0)            # base rate over days the record has news, not calendar days
    news_days = news_days[(news_days >= window) & (news_days < T - window)]
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(K):
        da = np.unique(day[lab == a] - d0)
        da = da[(da >= window) & (da < T - window)]
        n = len(da)
        if n == 0:
            continue
        for b in range(K):
            if b == a:
                continue
            kf = int(any_in(b, da + 1, da + window).sum())
            kb = int(any_in(b, da - window, da - 1).sum())
            p0 = float(any_in(b, news_days + 1, news_days + window).mean())
            p0 = min(max(p0, 1e-3), 1 - 1e-3)
            a0, b0 = prior * p0, prior * (1 - p0)
            f = rng.beta(a0 + kf, b0 + n - kf, samples)
            bk = rng.beta(a0 + kb, b0 + n - kb, samples)
            pf = (a0 + kf) / (prior + n)
            lo, hi = np.quantile(f, [0.05, 0.95])
            rows.append({"a": a, "b": b, "n": n, "k_after": kf, "k_before": kb,
                         "p": round(pf, 4), "p_lo": round(float(lo), 4), "p_hi": round(float(hi), 4),
                         "p_before": round((a0 + kb) / (prior + n), 4), "base": round(p0, 4),
                         "lift": round(pf / p0, 3),
                         "conf": round(float(np.mean((f > bk) & (f > p0))), 4)})
    return pd.DataFrame(rows)


def dot_type_graph(links: pd.DataFrame, names, sizes, min_conf: float) -> str:
    kept = links[(links.conf >= min_conf) & (links.lift > 1)]
    used = sorted(set(kept.a) | set(kept.b))
    out = ['digraph G {', '  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.9;',
           '  node [shape=ellipse, style=filled, fillcolor="#ffe45c", color="#6b5a00", fontname="Helvetica", fontsize=11];',
           '  edge [color="#555555", fontname="Helvetica", fontsize=9];']
    for t in used:
        out.append(f'  t{t} [label="{_esc(names[t])}\\n({sizes[t]} events)"];')
    for r in kept.itertuples():
        out.append(f'  t{r.a} -> t{r.b} [label="P={r.p:.2f}\\nbase {r.base:.2f}", penwidth={min(4, 0.6 + 2 * (r.lift - 1)):.2f}];')
    out.append("}")
    return "\n".join(out)


def _esc(s: str) -> str:
    return str(s).replace("\\", "\\\\").replace('"', '\\"')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--types", choices=["kmeans", "bert"], default="kmeans", help="how events are grouped into types")
    ap.add_argument("--k", type=int, default=30, help="number of event types for kmeans")
    ap.add_argument("--window", type=int, default=15, help="days after (and before) an event that count as 'followed'")
    ap.add_argument("--prior-strength", type=float, default=20.0, help="Beta prior weight, in observations")
    ap.add_argument("--min-conf", type=float, default=0.9, help="draw a link at or above this confidence")
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--event", help="Doc_ID the page opens on (default: the latest event)")
    ap.add_argument("--out", default=str(HERE / "causal_bayes_output"))
    a = ap.parse_args(argv)

    df = load_events()
    day = df["Date"].values.astype("datetime64[D]").astype(np.int64)
    print(f"{len(df)} events, {df.Date.min().date()} to {df.Date.max().date()}")
    lab, names = event_types(df, a.types, a.k)
    K = len(names)
    sizes = np.bincount(lab, minlength=K)
    links = type_links(day, lab, K, a.window, a.prior_strength, a.samples)
    kept = links[(links.conf >= a.min_conf) & (links.lift > 1)]
    print(f"{K} event types; {len(kept)} of {len(links)} type links drawn (confidence >= {a.min_conf}); "
          f"about {float((1 - kept.conf).sum()):.1f} of those expected to be chance")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    titles = [clean_title(h, c) for h, c in zip(df["Headline"], df["Content"])]
    types_df = pd.DataFrame({"type": range(K), "label": names, "n_events": sizes,
                             "example": [titles[int(np.flatnonzero(lab == t)[-1])] if sizes[t] else "" for t in range(K)]})
    types_df.to_csv(out / "event_types.csv", index=False)
    links.assign(a_label=links.a.map(dict(enumerate(names))), b_label=links.b.map(dict(enumerate(names)))) \
         .sort_values(["conf", "lift"], ascending=False).to_csv(out / "type_links.csv", index=False)
    dot = dot_type_graph(links, names, sizes, a.min_conf)
    (out / "type_graph.dot").write_text(dot, encoding="utf-8")
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", str(out / "type_graph.dot"), "-o", str(out / "type_graph.png")], check=False)

    start = a.event if a.event in set(df["Doc_ID"]) else df["Doc_ID"].iloc[-1]
    if a.event and a.event != start:
        print(f"--event {a.event} not found; opening on the latest event")
    data = {
        "meta": {"window": a.window, "types_mode": a.types, "prior": a.prior_strength, "min_conf": a.min_conf,
                 "start": start, "n_tests": len(links), "first": str(df.Date.min().date()), "last": str(df.Date.max().date())},
        "types": [{"label": n, "n": int(s)} for n, s in zip(names, sizes)],
        "links": links[links.lift > 1][["a", "b", "n", "k_after", "k_before", "p", "p_lo", "p_hi", "p_before", "base", "lift", "conf"]]
                 .to_dict("list"),
        "events": {"id": df["Doc_ID"].tolist(), "day": day.tolist(), "type": lab.tolist(), "title": titles,
                   "cause": df["gold_cause"].astype(str).str.slice(0, 260).tolist(),
                   "effect": df["gold_effect"].astype(str).str.slice(0, 260).tolist()},
    }
    tpl = (HERE / "causal_chains_bayes_template.html").read_text(encoding="utf-8")
    html = tpl.replace("__VIZ_JS__", VIZ_JS).replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    (out / "causal_chains_bayes.html").write_text(html, encoding="utf-8")
    print(f"wrote {out / 'causal_chains_bayes.html'} ({(out / 'causal_chains_bayes.html').stat().st_size / 1e6:.1f} MB), "
          f"type_links.csv, event_types.csv, type_graph.dot")
    top = kept.sort_values("lift", ascending=False).head(8)
    for r in top.itertuples():
        print(f"  {names[r.a][:34]:34s} -> {names[r.b][:34]:34s}  P={r.p:.2f} (base {r.base:.2f}, before {r.p_before:.2f})  conf {r.conf:.0%}")


if __name__ == "__main__":
    main()
