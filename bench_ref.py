#!/usr/bin/env python3
"""Die zwei Referenz-Prompts, mit denen die Zahlen in §1 gemessen wurden.

    python3 bench_ref.py <port> code|prose [reps] [streams]

Ohne Port wird BENCH_PORT benutzt, sonst 8000. reps ist die Zahl der
Wiederholungen (Default 3, Median wird ausgegeben), streams die Zahl der
gleichzeitigen Anfragen (Default 1). Mit streams > 1 wird der Aggregat-Durchsatz
ueber alle Streams gemeldet - das sind die 150 tok/s aus §1.

400 Token, temperature=0, Denken aus. Die Prompts sind bewusst kurz und
identisch fuer alle Laeufe, damit die Zahlen zwischen Konfigurationen
vergleichbar bleiben.
"""
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() \
    else int(os.environ.get("BENCH_PORT", "8000"))
KIND = sys.argv[2] if len(sys.argv) > 2 else "code"
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
STREAMS = int(sys.argv[4]) if len(sys.argv) > 4 else 1

MODEL = os.environ.get("BENCH_MODEL", "Qwen4-35B-A3B")

PROMPTS = {
    "code": ("Write a Python function merge_intervals(intervals) that merges all "
             "overlapping intervals. Include a docstring, type hints and three unit "
             "tests. Output only the code, no explanation."),
    "prose": ("Describe in five paragraphs how fog forms over a mountain lake at dawn. "
              "Only prose, no lists, no headings."),
}

URL = "http://127.0.0.1:%d/v1/chat/completions" % PORT


def one():
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPTS[KIND]}],
        "max_tokens": 400,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    t1 = time.time()
    tm = d.get("timings", {}) or {}
    dn = tm.get("draft_n") or 0
    ac = tm.get("draft_n_accepted") or 0
    return {
        "kind": KIND,
        "prompt_n": tm.get("prompt_n"),
        "prefill_tps": round(tm.get("prompt_per_second") or 0.0, 1),
        "predicted_n": tm.get("predicted_n"),
        "decode_tps": round(tm.get("predicted_per_second") or 0.0, 2),
        "draft_n": dn,
        "accept": ac,
        "accept_pct": round(100.0 * ac / dn, 1) if dn else None,
        "tok_per_step": round(tm["predicted_n"] / (tm["predicted_n"] - ac), 2)
        if tm.get("predicted_n") and ac and tm["predicted_n"] > ac else None,
        "wall_s": round(t1 - t0, 1),
    }


def concurrent(n):
    out = [None] * n

    def worker(i):
        try:
            out[i] = one()
        except Exception as e:  # noqa: BLE001
            out[i] = {"error": repr(e)[:120]}

    th = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out


if STREAMS > 1:
    res = concurrent(STREAMS)
    ok = [r for r in res if r and r.get("decode_tps")]
    if not ok:
        print(json.dumps({"kind": KIND, "streams": STREAMS, "fehler": res}))
        raise SystemExit(1)
    total_tok = sum(r["predicted_n"] for r in ok)
    print(json.dumps({
        "kind": KIND, "streams": STREAMS,
        "aggregat_tps": round(total_tok / max(r["wall_s"] for r in ok), 2),
        "pro_stream": [r["decode_tps"] for r in ok],
        "accept_pct": [r["accept_pct"] for r in ok],
        "wall_s": [r["wall_s"] for r in ok],
    }))
else:
    rows = []
    for _ in range(REPS):
        r = one()
        rows.append(r)
        print(json.dumps(r))
    dec = [r["decode_tps"] for r in rows]
    print("=== %s: median %.2f tok/s (min %.2f, max %.2f), n=%d"
          % (KIND, statistics.median(dec), min(dec), max(dec), len(dec)))
