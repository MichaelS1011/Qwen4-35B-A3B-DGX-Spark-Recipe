#!/usr/bin/env python3
"""N gleichzeitige Agent-Turns: zeigt, ob Subagenten wirklich parallel laufen.

    python3 bench_concurrent.py 3

Jeder Request ist ein eigener ~87k-Agentenverlauf (Code oder Analyse). Gemeldet
werden Prefill, Decode, Gesamtzeit und die Wartezeit vor dem ersten Token -
letztere ist das, was ein Subagent als Haengen erlebt.
"""
import json
import os
import random
import string
import sys
import threading
import time
import urllib.request

from bench_agent import (REQUESTS, TOOLS, acceptance_since, build_messages,
                         log_offset, wait_for_lane)

URL = "http://127.0.0.1:%d/v1/chat/completions" \
      % int(os.environ.get("BENCH_PORT", "8000"))


def one(i, kind, barrier, out):
    msgs = build_messages(215000, seed=100 + i)
    msgs.append({"role": "user", "content": REQUESTS[kind]})
    nonce = "".join(random.choice(string.ascii_uppercase) for _ in range(24))
    msgs[0]["content"] += " Session %s." % nonce
    body = {"model": "Qwen4-35B-A3B", "messages": msgs, "tools": TOOLS,
            "max_tokens": 400, "temperature": 0.0,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    barrier.wait()
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=3600))
    wall = time.time() - t
    tm = d.get("timings", {})
    pre = tm.get("prompt_ms", 0) / 1000.0
    gen = tm.get("predicted_ms", 0) / 1000.0
    out[i] = {"kind": kind, "prompt": d["usage"]["prompt_tokens"],
              "prefill_s": pre, "decode": tm.get("predicted_per_second", 0),
              "gen_s": gen, "wall": wall, "wait": max(0.0, wall - pre - gen),
              "tok": d["usage"]["completion_tokens"]}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    kinds = ["code", "analysis", "code", "analysis"]
    if not wait_for_lane(1800):
        print("keine freie Lane", flush=True)
        return 2
    offset = log_offset()
    out = [None] * n
    barrier = threading.Barrier(n)
    threads = [threading.Thread(target=one, args=(i, kinds[i % 4], barrier, out))
               for i in range(n)]
    t = time.time()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    total = time.time() - t
    for i, r in enumerate(out):
        print("#%d %-8s prompt %6d  prefill %5.1f s  decode %5.1f tok/s  "
              "gen %5.1f s  wall %6.1f s  warte %5.1f s"
              % (i + 1, r["kind"], r["prompt"], r["prefill_s"], r["decode"],
                 r["gen_s"], r["wall"], r["wait"]), flush=True)
    toks = sum(r["tok"] for r in out)
    print("TOTAL %d Requests  %.1f s Wandzeit  %.1f tok/s aggregiert  "
          "max Wartezeit %.1f s"
          % (n, total, toks / total, max(r["wait"] for r in out)), flush=True)
    time.sleep(1)
    print("acceptance:", acceptance_since(offset, wait_s=3), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
