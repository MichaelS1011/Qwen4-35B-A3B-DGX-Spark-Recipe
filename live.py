#!/usr/bin/env python3
"""Live-Decode-Test gegen llama-server: zeigt tok/s waehrend der Generierung.

    python3 live.py [prompt] [--temp 0.0] [--max 400] [--jsonl out.jsonl]

Gibt den Text live aus, nach jeder fertigen Zeile eine Statuszeile mit
Token-Zahl und aktueller Rate, am Ende eine Zusammenfassung.
"""
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get("SPARK_URL", "http://spark-c2fb:8000/v1/chat/completions")
MODEL = os.environ.get("SPARK_MODEL", "Qwen4-35B-A3B")

DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
BOLD = "\033[1m"
RESET = "\033[0m"


def main():
    args = [a for a in sys.argv[1:]]
    prompt = None
    temp = 0.0
    maxtok = 400
    jsonl = None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--temp":
            temp = float(args[i + 1]); i += 2
        elif a == "--max":
            maxtok = int(args[i + 1]); i += 2
        elif a == "--jsonl":
            jsonl = args[i + 1]; i += 2
        else:
            prompt = a; i += 1
    if prompt is None:
        prompt = ("Write a Python function merge_intervals(intervals) that merges "
                  "all overlapping intervals. Include a docstring, type hints and "
                  "three unit tests. Output only the code, no explanation.")

    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": maxtok,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )

    t0 = time.time()
    t_first = None
    n = 0
    buf = []
    events = []
    line_start = time.time()

    def rate():
        if not t_first or n < 2:
            return 0.0
        el = time.time() - t_first
        return (n - 1) / el if el > 0 else 0.0

    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except json.JSONDecodeError:
                continue
            ch = d.get("choices") or []
            if not ch:
                continue
            piece = (ch[0].get("delta") or {}).get("content") or ""
            if not piece:
                continue
            if t_first is None:
                t_first = time.time()
                sys.stdout.write("\n" + DIM + "--- stream beginnt ---" + RESET + "\n\n")
            n += 1
            events.append({"t": round(time.time() - t0, 4), "tok": piece})
            sys.stdout.write(piece)
            sys.stdout.flush()
            if "\n" in piece:
                total = time.time() - t0
                sys.stdout.write(
                    "%s  [%2d tok · %5.1f tok/s · %4.1f s]%s\n"
                    % (CYAN, n, rate(), total, RESET)
                )
                sys.stdout.flush()
                line_start = time.time()

    t_end = time.time()
    total = t_end - t0
    dec = (t_end - t_first) if t_first else total
    tps = (n - 1) / dec if dec > 0 else 0.0

    print("\n" + BOLD + "=" * 46 + RESET)
    print("%s  %d Token in %.2f s Decode  =  %.1f tok/s%s"
          % (GREEN + BOLD, n, dec, tps, RESET))
    print("%s  TTFT %.2f s · gesamt %.2f s · temp %.1f · max %d%s"
          % (DIM, (t_first - t0) if t_first else 0, total, temp, maxtok, RESET))
    print(BOLD + "=" * 46 + RESET)

    if jsonl:
        with open(jsonl, "w") as f:
            json.dump({"prompt": prompt, "temp": temp, "max": maxtok,
                       "tokens": n, "ttft": round(t_first - t0, 4) if t_first else 0,
                       "decode_s": round(dec, 4), "tps": round(tps, 2),
                       "events": events}, f)
        print(DIM + "  rohdaten -> " + jsonl + RESET)


if __name__ == "__main__":
    main()
