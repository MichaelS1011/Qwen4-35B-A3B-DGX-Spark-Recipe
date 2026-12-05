#!/usr/bin/env python3
"""Measure the drafter A/B: one prompt per call, waits for a free lane.

    python3 bench_drafter.py code
    python3 bench_drafter.py prose

Run the same command once per server configuration (MTP vs DFlash2, different
p_min) and compare. temperature=0 and a fixed max_tokens keep the comparison
honest; the prompt text never changes. Restart the server between
configurations, not between calls.

The script reads the server log for the draft-acceptance line of this request,
so the log path below has to match your unit.
"""
import json
import pathlib
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
METRICS = "http://127.0.0.1:8000/metrics"
LOG = pathlib.Path.home() / "models/Qwen4-35B-A3B/server.log"

PROMPTS = {
    "code": ("Write a Python function merge_intervals(intervals) that merges all "
             "overlapping intervals. Include a docstring, type hints and three unit "
             "tests. Output only the code, no explanation."),
    "prose": ("Describe in five paragraphs how fog forms over a mountain lake at dawn. "
              "Only prose, no lists, no headings."),
}


def wait_for_lane(max_s=180):
    """Block until no request is processing and none is queued."""
    for _ in range(max_s // 3):
        try:
            m = urllib.request.urlopen(METRICS, timeout=3).read().decode()
        except Exception:
            time.sleep(3)
            continue
        p = d = 0
        for line in m.splitlines():
            if line.startswith("llamacpp:requests_processing"):
                p = float(line.split()[-1])
            if line.startswith("llamacpp:requests_deferred"):
                d = float(line.split()[-1])
        if p == 0 and d == 0:
            return True
        time.sleep(3)
    return False


def read_from(offset):
    """Read only the bytes appended since `offset`."""
    try:
        with LOG.open("r", errors="replace") as f:
            f.seek(offset)
            return f.read()
    except OSError:
        return ""


def log_offset():
    try:
        return LOG.stat().st_size
    except OSError:
        return 0


def acceptance_since(offset, wait_s=10):
    """Poll the log for an acceptance line, so we never print a stale value."""
    deadline = time.time() + wait_s
    while True:
        for line in read_from(offset).splitlines():
            if "draft acceptance" in line:
                return line.split("draft acceptance =", 1)[1].strip()
        if time.time() >= deadline:
            return "n/a"
        time.sleep(0.5)


def main():
    kind = (sys.argv[1] if len(sys.argv) > 1 else "").lower()
    if kind not in PROMPTS:
        print("usage: bench_drafter.py code|prose")
        return 1
    if not wait_for_lane():
        print("lane busy, skipped")
        return 2

    offset = log_offset()
    body = {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": PROMPTS[kind]}],
        "max_tokens": 400,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    wall = time.time() - t
    tm = d.get("timings", {})
    print("%-5s %6.1f tok/s  %4d tok  %5.1f s  acc %s"
          % (kind, tm.get("predicted_per_second", 0),
             d["usage"]["completion_tokens"], wall,
             acceptance_since(offset)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
