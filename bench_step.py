#!/usr/bin/env python3
"""Einzelne Messschritte fuer das GB10-Rezept. Immer genau ein Schritt pro Aufruf.

Aufruf: bench_step.py decode | prefill8 | prefill33 | cache | prefill86

Vor jedem Schritt wird gewartet, bis die Lane frei ist - Messungen sollen nie
mit echter Arbeit kollidieren.
"""
import json
import os
import random
import string
import sys
import time
import urllib.request

PORT = int(os.environ.get("BENCH_PORT", "8000"))
MODEL = os.environ.get("BENCH_MODEL", "Qwen4-35B-A3B")
URL = "http://127.0.0.1:%d/v1/chat/completions" % PORT
METRICS = "http://127.0.0.1:%d/metrics" % PORT
BASE = ("Der Schwarzwald ist ein Mittelgebirge in Baden-Wuerttemberg. "
        "Bad Liebenzell liegt im Nagoldtal, umgeben von Fichten, Wiesen und "
        "alten Fachwerkhaeusern. Im Winter liegt oft Schnee auf den Kuppen, "
        "im Sommer riecht der Wald nach Harz und warmem Gras. ")


def warte(max_s=180):
    """Blockiert, bis keine Anfrage mehr laeuft."""
    for _ in range(max_s // 3):
        try:
            m = urllib.request.urlopen(METRICS, timeout=3).read().decode()
        except Exception:
            time.sleep(3)
            continue
        p = d = 0
        for zeile in m.splitlines():
            if zeile.startswith("llamacpp:requests_processing"):
                p = float(zeile.split()[-1])
            if zeile.startswith("llamacpp:requests_deferred"):
                d = float(zeile.split()[-1])
        if p == 0 and d == 0:
            return True
        time.sleep(3)
    return False


def ask(messages, max_tokens, temperature=0.0, tools=None):
    body = {"model": MODEL, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    return d, time.time() - t


def decode():
    p = "Schreibe eine technische Erklaerung, wie ein Gated-DeltaNet-Layer funktioniert."
    d, wall = ask([{"role": "user", "content": p}], 300)
    tm = d.get("timings", {})
    print("DECODE 1 Stream   %6.1f tok/s   (%d tok in %.1f s)"
          % (tm.get("predicted_per_second", 0), d["usage"]["completion_tokens"], wall))


def prefill(tok):
    """tok = gewuenschte Prompt-Groesse. BASE hat ~66 Token pro Wiederholung."""
    n = "".join(random.choice(string.ascii_uppercase) for _ in range(24))
    p = "Nonce %s. Bitte fasse den folgenden Text in einem Satz zusammen.\n\n" % n
    p += BASE * max(1, int(tok) // 66)
    d, wall = ask([{"role": "user", "content": p}], 32)
    tm = d.get("timings", {})
    print("PREFILL %6.1fk    %6.0f tok/s   (%d tok in %.1f s)"
          % (d["usage"]["prompt_tokens"] / 1000.0,
             tm.get("prompt_per_second", 0),
             d["usage"]["prompt_tokens"], wall))


def cache():
    # Nonce im Prefix: sonst liegt der Text noch im Cache und A ist nicht kalt.
    nonce = "".join(random.choice(string.ascii_uppercase) for _ in range(24))
    lang = "Run %s. " % nonce + BASE * 500
    msgs = [{"role": "system", "content": "You are an agent. " + lang},
            {"role": "user", "content": "Answer with: ok"}]
    tools = [{"type": "function", "function": {
        "name": "Bash", "description": "Run a shell command.",
        "parameters": {"type": "object",
                       "properties": {"command": {"type": "string"}},
                       "required": ["command"]}}}]
    d, wall = ask(msgs, 1, tools=tools)
    a_tok, a_wall = d["usage"]["prompt_tokens"], wall
    time.sleep(4)
    msgs2 = [dict(m) for m in msgs] + [
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "Now run the compaction. " + "Filler text. " * 120}]
    d2, wall2 = ask(msgs2, 1, tools=tools)
    print("CACHE A cold      %6d tok   %5.1f s" % (a_tok, a_wall))
    print("CACHE B +tail     %6d tok   %5.1f s   (%d recomputed)"
          % (d2["usage"]["prompt_tokens"], wall2,
             d2["usage"]["prompt_tokens"] - a_tok))


if __name__ == "__main__":
    schritt = (sys.argv[1] if len(sys.argv) > 1 else "").lower()
    if not warte():
        print("Lane ist belegt, Messung uebersprungen.")
        raise SystemExit(2)
    if schritt == "decode":
        decode()
    elif schritt == "prefill8":
        prefill(8000)
    elif schritt == "prefill33":
        prefill(33000)
    elif schritt == "prefill86":
        prefill(86000)
    elif schritt == "cache":
        cache()
    else:
        print("unbekannter Schritt:", schritt)
        raise SystemExit(1)
