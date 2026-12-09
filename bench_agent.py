#!/usr/bin/env python3
"""Agent-Turn-Messung: Decode-Geschwindigkeit bei realistischem Agenten-Kontext.

    python3 bench_agent.py                # alle vier Messungen
    python3 bench_agent.py code long      # eine einzelne

Baut einen Agenten-Verlauf (System, 14 Tools, viele Werkzeug-Ausgaben) mit
variiertem Inhalt. Wiederholter Fülltext wuerde die Acceptance kuenstlich
schoenen, deshalb sind Code, Logs, Diffs und JSON pro Nachricht neu.
"""
import json
import os
import random
import string
import sys
import time
import urllib.request

PORT = int(os.environ.get("BENCH_PORT", "8000"))
URL = "http://127.0.0.1:%d/v1/chat/completions" % PORT
METRICS = "http://127.0.0.1:%d/metrics" % PORT
LOG = os.path.expanduser("~/models/Qwen4-35B-A3B/server.log")

SYSTEM = ("You are Qoder, a coding agent working in a repository. Use the tools "
          "when they help. Prefer small, verified changes and run the tests "
          "before you claim success. Answer in the user's language.")

WORDS = ("module handler parser queue worker cache index token window buffer "
         "stream retry backoff lease shard vector tensor kernel socket packet "
         "header payload digest router session plugin render schema").split()


def tool(name, desc, props, req):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [
    tool("Bash", "Run a shell command in the project root. Use for builds, tests, "
                 "git and file inspection. Output is truncated at 30k characters, "
                 "so prefer targeted commands over broad ones.",
         {"command": {"type": "string", "description": "The command to execute. "
                                                      "Must be non-interactive."},
          "timeout": {"type": "integer", "description": "Timeout in ms."}},
         ["command"]),
    tool("Read", "Read a file from disk. Returns the content with line numbers. "
                 "Read before you edit.",
         {"path": {"type": "string", "description": "Absolute path."},
          "offset": {"type": "integer", "description": "First line, 1-based."},
          "limit": {"type": "integer", "description": "Maximum lines."}},
         ["path"]),
    tool("Write", "Write a complete file. Overwrites existing content; create "
                  "parent directories as needed.",
         {"path": {"type": "string", "description": "Absolute path."},
          "content": {"type": "string", "description": "Full file content."}},
         ["path", "content"]),
    tool("Edit", "Replace an exact string in a file. The old string must occur "
                 "exactly once unless replace_all is set.",
         {"path": {"type": "string", "description": "Absolute path."},
          "old_string": {"type": "string", "description": "Exact text to find."},
          "new_string": {"type": "string", "description": "Replacement text."},
          "replace_all": {"type": "boolean", "description": "Replace every match."}},
         ["path", "old_string", "new_string"]),
    tool("Grep", "Search file contents with a regular expression. Returns path, "
                 "line number and a preview line.",
         {"pattern": {"type": "string", "description": "Regular expression."},
          "path": {"type": "string", "description": "Directory to search."},
          "include": {"type": "string", "description": "Glob filter, e.g. *.py."}},
         ["pattern"]),
    tool("Glob", "Find files by glob pattern, sorted by modification time.",
         {"pattern": {"type": "string", "description": "Glob, e.g. src/**/*.py."},
          "path": {"type": "string", "description": "Directory to search."}},
         ["pattern"]),
    tool("WebFetch", "Fetch a URL and return it as markdown. Use for docs and "
                     "changelogs, not for search.",
         {"url": {"type": "string", "description": "HTTP or HTTPS URL."},
          "format": {"type": "string", "enum": ["text", "markdown", "html"],
                     "description": "Output format."}},
         ["url"]),
    tool("WebSearch", "Search the web. Returns titles, URLs and snippets.",
         {"query": {"type": "string", "description": "Search query."}},
         ["query"]),
    tool("Agent", "Start a sub-agent for an isolated, well-scoped task. The "
                  "sub-agent has its own context and reports a summary.",
         {"description": {"type": "string", "description": "Short task label."},
          "prompt": {"type": "string", "description": "Self-contained task."},
          "agent": {"type": "string", "enum": ["explore", "general"],
                    "description": "Agent type."}},
         ["description", "prompt", "agent"]),
    tool("TodoWrite", "Maintain the task list. Exactly one item is in_progress.",
         {"todos": {"type": "array", "description": "List of task items.",
                    "items": {"type": "object", "properties": {
                        "content": {"type": "string"},
                        "status": {"type": "string",
                                   "enum": ["pending", "in_progress", "done"]}}}}},
         ["todos"]),
    tool("GitDiff", "Show the working tree diff, optionally for one path.",
         {"path": {"type": "string", "description": "Limit to this path."},
          "staged": {"type": "boolean", "description": "Show staged changes."}},
         []),
    tool("RunTests", "Run the test suite with the given filter and return the "
                     "summary plus the first failure.",
         {"filter": {"type": "string", "description": "Test name filter."},
          "verbose": {"type": "boolean", "description": "Per-test output."}},
         ["filter"]),
    tool("LSP", "Ask the language server for diagnostics or a definition.",
         {"action": {"type": "string", "enum": ["diagnostics", "definition"]},
          "path": {"type": "string", "description": "File to inspect."}},
         ["action", "path"]),
    tool("AskUser", "Ask the user a question with optional choices. Use when a "
                    "decision changes the implementation.",
         {"question": {"type": "string", "description": "The question."},
          "options": {"type": "array", "description": "Choices.",
                      "items": {"type": "string"}}},
         ["question"]),
]


def ident(rnd, n=None):
    n = n or rnd.randint(4, 9)
    return "".join(rnd.choice(string.ascii_lowercase) for _ in range(n))


def code_block(rnd):
    fn, var, key = ident(rnd), ident(rnd), ident(rnd)
    return ("```python\n"
            "def %s(%s):\n"
            "    %s = %s.strip()\n"
            "    if not %s:\n"
            "        raise ValueError(\"%s is empty\")\n"
            "    parts = %s.split(\",\")\n"
            "    return {p: len(p) for p in parts if p}\n"
            "```\n" % (fn, var, var, var, var, key, var))


def log_output(rnd):
    lines = []
    for i in range(rnd.randint(6, 14)):
        t = "%.2f" % (rnd.random() * 9)
        kind = rnd.choice(["PASSED", "PASSED", "PASSED", "FAILED", "SKIPPED"])
        lines.append("%s tests/test_%s.py::test_%s %s (%.2fs)"
                     % (kind, ident(rnd), ident(rnd), "", float(t)))
    return ("RunTests(%s)\n```\n%s\n```\n%d passed, %d failed"
            % (ident(rnd), "\n".join(lines), len(lines) - 1, 1))


def trace_output(rnd):
    fn = ident(rnd)
    return ("Bash(pytest -x -q)\n```\n"
            "Traceback (most recent call last):\n"
            "  File \"/home/dev/repo/src/%s/%s.py\", line %d, in %s\n"
            "    %s(%s)\n"
            "  File \"/home/dev/repo/src/%s/%s.py\", line %d, in %s\n"
            "    raise %s(\"%s\")\n"
            "%s: %s: %s\n```"
            % (ident(rnd), fn, rnd.randint(20, 300), fn, ident(rnd), ident(rnd),
               ident(rnd), ident(rnd), rnd.randint(20, 300), ident(rnd),
               rnd.choice(["ValueError", "KeyError", "RuntimeError"]),
               ident(rnd), rnd.choice(["ValueError", "KeyError", "RuntimeError"]),
               ident(rnd), ident(rnd)))


def diff_output(rnd):
    path = "src/%s/%s.py" % (ident(rnd), ident(rnd))
    return ("Edit(%s)\n```diff\n--- a/%s\n+++ b/%s\n@@ -%d,7 +%d,8 @@\n"
            " %s = %s.get(\"%s\")\n-if %s is None:\n+if %s is None or not %s:\n"
            "     return None\n+%s = %s or {}\n```"
            % (path, path, path, rnd.randint(1, 90), rnd.randint(1, 90),
               ident(rnd), ident(rnd), ident(rnd), ident(rnd), ident(rnd),
               ident(rnd), ident(rnd), ident(rnd)))


def json_output(rnd):
    keys = rnd.sample(WORDS, 6)
    return ("Read(%s/config/%s.json)\n```json\n{\n%s\n}\n```"
            % ("/home/dev/repo", ident(rnd),
               ",\n".join('  "%s": %s' % (k, rnd.choice(
                   ['true', 'false', str(rnd.randint(1, 999)),
                    '"%s"' % ident(rnd)])) for k in keys)))


def build_messages(target_chars, seed):
    rnd = random.Random(seed)
    msgs = [{"role": "system", "content": SYSTEM}]
    size = len(SYSTEM)
    i = 0
    while size < target_chars:
        i += 1
        path = "/home/dev/repo/src/%s/%s.py" % (ident(rnd), ident(rnd))
        if i % 5 == 1:
            m = {"role": "user", "content":
                 "Look at %s and %s." % (path, rnd.choice(
                     ["fix the failing test", "add the missing guard",
                      "explain the retry path", "remove the dead branch"]))}
        elif i % 5 == 2:
            m = {"role": "assistant", "content":
                 "I will read %s first.\n\n%s" % (path, code_block(rnd))}
        elif i % 5 == 3:
            m = {"role": "user", "content": "Tool output:\n" + log_output(rnd)}
        elif i % 5 == 4:
            m = {"role": "user", "content": "Tool output:\n" + trace_output(rnd)}
        else:
            m = {"role": "user", "content": "Tool output:\n" + rnd.choice(
                [diff_output(rnd), json_output(rnd)])}
        size += len(m["content"]) + 30
        msgs.append(m)
    return msgs


REQUESTS = {
    "code": ("Now write the function merge_intervals(intervals) that merges all "
             "overlapping intervals. Include a docstring, type hints and three "
             "unit tests. Output only the code, no explanation."),
    "analysis": ("Summarize what failed in the last test run and why. Five "
                 "paragraphs of prose, no lists, no headings."),
}


def wait_for_lane(max_s=1800):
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


def log_offset():
    try:
        return os.path.getsize(LOG)
    except OSError:
        return 0


def acceptance_since(offset, wait_s=15):
    deadline = time.time() + wait_s
    while True:
        try:
            with open(LOG, "r", errors="replace") as f:
                f.seek(offset)
                text = f.read()
        except OSError:
            text = ""
        for line in text.splitlines():
            if "draft acceptance" in line:
                return line.split("draft acceptance =", 1)[1].strip()
        if time.time() >= deadline:
            return "n/a"
        time.sleep(0.5)


def run(kind, length):
    target = 85000 if length == "long" else 6000
    msgs = build_messages(target, seed=hash((kind, length)) & 0xFFFF)
    msgs.append({"role": "user", "content": REQUESTS[kind]})
    nonce = "".join(random.choice(string.ascii_uppercase) for _ in range(24))
    msgs[0]["content"] += " Session %s." % nonce

    if not wait_for_lane():
        print("AGENT %-8s %-4s  Lane blieb belegt, uebersprungen" % (kind, length), flush=True)
        return
    offset = log_offset()
    body = {"model": "Qwen4-35B-A3B", "messages": msgs, "tools": TOOLS,
            "max_tokens": 400, "temperature": 0.0,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    wall = time.time() - t
    tm = d.get("timings", {})
    dn = tm.get("draft_n") or 0
    ac = tm.get("draft_n_accepted") or 0
    acc = ("%.1f%%" % (100.0 * ac / dn)) if dn else "n/a"
    print("AGENT %-8s %-4s  prompt %6d tok  prefill %5.0f tok/s  ttft %5.1f s  "
          "decode %5.1f tok/s  acc %s"
          % (kind, length, d["usage"]["prompt_tokens"],
             tm.get("prompt_per_second", 0),
             tm.get("prompt_ms", 0) / 1000.0,
             tm.get("predicted_per_second", 0),
             acc), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run(sys.argv[1], sys.argv[2])
    else:
        # Einmal auf ein freies Fenster warten, dann alle vier Messungen
        # zusammen - sonst wartet jeder Lauf erneut eine halbe Stunde.
        if not wait_for_lane(7200):
            print("kein freies Fenster, nichts gemessen", flush=True)
            raise SystemExit(2)
        print("Lane frei, starte vier Messungen", flush=True)
        for length in ("short", "long"):
            for kind in ("code", "analysis"):
                run(kind, length)
                time.sleep(8)
