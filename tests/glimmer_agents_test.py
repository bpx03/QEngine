#!/usr/bin/env python3
"""Muse Glimmer 1.5 as a coding agent uses it: the Anthropic API with streaming, tools, thinking and images against a running server (needs cards).

  python3 tests/glimmer_agents_test.py PORT [--parts session,turns,beside] [--tokens 100000] [--turns 24] [--out FILE.json] [--trace FILE.json: the agents' whole messages]
                                               [--repeat 3: the repair so many times] [--stress 255000] [--effort high: the request's reasoning effort, as llama-swap's profile sets it]
session  an agent repairs a small made-up project with Read, Grep, Edit, Bash; it looks at a picture; two sub-agents work beside it; a turn is taken back. The project lies in a temporary
         folder; what the model runs with Bash runs in a sandbox (bubblewrap, `bwrap`): no network, no home folder, only the project can be written. Checked: every call against its schema, stop reasons, the repair, the answers, no control tokens, what is cached
turns    an agent's turns behind a history of --tokens tokens: time to the first piece of every turn, speed, the longest pause inside a reply
beside   the same three replies alone, two at once, three at once: speed of each, longest pauses, and the same text (temperature 0); then a long reply while another conversation sends a prompt
stress   a prompt of --stress tokens with a line to find, while two others write and pictures come in; then its next turn from the cache
Exit code 0: every check passed. The times are printed, not judged."""
import atexit
import argparse
import base64
import concurrent.futures
import glob
import http.client
import json
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("port"), ap.add_argument("--parts", default="session,turns,beside"), ap.add_argument("--tokens", type=int, default=100000), ap.add_argument("--turns", type=int, default=24), ap.add_argument("--out"), ap.add_argument("--trace")
ap.add_argument("--repeat", type=int, default=3), ap.add_argument("--effort"), ap.add_argument("--stress", type=int, default=255000)
a = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = "".join(f"\n// file {os.path.relpath(f, ROOT)}\n" + open(f, errors="ignore").read() for f in sorted(glob.glob(ROOT + "/src/models/*/*.c*") + glob.glob(ROOT + "/server/**/*.py", recursive=True)))
BAD, DATA = [], {}
STR = {"type": "string"}


def tool(name, text, props, need):
    return {"name": name, "description": text, "input_schema": {"type": "object", "properties": props, "required": need}}


TOOLS = [
    tool("Read", "Reads a file from the project. Text comes back with line numbers, a picture as a picture.", {"file_path": STR, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["file_path"]),
    tool("Grep", "Searches the project's files for a text. Returns file:line: text.", {"pattern": STR, "path": STR}, ["pattern"]),
    tool("Edit", "Replaces old_string, which must occur exactly once in the file, by new_string.", {"file_path": STR, "old_string": STR, "new_string": STR}, ["file_path", "old_string", "new_string"]),
    tool("Bash", "Runs a shell command in the project's folder and returns its output.", {"command": STR, "description": STR}, ["command"]),
    tool("TodoWrite", "Keeps the list of steps.", {"todos": {"type": "array", "items": {"type": "object", "properties": {"content": STR, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["content", "status"]}}}, ["todos"])]
SYSTEM = "You are a coding agent working in the folder /project. Use the tools; read a file before you change it. Work step by step and be brief. When the task is done, answer in one or two sentences without a tool call."


def show(name, ok, info=""):
    print(f"{'OK    ' if ok else 'FAILED'} {name}{': ' + str(info) if info != '' else ''}", flush=True)
    if not ok:
        BAD.append(name)


def ask(msgs, n=2000, think=1500, tools=TOOLS, system=SYSTEM, temperature=1.0):
    """A streamed request: blocks as the client keeps them, stop reason, usage, timings, seconds to the first piece, pauses between the pieces"""
    body = {"model": "x", "max_tokens": n, "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], "messages": msgs, "stream": True, "temperature": temperature,
            "thinking": {"type": "enabled", "budget_tokens": think}, **({"tools": tools} if tools else {}), **({"reasoning_effort": a.effort} if a.effort else {})}
    c = http.client.HTTPConnection("127.0.0.1", int(a.port), timeout=85)
    t0 = time.perf_counter()
    c.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]}")
    blocks, at, out = [], [], {"stop": None, "usage": {}, "timings": {}}
    for line in r:
        if not line.startswith(b"data:"):
            continue
        e = json.loads(line[5:])
        k = e.get("type")
        if k == "error":
            raise RuntimeError(str(e))
        if k == "message_start":
            out["usage"].update(e["message"].get("usage") or {})
        elif k == "content_block_start":
            blocks.append(dict(e["content_block"], raw=""))
        elif k == "content_block_delta":
            d = e["delta"]
            at.append(time.perf_counter() - t0)
            b = blocks[-1]
            for x in ("text", "thinking"):
                if x in d:
                    b[x] = b.get(x, "") + d[x]
            b["raw"] += d.get("partial_json", "")
            if "signature" in d:
                b["signature"] = d["signature"]
        elif k == "message_delta":
            out["stop"] = e["delta"].get("stop_reason")
            out["usage"].update(e.get("usage") or {}), out["timings"].update(e.get("timings") or {})
    c.close()
    for b in blocks:
        raw = b.pop("raw")
        if b["type"] == "tool_use":
            try:
                b["input"] = json.loads(raw) if raw else b.get("input") or {}
            except ValueError:
                b["input"], b["bad"] = {}, raw
    gaps = [y - x for x, y in zip(at, at[1:])]
    t = out["timings"]
    return {**out, "blocks": blocks, "first": at[0] if at else 0., "gap": max(gaps, default=0.), "s": time.perf_counter() - t0, "text": "".join(b.get("text", "") for b in blocks), "thought": "".join(b.get("thinking", "") for b in blocks),
            "calls": [b for b in blocks if b["type"] == "tool_use"], "n": t.get("predicted_n", 0), "ms": t.get("predicted_ms", 0.), "steps": t.get("predicted_n", 0) - t.get("draft_n_accepted", 0)}


def seeded(text, seed, n=700):
    """The same request always gives the same reply: OpenAI's API, which has a seed (Anthropic's has none); thinking and text, the longest pause between two pieces"""
    c = http.client.HTTPConnection("127.0.0.1", int(a.port), timeout=85)
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 1.0, "seed": seed, "reasoning_effort": "low", "stream": True}), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]}")
    out, last, gap = ["", ""], None, 0.
    for line in r:
        if not line.startswith(b"data: {"):
            continue
        for x in json.loads(line[6:]).get("choices", []):
            d = x["delta"]
            part = d.get("reasoning_content") or d.get("reasoning") or "", d.get("content") or ""
            if any(part):
                now = time.perf_counter()
                gap, last = max(gap, now - last if last else 0.), now
                out = [o + p for o, p in zip(out, part)]
    c.close()
    return {"thought": out[0], "text": out[1], "gap": gap}


def seen(r):                                                 # prompt tokens, of them cached
    u = r["usage"]
    cached = u.get("cache_read_input_tokens") or 0
    return (u.get("input_tokens") or 0) + cached + (u.get("cache_creation_input_tokens") or 0), cached


def clean(blocks):                                           # what a client sends back
    return [{k: v for k, v in b.items() if k != "bad"} for b in blocks]


def schema_error(c):
    t = next((t for t in TOOLS if t["name"] == c["name"]), None)
    if not t:
        return f"no such tool: {c['name']}"
    if c.get("bad"):
        return f"arguments are not JSON: {c['bad'][:80]}"
    kinds = {"string": str, "integer": int, "array": list, "object": dict}

    def check(v, s, at):
        if not isinstance(v, kinds[s["type"]]) or ("enum" in s and v not in s["enum"]):
            return f"{at}: {str(v)[:40]!r}"
        if s["type"] == "object":
            for k in s.get("required", []):
                if k not in v:
                    return f"{at}: {k} is missing"
            for k, x in v.items():
                if k not in s["properties"]:
                    return f"{at}: {k} is not a parameter"
                e = check(x, s["properties"][k], f"{at}.{k}")
                if e:
                    return e
        if s["type"] == "array":
            return next((e for e in (check(x, s["items"], at + "[]") for x in v) if e), None)
        return None
    return check(c["input"], t["input_schema"], c["name"])


def png(colours, w=120, h=120):                              # squares side by side
    row = b"\0" + b"".join(bytes(c) * w for c in colours)
    data = zlib.compress(row * h)

    def part(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w * len(colours), h, 8, 2, 0, 0, 0)) + part(b"IDAT", data) + part(b"IEND", b"")).decode()


PICTURE = png([(220, 20, 20), (20, 180, 40), (30, 60, 220), (240, 220, 30)])
FILES = {
    "/project/README.md": "# timers\n\nParses durations such as `1h30m` or `2d`. The deployment region is eu-north-7.\n\nTests: `pytest`.\n",
    "/project/timers/duration.py": 'UNITS = {"s": 1, "m": 60, "h": 3600}\n\n\ndef parse(text):\n    """Seconds of a duration such as 1h30m. Raises ValueError for anything else."""\n    total, number = 0, ""\n    for ch in text:\n'
                                   '        if ch.isdigit():\n            number += ch\n        elif ch in UNITS:\n            total += int(number) * UNITS[ch]\n        else:\n            raise ValueError(text)\n    if number:\n        raise ValueError(text)\n    return total\n',
    "/project/timers/clock.py": 'from .duration import parse\n\nMAX_TIMERS = 64\n\n\nclass Timer:\n    def __init__(self, spec):\n        self.left = parse(spec)\n\n    def tick(self):\n        self.left -= 1\n        return self.left > 0\n',
    "/project/tests/test_duration.py": 'import pytest\nfrom timers.duration import parse\n\n\ndef test_parts():\n    assert parse("1h30m") == 5400\n\n\ndef test_days():\n    assert parse("2d") == 172800\n\n\ndef test_rest():\n    with pytest.raises(ValueError):\n        parse("10")\n'}


def pytest_box():
    """A folder with pytest and what it needs, for the sandbox: the system's Python there may not have it"""
    box = tempfile.mkdtemp(prefix="glimmer_box_")
    atexit.register(shutil.rmtree, box, True)
    for name in ("pytest", "_pytest", "py", "pluggy", "iniconfig", "packaging", "pygments"):
        try:
            m = __import__(name)
        except ImportError:
            continue
        src = os.path.dirname(m.__file__)
        shutil.copytree(src, os.path.join(box, "site", name), ignore=shutil.ignore_patterns("__pycache__")) if os.path.basename(src) == name else shutil.copy(m.__file__, os.path.join(box, "site"))
    os.makedirs(box + "/bin", exist_ok=True)
    open(box + "/bin/pytest", "w").write("#!/bin/sh\nexec python3 -m pytest -p no:cacheprovider \"$@\"\n")
    os.chmod(box + "/bin/pytest", 0o755)
    return box


BOX = pytest_box() if "session" in a.parts else None


class Project:
    """The project's files in a folder of their own, and what the tools do with them"""

    def __init__(self):
        self.dir, self.edits = tempfile.mkdtemp(prefix="glimmer_agents_"), 0
        atexit.register(self.close)
        for f, t in {**FILES, "/project/timers/__init__.py": ""}.items():
            os.makedirs(os.path.dirname(self.at(f)), exist_ok=True)
            open(self.at(f), "w").write(t)
        open(self.at("/project/status.png"), "wb").write(base64.b64decode(PICTURE))

    def at(self, path):
        """The file behind a path as the model writes it; nothing outside of the project"""
        p = os.path.normpath(path if path.startswith("/") else "/project/" + path)
        if p != "/project" and not p.startswith("/project/"):
            raise OSError(f"{path}: outside of /project")
        return self.dir + p[len("/project"):]

    def run(self, *cmd, write=True, most=20):
        """A command of the model in the sandbox"""
        box = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--setenv", "PATH", "/box/bin:/usr/bin", "--setenv", "PYTHONPATH", "/box/site", "--ro-bind", BOX, "/box", "--setenv", "HOME", "/tmp", "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib64", "/lib64",
               "--symlink", "usr/lib", "/lib", "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind" if write else "--ro-bind", self.dir, "/project", "--chdir", "/project"]
        try:
            r = subprocess.run(["prlimit", "--as=2000000000", "--nproc=2000", *box, *cmd], capture_output=True, text=True, timeout=most, errors="replace")
            return r.returncode, (r.stdout + r.stderr)[-6000:]
        except subprocess.TimeoutExpired:
            return 124, f"stopped after {most} s"

    def green(self):
        """Do the project's own tests pass, and two durations that are in none of them?"""
        code, out = self.run("python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", write=False)
        more = self.run("python3", "-c", 'from timers.duration import parse; assert parse("1d2h3m4s") == 93784 and parse("90s") == 90', write=False)
        return code == 0 and more[0] == 0, out.strip().split("\n")[-1] + (more[1].strip().split("\n")[-1] if more[0] else "")

    def answer(self, c):
        i, n = c["input"], c["name"]
        try:
            if n == "Read":
                p = self.at(i["file_path"])
                if p.endswith(".png"):
                    return [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(open(p, "rb").read()).decode()}}]
                rows, k = open(p).read().split("\n"), max(1, i.get("offset") or 1)
                return "\n".join(f"{q:5d}\t{x}" for q, x in list(enumerate(rows, 1))[k - 1:k - 1 + (i.get("limit") or 2000)])
            if n == "Grep":
                find, hits = re.compile(i["pattern"]), []
                top = self.at(i.get("path") or "/project")
                for f in [top] if os.path.isfile(top) else sorted(glob.glob(top + "/**/*", recursive=True)):
                    if os.path.isfile(f) and not f.endswith(".png"):
                        hits += [f"/project{f[len(self.dir):]}:{q}: {x}" for q, x in enumerate(open(f, errors="replace").read().split("\n"), 1) if find.search(x)]
                return "\n".join(hits[:200]) or "No matches"
            if n == "Edit":
                p = self.at(i["file_path"])
                t = open(p).read()
                k = t.count(i["old_string"])
                if k != 1:
                    return f"Error: old_string occurs {k} times in {i['file_path']}"
                open(p, "w").write(t.replace(i["old_string"], i["new_string"]))
                self.edits += 1
                return f"{i['file_path']} was changed."
            if n == "Bash":
                code, out = self.run("bash", "-c", i["command"])
                return (out or "(no output)") + (f"\nexit code {code}" if code else "")
        except (OSError, re.error) as e:
            return "Error: " + str(e).replace(self.dir, "/project")
        return "The list was saved."

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def agent(name, task, project, msgs=None, most=14):
    """Runs an agent to its end. Returns the messages, the last reply, what was seen on the way"""
    msgs = (msgs or []) + [{"role": "user", "content": task}]
    calls, errors, stops, marks, before, lost, log = 0, [], 0, 0, 0, [], []
    for _ in range(most):
        r = ask(msgs)
        n, cached = seen(r)
        log.append(r)
        if before > 600 and cached < before - 600:           # everything of the turn before but its last tiles is there
            lost.append(f"{cached} of {before}")
        before = n
        marks += sum("<|" in x for x in (r["text"], r["thought"]))
        stops += (r["stop"] == "tool_use") != bool(r["calls"])
        errors += [e for e in map(schema_error, r["calls"]) if e]
        calls += len(r["calls"])
        msgs.append({"role": "assistant", "content": clean(r["blocks"])})
        if not r["calls"]:
            break
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": c["id"], "content": project.answer(c) if not schema_error(c) else "Error: " + schema_error(c)} for c in r["calls"]]})
    show(f"{name}: calls against their schema", not errors, f"{calls - len(errors)} of {calls}{'; ' + errors[0] if errors else ''}")
    show(f"{name}: stop reasons, control tokens in the text, lost cache", not stops and not marks and not lost, f"{len(log)} turns, {stops} wrong stops, {marks} texts with control tokens, cache {'; '.join(lost) or 'kept'}")
    return msgs, log[-1], log


def steps(msgs):                                             # what an agent did, for a run that failed
    for m in msgs[1:]:
        for b in m["content"] if isinstance(m["content"], list) else []:
            if b["type"] == "tool_use":
                print("     ->", b["name"], json.dumps(b["input"])[:160])
            elif b["type"] == "tool_result":
                print("     <-", str(b["content"]).replace("\n", " | ")[:120])
            else:
                print("       ", b["type"], (b.get("text") or b.get("thinking") or "").replace("\n", " ")[:300])


TASK = "The tests of this project fail. Find out why, repair timers/duration.py and run the tests until all pass."


def session():
    p, sub = Project(), Project()
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        main = ex.submit(agent, "agent", TASK, p)
        one = ex.submit(agent, "sub-agent 1", "Which deployment region does the README name? Read it, then answer with the region only.", sub)
        two = ex.submit(agent, "sub-agent 2", "How many timers may there be at most, by timers/clock.py? Look it up, then answer with the number only.", sub)
        msgs, last, log = main.result()
        show("sub-agents beside it", "eu-north-7" in one.result()[1]["text"] and "64" in two.result()[1]["text"], f"{one.result()[1]['text'].strip()[:40]!r}, {two.result()[1]['text'].strip()[:40]!r}")
    runs = [(p, msgs, log)]
    for k in range(1, a.repeat):
        q = Project()
        m, _, l = agent(f"agent, run {k + 1}", TASK, q)
        runs.append((q, m, l))
    end = [q.green() for q, _, _ in runs]
    good = [ok and q.edits > 0 for (ok, _), (q, _, _) in zip(end, runs)]
    show("the project is repaired and its tests are green", all(good), f"{sum(good)} of {len(good)} runs; edits {[q.edits for q, _, _ in runs]}, turns {[len(l) for _, _, l in runs]}, seconds {[round(sum(x['s'] for x in l), 1) for _, _, l in runs]}, pytest {[x for _, x in end]}")
    if a.trace:
        json.dump([m for _, m, _ in runs], open(a.trace, "w"), indent=1)
    for ok, (_, m, _) in zip(good, runs):
        if not ok:
            steps(m)
    before = seen(log[-1])[0]
    kept = msgs[:-1]
    msgs, last, more = agent("picture", "Look at /project/status.png and name the colours of its squares from left to right, nothing else.", p, msgs)
    t = last["text"].lower()
    at = [t.find(x) for x in ("red", "green", "blue", "yellow")]
    show("a picture from a tool", -1 not in at and at == sorted(at), repr(last["text"].strip()[:60]))
    r = ask(kept + [{"role": "assistant", "content": "The tests pass."}, {"role": "user", "content": "Which file did you change? Answer with its path only."}])
    n, cached = seen(r)
    show("a turn taken back", "duration.py" in r["text"] and cached > 0.8 * before, f"{r['text'].strip()[:50]!r}, {cached} of {n} tokens cached")
    for q in [sub] + [q for q, _, _ in runs]:
        q.close()
    every = [x for _, _, l in runs for x in l] + more
    DATA["session"] = {"first_ms": [1e3 * x["first"] for x in every], "tok_s": [1e3 * x["n"] / x["ms"] for x in every if x["ms"]], "good": good}
    if DATA["session"]["tok_s"]:
        print(f"   agent's turns: first piece {1e3 * statistics.median(x['first'] for x in every):.0f} ms (median of {len(every)}), writing {statistics.median(DATA['session']['tok_s']):.0f} tok/s")


def history(tokens, start):
    """A conversation of an agent: tool calls and what they brought, from this repository's files"""
    msgs, at, have = [{"role": "user", "content": "Read the files of the project one after the other. I will ask about them."}], start % (len(SRC) // 2), 0
    k = 0
    while have < tokens * 3.1:
        size = (2600, 6200, 13000)[k % 3]
        msgs += [{"role": "assistant", "content": [{"type": "text", "text": f"Part {k + 1}."}, {"type": "tool_use", "id": f"toolu_{start}_{k}", "name": "Read", "input": {"file_path": f"/project/part{k}.txt"}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_{start}_{k}", "content": SRC[at:at + size]}]}]
        at, have, k = (at + size) % (len(SRC) - 14000), have + size, k + 1
    msgs[-1]["content"].append({"type": "text", "text": "Say in one sentence what the last part is about."})
    return msgs


def turns():
    m = history(a.tokens, 7)
    r = ask(m, 300, 100)
    n, _ = seen(r)
    print(f"   history of {n} tokens: first piece after {r['first']:.2f} s, {1e3 * r['timings'].get('prompt_n', 0) / max(1., r['timings'].get('prompt_ms', 1.)):.0f} tok/s read", flush=True)
    log, lost = [], []
    for t in range(a.turns):
        at = (t * 90001) % (len(SRC) - 4000)
        m = m + [{"role": "assistant", "content": clean(r["blocks"])}, {"role": "user", "content": f"<file>\n{SRC[at:at + 2100]}\n</file>\n\nWhat does this part do? Three sentences."}]
        before = n
        r = ask(m, 400, 150)
        n, cached = seen(r)
        if cached < before - 600:
            lost.append(f"turn {t + 1}: {cached} of {before}")
        log.append(r)
    first = sorted(1e3 * x["first"] for x in log)
    gap = sorted(1e3 * x["gap"] for x in log)
    speed = [1e3 * x["n"] / x["ms"] for x in log if x["ms"]]
    slow = sum(x > 2 * statistics.median(first) for x in first)
    show("turns: the history stays cached", not lost, f"{len(log)} turns, {'; '.join(lost[:3]) or 'nothing lost'}")
    print("   first piece, ms:", " ".join(f"{1e3 * x['first']:.0f}" for x in log))
    print("   longest pause in each reply, ms:", " ".join(f"{1e3 * x['gap']:.0f}" for x in log))
    print(f"   first piece: median {statistics.median(first):.0f} ms, 90 % {first[int(.9 * len(first))]:.0f}, worst {first[-1]:.0f}, {slow} of {len(first)} over twice the median; writing: median {statistics.median(speed):.0f} tok/s; pauses: median {statistics.median(gap):.0f} ms, worst {gap[-1]:.0f}")
    DATA["turns"] = {"tokens": n, "first_ms": [1e3 * x["first"] for x in log], "gap_ms": [1e3 * x["gap"] for x in log], "tok_s": speed}


def beside():
    talks = [history(t, s) for t, s in ((30000, 11), (60000, 23), (15000, 37))]
    for m in talks:
        r = ask(m, 200, 50)
        m += [{"role": "assistant", "content": clean(r["blocks"])}, {"role": "user", "content": "Write a Python class with type hints that keeps the best ten results of a benchmark: add, list, save to and load from a JSON file, and three tests for it."}]
    for m in talks:
        ask(m, 40, 20, temperature=0)                        # the history is there for everybody

    def together(who):
        with concurrent.futures.ThreadPoolExecutor(len(who)) as ex:
            t = time.perf_counter()
            out = list(ex.map(lambda i: ask(talks[i], 700, 100, temperature=0), who))
            return out, time.perf_counter() - t
    alone, rows = {}, []
    for rep in range(2):
        for who in ((0,), (1,), (2,), (0, 1), (1, 2), (0, 1, 2)):
            out, s = together(who)
            for i, r in zip(who, out):
                if len(who) == 1:
                    alone.setdefault(i, r)
                rows.append({"n": len(who), "who": i, "tok_s": 1e3 * r["n"] / r["ms"], "step": r["ms"] / r["steps"], "per": r["n"] / r["steps"], "gap": 1e3 * r["gap"], "same": (r["thought"], r["text"]) == (alone[i]["thought"], alone[i]["text"]), "all": sum(x["n"] for x in out) / s})
    print("   conversations at once | tok/s of one | ms a step | tokens of one a step | longest pause ms | all together tok/s")
    for n in (1, 2, 3):
        v = [r for r in rows if r["n"] == n]
        f = lambda k: statistics.mean(r[k] for r in v)  # noqa: E731
        print(f"   {n} | {f('tok_s'):.0f} ({min(r['tok_s'] for r in v):.0f} to {max(r['tok_s'] for r in v):.0f}) | {f('step'):.2f} | {f('per'):.2f} | {max(r['gap'] for r in v):.0f} | {f('all'):.0f}")
    show("beside: the same text as alone", all(r["same"] for r in rows), f"{sum(r['same'] for r in rows)} of {len(rows)} replies")
    # a reply that goes on while another conversation sends new text
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        long = ex.submit(ask, talks[0], 1200, 100, temperature=0)
        time.sleep(.5)
        o = ask(talks[1][:-1] + [{"role": "user", "content": f"<file>\n{SRC[400000:409000]}\n</file>\n\nOne sentence: what is this?"}], 120, 40, temperature=0)
        r = long.result()
    print(f"   a reply of {r['n']} tokens while another sends {o['timings'].get('prompt_n', 0)} new ones: {1e3 * r['n'] / r['ms']:.0f} tok/s, longest pause {1e3 * r['gap']:.0f} ms; the other's first piece after {1e3 * o['first']:.0f} ms")
    DATA["beside"] = {"rows": rows, "prompt_beside": {"tok_s": 1e3 * r["n"] / r["ms"], "gap_ms": 1e3 * r["gap"], "first_ms": 1e3 * o["first"]}}


def stress():
    """One prompt that nearly fills the context while two others write and pictures come in; then the same conversation goes on"""
    c = http.client.HTTPConnection("127.0.0.1", int(a.port), timeout=60)
    base, code = 1200000, "7319-ALPHA-42"

    def prompt(size):
        t = SRC[base:base + size]
        i = t.rfind("\n", 0, int(.4 * size)) + 1
        return [{"role": "user", "content": f"<files>\n{t[:i]}// Note: the access code of the archive room is {code}.\n{t[i:]}\n</files>\n\nWhat is the access code of the archive room? Answer with the code only."}]

    def count(m):
        c.request("POST", "/v1/messages/count_tokens", json.dumps({"model": "x", "messages": m}), {"Content-Type": "application/json"})
        return json.loads(c.getresponse().read())["input_tokens"]
    size = int(3.8 * a.stress)
    for _ in range(3):                                       # characters for so many tokens
        size = int(size * a.stress / count(prompt(size)))
    m, over = prompt(size), threading.Event()
    log = {"writers": [], "pictures": [], "bad": []}

    def others(kind, i):
        while not over.is_set():
            try:
                if kind == "writers":
                    q = f"Write a long story about {('a lighthouse keeper who finds a map', 'the first printing press of a small town')[i]}.", 1000 * i + sum(w["who"] == i for w in log[kind])
                    r = {**seeded(*q), "who": i, "asked": q}
                    ok = True                                # judged below: the same text as alone
                else:
                    colours = [((220, 20, 20), "red"), ((20, 180, 40), "green"), ((30, 60, 220), "blue"), ((240, 220, 30), "yellow")]
                    colours = colours[len(log[kind]) % 4:] + colours[:len(log[kind]) % 4]
                    r = ask([{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png([x for x, _ in colours])}}, {"type": "text", "text": "Which colours, from left to right? Only the four words."}]}], 400, 60, tools=None, temperature=0)
                    at = [r["text"].lower().find(w) for _, w in colours]
                    ok = min(at) >= 0 and at == sorted(at)
                log[kind].append(r)
                if not ok:
                    log["bad"].append(f"{kind}: {r['text'][:80]!r}")
            except Exception as e:  # noqa: BLE001
                log["bad"].append(f"{kind}: {e!r}"[:200])
                return
    th = [threading.Thread(target=others, args=x, daemon=True) for x in (("writers", 0), ("writers", 1), ("pictures", 0))]
    for t in th:
        t.start()
    time.sleep(1)
    r = ask(m, 400, 60, tools=None, temperature=0)
    n, _ = seen(r)
    show(f"stress: a prompt of {n} tokens beside two that write and one with pictures", code in r["text"], f"{r['text'][:40]!r}, first piece after {r['first']:.1f} s")
    m += [{"role": "assistant", "content": clean(r["blocks"])}, {"role": "user", "content": "The same code again, exactly as it stands in the file."}]   # (not backwards: the model itself spells ALPHA as "A H T P A", build 4)
    q = ask(m, 600, 300, tools=None, temperature=0)
    show("stress: the next turn", code in q["text"] and seen(q)[1] > n - 600, f"{q['text'][:40]!r}, {seen(q)[1]} of {seen(q)[0]} tokens cached, first piece after {1e3 * q['first']:.0f} ms")
    over.set()
    for t in th:
        t.join(20)
    w, p = log["writers"], log["pictures"]
    again = [(x, seeded(*x["asked"])) for x in w[:2] + w[-2:]]  # temperature 1 with a seed: a text must not depend on what runs beside it
    other = [x["asked"][1] for x, y in again if (x["thought"], x["text"]) != (y["thought"], y["text"])]
    show("stress: texts written beside it are those written alone", not other and again, f"{len(again) - len(other)} of {len(again)}, {sum(len(x['thought'] + x['text']) for x, _ in again)} characters; other ones: seeds {other}")
    show("stress: the others", not log["bad"] and w and p, f"{len(w)} texts, {len(p)} pictures, {len(log['bad'])} wrong {log['bad'][:2]}; longest pause in a text {max([x['gap'] for x in w] or [0.]):.2f} s")
    DATA["stress"] = {"tokens": n, "first_s": r["first"], "gap_s": [x["gap"] for x in w], "pictures": len(p)}


if "session" in a.parts:                                     # the project is red before the repair, the sandbox works and keeps everything else out
    if not shutil.which("bwrap"):
        sys.exit("part session: bubblewrap (bwrap) is not installed")
    q = Project()
    ok, last = q.green()
    out = q.run("bash", "-c", f"ls {os.path.expanduser('~')} {ROOT}; touch /usr/x; (echo > /dev/tcp/127.0.0.1/{a.port}) 2>&1; pytest -q | tail -n 1")[1]
    show("the sandbox", not ok and "2 failed, 1 passed" in last and out.count("No such file") == 2 and "Read-only" in out and "refused" in out, repr(last))
    q.close()
for part in a.parts.split(","):
    print(f"== {part}", flush=True)
    {"session": session, "turns": turns, "beside": beside, "stress": stress}[part]()
if a.out:
    json.dump(DATA, open(a.out, "w"), indent=1)
print(f"{len(BAD)} checks failed" if BAD else "all checks passed")
sys.exit(bool(BAD))
