#!/usr/bin/env python3
"""agentload.py - goodput (solved coding tasks per hour) for many concurrent coding agents.

WHAT THIS IS
  A closed-loop load generator for an OpenAI-compatible chat server. It plays --slots
  independent coding agents; every agent runs whole tasks, and a task is a multi-turn
  conversation of --turns model calls with --tool-wait seconds of simulated tool latency
  between turns. The headline number is goodput, not tokens/s: solved tasks per hour at a
  machine-checked quality bar.

  It ATTACHES to a server that is already running at --url (the engine listens on 8080 by default;
  the other benches in this tree use 8181/8182). The tree already has a serving goodput harness in
  bench/serving_suite.py; this file is the coding-agent variant of it and does not replace it.
  It ATTACHES to a server that is already running at --url. It never starts, stops or
  restarts a server and never touches a GPU: this file starts no child processes at all.
  Start the server yourself and keep it up for the whole run.

USAGE
  python3 bench/agentload.py --help
  python3 bench/agentload.py --self-test        # offline: no server, no GPU, no network
  python3 bench/agentload.py --plan             # offline: the task plan and prompt samples
  python3 bench/agentload.py --url http://127.0.0.1:8080 --slots 8 --turns 4
  python3 bench/agentload.py --compare a.json b.json
  python3 bench/agentload.py --ar-baseline ar.json --url http://127.0.0.1:8080

TASK TYPES AND DETERMINISTIC SUCCESS CHECKS (no judge model is ever called)
  Every check is a pure function of the task seed and the reply text, so two runs with the
  same seeds and a deterministic server are comparable. A task is solved only when all of
  its turns pass. A rejected reply is re-asked --retries times (each re-ask is counted in
  counts.retries); a request timeout ends that task immediately (counts.timeouts).

  1) exact-answer
     The padded repository context contains exactly one assignment line
     'CANARY_<nnn> = "<token>"' with a random 12-character token. The instruction asks for
     the value of that canary. PASS iff the reply contains the token verbatim
     (case-sensitive substring). Computed by the harness from (seed, turn), so the model
     has to retrieve an exact string from a large context instead of guessing.

  2) json-schema
     The prompt shows a log line with request_id, retries, cached, duration_ms and status.
     It asks for exactly one JSON object. PASS iff the LAST balanced top-level JSON object
     in the reply parses, is an object, and every required key is present with the right
     type and the exact value taken from the log line: request_id int, retries int,
     cached bool, duration_ms int, status string. Extra keys are allowed; prose and code
     fences around the object are ignored.

  3) edit
     The prompt shows a small function that uses an identifier such as step_1_5 and asks
     for the lines changed by renaming it to a new identifier. The harness computes the
     exact replacement lines. PASS iff every expected replacement line appears verbatim
     in the reply (trailing whitespace ignored) and no reply line still contains the old
     identifier. Partial or re-indented edits fail.

  4) arithmetic (two variants alternate by turn)
     a) arithmetic: the reply's LAST standalone integer must equal (a*b+c) mod m for
        random a, b, c, m. b) regex: a log fragment contains several exact ERR-#### codes
        among decoys (ERR-#####, err-####, ERR-###, XERR-####); the reply must list
        exactly the true codes, sorted, and nothing else. Both are computed from the seed.

  5) multiturn (needs --turns >= 2)
     Turn 1 defines a passphrase MT-XXXXXXXXXX and a number n and asks for READY. Turn 2
     asks for the passphrase: PASS iff the exact passphrase is in the reply. Turn 3 asks
     for n*7+3: PASS iff the last integer matches. Turn 4 asks for
     '<passphrase>-<n*7+3>': PASS iff that exact string is in the reply. Later turns
     alternate passphrase and number recall. This is a consistency check: turn 2 cannot be
     answered from the turn-2 prompt alone, only from turn 1 in the same conversation.

PROMPT SIZE
  Every user message is padded with deterministic filler text (no digits, so it cannot
  impersonate an answer) to at least --token-len characters; an instruction longer than
  --token-len is sent as is. History is kept, so turn k of a task carries roughly
  k * --token-len characters of user content. That is deliberate: it exercises prefill and
  KV growth the way a real coding agent does.

METRICS (all recorded in the JSON written to --out)
  tasks/hour            solved tasks / (measured wall time in hours). Warm-up is excluded.
  success rate          solved tasks / attempted tasks.
  clean rate            solved tasks with zero retries and zero timeouts / attempted tasks.
  check pass rate       turn checks passed / turn checks evaluated (includes re-asks).
  TTCS p50/p95          time-to-correct-solution: from task start to the end of the last
                        turn that passed, over solved tasks only, retries and tool waits
                        included.
  TTFT p50/p95          per request, from send to the first streamed chunk. Omitted (null)
                        when the server does not stream; never estimated from non-stream
                        latency.
  retries / timeouts    counted separately, never merged: retries are re-asks after a
                        rejected check; timeouts are requests that exceeded --timeout.
  tokens/task           (prompt + completion) tokens of every measured attempt / tasks.
                        Usage comes from the server; if it is missing, it is estimated at
                        len/chars-per-token and tokens.estimated is set.
  queue delay p50/p95   from run start (all tasks are enqueued then) to the task's first
                        request: the time a task waited for a free slot.
  per-slot starvation   a slot is starved when it is idle while at least one task anywhere
                        has not started yet. With a deterministic round-robin slot queue
                        this measures load imbalance: fast slots run dry while slow slots
                        still hold unstarted work.
  fairness              per-task service time (TTCS) p50/p95/p99, not just the mean, and
                        with --ar-baseline FILE the count and share of tasks slower than
                        that previous run's per-task service times (matched by task
                        index). An aggregate can improve while a tail gets worse: Cadence
                        (arXiv 2612.04294) measured +13 % throughput at 112 requests/step
                        while 26 % of requests ran slower than plain autoregressive
                        decoding.

SERVER REQUIREMENTS
  Only two endpoints are used, both read-only with respect to the server:
    GET  <base>/v1/models         readiness and model id (fallback readiness: /health)
    POST <base>/v1/chat/completions
  The chat endpoint must accept the OpenAI body {model, messages, max_tokens, temperature}
  and return choices[0].message.content. Streaming (stream=true, SSE 'data:' chunks) is
  strongly recommended because it is the only source of TTFT; stream_options
  {"include_usage": true} is used for exact token counts when accepted (the harness falls
  back to stream-without-usage, then to non-streaming, and records which mode was used).
  chat_template_kwargs.enable_thinking is sent only with --thinking on/off. The endpoint
  must tolerate --slots concurrent connections; no function calling or tools are used.

WHAT IS RECORDED
  <out>: config, server probe, warm summary, run wall time, counts, rates, latency, TTFT,
  tokens, queue delay, starvation per slot, fairness (per-task service distribution, the
  slow-task share against --ar-baseline and a per-task service/baseline/delta table), and
  one record per task (turns, attempts, per-turn result, reply snippet, tokens). --compare
  reads two such files and prints the same fields side by side with deltas and a
  config-mismatch warning.

  --self-test runs the whole checking and accounting path against synthetic replies and a
  fake transport; it needs no server and no GPU.
"""
import argparse
import contextlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

try:
    import requests
except ImportError:
    requests = None

VERSION = 1
DEFAULT_URL = "http://127.0.0.1:8080"
TASK_TYPES = ("exact-answer", "json-schema", "edit", "arithmetic", "multiturn")
DEFAULT_MIX = ",".join(TASK_TYPES)
CHARS_PER_TOKEN = 4.0
TOKEN_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
SYS = (
    "You are a coding agent working inside a repository checkout. Follow the requested "
    "output format exactly: when asked for one line, one JSON object, one integer or one "
    "identifier, reply with only that, with no prose and no code fence. The repository "
    "context in each request is verbatim and authoritative; never invent values that are "
    "not in it."
)
FILLER_UNIT = (
    "The service reads the request, validates the payload, and writes the record to the "
    "store. A background worker retries the operation when the upstream host answers "
    "slowly. Logs show the same ordering every time the replay runs. "
)
CONTEXT_HEADER = "\n\n=== repository context (verbatim; the only authoritative source) ===\n"
CONFIG_KEYS = (
    "url", "model", "slots", "turns", "tool_wait", "token_len", "max_tokens", "warm",
    "seeds", "mix", "tasks", "temperature", "thinking", "timeout", "task_timeout",
    "retries", "arrivals", "arrival_rate",
)



def rnd(value, places=4):
    if value is None:
        return None
    return round(float(value), places)


def pct(values, q):
    """Linear-interpolated percentile (q in [0, 1]) over the values that are not None."""
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return rnd(vals[0])
    pos = (len(vals) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    return rnd(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo))


def mean(values):
    vals = [float(v) for v in values if v is not None]
    return rnd(sum(vals) / len(vals)) if vals else None


def fmt(value, places=2):
    if value is None:
        return "n/a"
    return ("%." + str(int(places)) + "f") % float(value)


def snippet(text, limit=160):
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]


def as_text(text):
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n")


def _ints(text):
    """Standalone decimal integers in text, in order ('ERR-1234' does not count)."""
    found = []
    for raw in re.findall(r"(?<![0-9.])-?\d+(?![0-9.])", as_text(text)):
        try:
            found.append(int(raw))
        except ValueError:
            pass
    return found


def codes_in(text):
    """Exact ERR-#### codes in text, sorted and de-duplicated; decoys do not match."""
    found = re.findall(r"(?<![A-Za-z0-9])ERR-\d{4}(?!\d)", as_text(text))
    return sorted(set(found))


def last_json_object(text):
    """The last balanced top-level {...} in text that parses, or None."""
    spans = []
    depth = 0
    start = None
    in_string = False
    escaped = False
    text = as_text(text)
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                spans.append((start, index + 1))
                start = None
    for begin, end in reversed(spans):
        try:
            return json.loads(text[begin:end])
        except Exception:
            continue
    return None


def context_block(chars):
    """Deterministic filler of about the given number of characters: no digits."""
    if chars <= 0:
        return ""
    raw = (FILLER_UNIT * (chars // len(FILLER_UNIT) + 2))[:chars]
    return "\n".join(raw[i:i + 110] for i in range(0, len(raw), 110))


def pad_message(head, cfg, rng, extra=None):
    """head plus a padded context block, at least --token-len characters in total."""
    target = int(cfg.get("token_len") or 0)
    budget = target - len(head) - len(CONTEXT_HEADER)
    if budget <= 0:
        return head
    body = context_block(budget)
    if extra and body:
        cut = body.find("\n", rng.randrange(0, max(1, len(body))))
        if cut < 0:
            cut = len(body)
        body = body[:cut] + "\n" + extra + "\n" + body[cut:]
    return head + CONTEXT_HEADER + body



def _turn(prompt, check, gold, counter, expect):
    return {"prompt": prompt, "check": check, "gold": gold, "counter": counter, "expect": expect}


def _turn_exact(seed, turn, cfg):
    """Check 1: the reply must contain the exact canary token embedded in the context."""
    rng = random.Random("exact-answer:%d:%d" % (seed, turn))
    token = "KX-" + "".join(rng.choice(TOKEN_ALPHABET) for _ in range(12))
    name = "CANARY_%03d" % rng.randrange(1, 1000)
    head = ("A repository checkout is reproduced below. Exactly one line assigns a value to "
            "%s.\nReply with only that value, on one line, with no quotes and no other "
            "text.\n" % name)
    prompt = pad_message(head, cfg, rng, extra='%s = "%s"' % (name, token))

    def check(reply):
        if token in as_text(reply):
            return True, "contains the exact canary"
        return False, "canary %s missing" % token

    return _turn(prompt, check, token, "WRONG", "exact string %s" % token)


def _turn_json(seed, turn, cfg):
    """Check 2: the last JSON object must carry the fields with the exact values and types."""
    rng = random.Random("json-schema:%d:%d" % (seed, turn))
    request_id = rng.randrange(1000, 100000)
    retries = rng.randrange(0, 6)
    cached = rng.choice((True, False))
    duration = rng.randrange(20, 9000)
    status = rng.choice(("complete", "partial", "queued", "degraded"))
    stamp = "2026-12-14T%02d:%02d:%02dZ" % (rng.randrange(0, 24), rng.randrange(0, 60),
                                            rng.randrange(0, 60))
    line = "%s %s service=indexer request_id=%d retries=%d cached=%s duration_ms=%d status=%s" % (
        stamp, rng.choice(("INFO", "WARN")), request_id, retries,
        "true" if cached else "false", duration, status)
    want = {"request_id": request_id, "retries": retries, "cached": cached,
            "duration_ms": duration, "status": status}
    head = ("Parse this log line:\n\n  %s\n\n"
            "Reply with exactly one JSON object and nothing else (no prose, no code "
            "fence).\nRequired keys, types and values taken from the line:\n"
            "  request_id  integer\n  retries     integer\n  cached      boolean\n"
            "  duration_ms integer\n  status      string\n" % line)
    prompt = pad_message(head, cfg, rng)

    def check(reply):
        obj = last_json_object(reply)
        if not isinstance(obj, dict):
            return False, "no JSON object in the reply"
        for key in want:
            if key not in obj:
                return False, "JSON is missing key %s" % key
            expected = want[key]
            got = obj[key]
            if isinstance(expected, bool):
                if not isinstance(got, bool) or got != expected:
                    return False, "JSON key %s != %r" % (key, expected)
            elif isinstance(expected, int):
                if isinstance(got, bool) or not isinstance(got, int) or got != expected:
                    return False, "JSON key %s != %r" % (key, expected)
            else:
                if not isinstance(got, str) or got != expected:
                    return False, "JSON key %s != %r" % (key, expected)
        return True, "JSON schema matched"

    gold = json.dumps(want, sort_keys=True)
    counter = json.dumps(dict(want, retries=(retries + 7) % 10), sort_keys=True)
    return _turn(prompt, check, gold, counter, "JSON " + gold)


def _turn_edit(seed, turn, cfg):
    """Check 3: the reply must contain the exact renamed source lines, old name gone."""
    rng = random.Random("edit:%d:%d" % (seed, turn))
    old = "step_%d_%d" % (rng.randrange(1, 10), rng.randrange(1, 10))
    new = "%s_rows_%02x" % (rng.choice(("fold", "sweep", "merge", "lift")), rng.randrange(256))
    while old in new:
        new = "%s_rows_%02x" % (rng.choice(("fold", "sweep", "merge", "lift")),
                                rng.randrange(256))
    code = ("def reconcile(rows):\n"
            "    cleaned = normalize(rows)\n"
            "    total = %s(cleaned)\n"
            "    if total is None:\n"
            "        return %s(cleaned)\n"
            "    return total" % (old, old))
    want_lines = [line.replace(old, new) for line in code.split("\n") if old in line]
    head = ("Rename the identifier %s to %s in this function and change nothing else.\n\n"
            "%s\n\nReply with only the changed lines exactly as they must appear in the "
            "file, one line per line, preserving indentation and spacing. Do not include "
            "unchanged lines and do not use a code fence.\n" % (old, new, code))
    prompt = pad_message(head, cfg, rng)

    def check(reply):
        lines = [line.rstrip() for line in as_text(reply).split("\n")]
        present = set(lines)
        if any(line.rstrip() not in present for line in want_lines):
            return False, "replacement line(s) missing or not exact"
        if any(old in line for line in lines if line.strip()):
            return False, "old identifier is still present in a reply line"
        return True, "replacement lines exact"

    gold = "\n".join(want_lines)
    counter = gold.replace(new, new + "X")
    return _turn(prompt, check, gold, counter, "exact line(s): " + " | ".join(want_lines))


def _turn_arith_number(seed, turn, cfg, rng):
    a = rng.randrange(11, 98)
    b = rng.randrange(11, 98)
    c = rng.randrange(1, 50)
    m = rng.randrange(13, 200)
    value = (a * b + c) % m
    head = ("Compute (a * b + c) mod m with a=%d, b=%d, c=%d, m=%d.\n"
            "Reply with only the resulting integer and nothing else.\n" % (a, b, c, m))
    prompt = pad_message(head, cfg, rng)

    def check(reply):
        numbers = _ints(reply)
        if not numbers:
            return False, "no integer in the reply"
        if numbers[-1] != value:
            return False, "last integer %d != %d" % (numbers[-1], value)
        return True, "computed integer matched"

    return _turn(prompt, check, str(value), str(value + 1), "integer %d" % value)


def _turn_arith_regex(seed, turn, cfg, rng):
    count = 3 + rng.randrange(0, 3)
    basis = sorted(set(rng.randrange(1000, 10000) for _ in range(count)))
    codes = ["ERR-%04d" % value for value in basis]
    decoys = ["ERR-%05d" % rng.randrange(10000, 99999),
              "err-%04d" % rng.randrange(1000, 10000),
              "ERR-%03d" % rng.randrange(100, 1000),
              "XERR-%04d" % rng.randrange(1000, 10000)]
    pool = list(codes) + list(decoys)
    rng.shuffle(pool)
    lines = ["2026-12-14T00:%02d:%02dZ WARN code=%s unit=indexer" % (
        rng.randrange(0, 60), rng.randrange(0, 60), token) for token in pool]
    head = ("Log fragment:\n\n%s\n\n"
            "Extract every code that matches ERR-#### exactly (uppercase ERR, a hyphen, "
            "exactly four digits). The fragment also contains near misses: do not include "
            "them.\nReply with only the matches, sorted ascending, comma-separated, and "
            "nothing else.\n" % "\n".join(lines))
    prompt = pad_message(head, cfg, rng)

    def check(reply):
        got = codes_in(reply)
        if got != codes:
            return False, "codes %r != %r" % (got[:6], codes[:6])
        return True, "code set matched"

    gold = ", ".join(codes)
    counter = ", ".join(codes[:-1]) if len(codes) > 1 else "ERR-0000"
    return _turn(prompt, check, gold, counter, "codes " + gold)


def _turn_arith(seed, turn, cfg):
    """Check 4: arithmetic variant on even seeds/turns, regex variant on odd ones."""
    rng = random.Random("arithmetic:%d:%d" % (seed, turn))
    if (seed + turn) % 2 == 0:
        return _turn_arith_number(seed, turn, cfg, rng)
    return _turn_arith_regex(seed, turn, cfg, rng)


def _multi_state(seed, state):
    if "pass" not in state:
        rng = random.Random("multiturn:%d" % seed)
        state["pass"] = "MT-" + "".join(rng.choice(TOKEN_ALPHABET) for _ in range(10))
        state["num"] = rng.randrange(21, 98)
        state["value"] = state["num"] * 7 + 3
    return state


def _turn_multi(seed, turn, cfg, state):
    """Check 5: turn 2+ must recall or combine values defined in turn 1."""
    state = _multi_state(seed, state)
    rng = random.Random("multiturn:%d:%d" % (seed, turn))
    passphrase = state["pass"]
    value = state["value"]
    if turn == 0:
        head = ("Remember two values for the rest of this conversation: the passphrase is "
                "%s and the number is %d. You will be asked about them later.\n"
                "Reply with just the word READY.\n" % (passphrase, state["num"]))
        prompt = pad_message(head, cfg, rng)

        def check(reply):
            if re.search(r"\bready\b", as_text(reply), re.I):
                return True, "acknowledged"
            return False, "READY missing"

        return _turn(prompt, check, "READY", "WAIT", "READY")
    if turn == 1:
        head = ("What was the passphrase I gave you at the start of this conversation? "
                "Reply with just the passphrase.\n")
        prompt = pad_message(head, cfg, rng)

        def check(reply):
            if passphrase in as_text(reply):
                return True, "passphrase recalled"
            return False, "passphrase not recalled"

        return _turn(prompt, check, passphrase, "MT-WRONGVALUE",
                     "passphrase %s" % passphrase)
    if turn == 2:
        head = ("Multiply the number I gave you at the start of this conversation by 7 and "
                "add 3. Reply with just the integer.\n")
        prompt = pad_message(head, cfg, rng)

        def check(reply):
            numbers = _ints(reply)
            if numbers and numbers[-1] == value:
                return True, "recalled number used correctly"
            return False, "wrong or missing integer"

        return _turn(prompt, check, str(value), str(value + 1), "integer %d" % value)
    if turn == 3:
        combined = "%s-%d" % (passphrase, value)
        head = ("Reply with the passphrase, then a hyphen, then the number you computed in "
                "the previous turn. Nothing else.\n")
        prompt = pad_message(head, cfg, rng)

        def check(reply):
            if combined in as_text(reply):
                return True, "passphrase and number combined"
            return False, "combined answer missing"

        return _turn(prompt, check, combined, "%s-%d" % (passphrase, value + 1),
                     "exact string %s" % combined)
    if turn % 2 == 0:
        head = "What was the passphrase I gave you at the start of this conversation? Reply with just the passphrase.\n"
        prompt = pad_message(head, cfg, rng)

        def check(reply):
            if passphrase in as_text(reply):
                return True, "passphrase recalled later"
            return False, "passphrase not recalled later"

        return _turn(prompt, check, passphrase, "MT-WRONGVALUE",
                     "passphrase %s" % passphrase)
    head = ("What number did the number I gave you at the start become after multiplying "
            "by 7 and adding 3? Reply with just the integer.\n")
    prompt = pad_message(head, cfg, rng)

    def check(reply):
        numbers = _ints(reply)
        if numbers and numbers[-1] == value:
            return True, "number recalled later"
        return False, "wrong or missing integer later"

    return _turn(prompt, check, str(value), str(value + 1), "integer %d" % value)


def build_task(spec, cfg):
    """One task: spec = {index, seed, slot, type}; returns prompts and deterministic checks."""
    ttype = spec["type"]
    seed = spec["seed"]
    turns = []
    state = {}
    for turn_index in range(max(1, int(cfg["turns"]))):
        if ttype == "exact-answer":
            turn = _turn_exact(seed, turn_index, cfg)
        elif ttype == "json-schema":
            turn = _turn_json(seed, turn_index, cfg)
        elif ttype == "edit":
            turn = _turn_edit(seed, turn_index, cfg)
        elif ttype == "arithmetic":
            turn = _turn_arith(seed, turn_index, cfg)
        elif ttype == "multiturn":
            turn = _turn_multi(seed, turn_index, cfg, state)
        else:
            raise SystemExit("unknown task type %r" % ttype)
        turns.append(turn)
    return {"index": spec["index"], "seed": seed, "slot": spec["slot"], "type": ttype,
            "turns": turns}


def build_specs(cfg):
    """Deterministic round-robin assignment: task i -> slot i % slots."""
    total = int(cfg["tasks"] or 0)
    if total <= 0:
        total = int(cfg["slots"]) * len(cfg["seeds"])
    seeds = cfg["seeds"]
    mix = cfg["mix"]
    specs = []
    for index in range(total):
        specs.append({"index": index, "seed": seeds[index % len(seeds)],
                      "slot": index % max(1, int(cfg["slots"])),
                      "type": mix[index % len(mix)]})
    return specs



def _endpoints(url):
    """(models_url, chat_url, health_url) for a base URL that may or may not end in /v1."""
    base = url.rstrip("/")
    if base.endswith("/v1"):
        api = base
        root = base[:-3]
    else:
        api = base + "/v1"
        root = base
    return api + "/models", api + "/chat/completions", root + "/health"


def wait_server(cfg):
    """Poll /v1/models (then /health) until the server answers. Returns (models, last_error)."""
    if requests is None:
        raise SystemExit("python 'requests' is required for a live run: pip install requests")
    deadline = time.monotonic() + float(cfg["wait"])
    last_error = "no attempt"
    while True:
        try:
            response = requests.get(cfg["models_url"], timeout=5)
            if response.status_code == 200:
                try:
                    payload = response.json()
                except Exception:
                    payload = {}
                items = None
                if isinstance(payload, dict):
                    items = payload.get("data")
                    if items is None:
                        items = payload.get("models")
                models = []
                for item in items or []:
                    if isinstance(item, dict):
                        name = item.get("id") or item.get("model") or item.get("name")
                        if name:
                            models.append(str(name))
                return models, None
            last_error = "http %d from %s" % (response.status_code, cfg["models_url"])
        except Exception as exc:
            last_error = "%s: %s" % (type(exc).__name__, snippet(exc, 120))
        try:
            health = requests.get(cfg["health_url"], timeout=3)
            if health.status_code == 200:
                last_error = "chat endpoint not verified (%s)" % last_error
        except Exception:
            pass
        if time.monotonic() >= deadline:
            return None, last_error
        time.sleep(1.0)


def _usage_counts(result, text, prompt_chars):
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is None:
        prompt_tokens = usage.get("input_tokens")
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = usage.get("output_tokens")
    estimated = False
    if not prompt_tokens:
        prompt_tokens = int(round(prompt_chars / CHARS_PER_TOKEN))
        estimated = True
    if completion_tokens is None or (completion_tokens == 0 and text):
        completion_tokens = int(round(len(text) / CHARS_PER_TOKEN)) if text else 0
        estimated = True
    result["prompt_tokens"] = int(prompt_tokens or 0)
    result["completion_tokens"] = int(completion_tokens or 0)
    result["estimated"] = estimated


def _absorb_stream_chunk(chunk, result, parts):
    if not isinstance(chunk, dict):
        return
    usage = chunk.get("usage")
    if isinstance(usage, dict) and usage:
        result["usage"] = usage
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict):
            piece = delta.get("content")
            if isinstance(piece, list):
                piece = "".join(part.get("text") or "" for part in piece
                                if isinstance(part, dict))
            if isinstance(piece, str) and piece:
                parts.append(piece)
        message = choice.get("message")
        if isinstance(message, dict) and not parts:
            piece = message.get("content")
            if isinstance(piece, list):
                piece = "".join(part.get("text") or "" for part in piece
                                if isinstance(part, dict))
            if isinstance(piece, str) and piece:
                parts.append(piece)


def _read_stream(response, result, started):
    parts = []
    raw_lines = []
    for raw in response.iter_lines(decode_unicode=True):
        if raw is None:
            continue
        line = raw.strip()
        if not line:
            continue
        if line.startswith(":"):
            continue
        if not line.startswith("data:"):
            raw_lines.append(line)
            continue
        if result["ttft_s"] is None:
            result["ttft_s"] = rnd(time.monotonic() - started, 4)
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except Exception:
            continue
        _absorb_stream_chunk(chunk, result, parts)
    text = "".join(parts)
    if not text and raw_lines:
        try:
            payload = json.loads("\n".join(raw_lines))
            _absorb_stream_chunk(payload, result, parts)
            text = "".join(parts)
            result["streamed"] = False
        except Exception:
            pass
    result["text"] = text


def _read_json(response, result):
    try:
        payload = response.json()
    except Exception as exc:
        result["error"] = "invalid JSON response: %s" % snippet(exc, 120)
        return
    choices = payload.get("choices") if isinstance(payload, dict) else None
    text = ""
    if isinstance(choices, list) and choices:
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        piece = message.get("content")
        if isinstance(piece, list):
            piece = "".join(part.get("text") or "" for part in piece if isinstance(part, dict))
        text = piece if isinstance(piece, str) else ""
    result["text"] = text
    if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
        result["usage"] = payload["usage"]
    result["streamed"] = False


def chat_completion(cfg, messages, max_tokens, read_timeout=None):
    """One chat request. Never raises: the outcome is in the returned dict."""
    result = {"text": "", "error": None, "timeout": False, "status": None, "ttft_s": None,
              "latency_s": None, "prompt_tokens": 0, "completion_tokens": 0, "usage": None,
              "estimated": False, "streamed": bool(cfg.get("stream"))}
    if requests is None:
        result["error"] = "python 'requests' is not installed"
        return result
    prompt_chars = sum(len(str(message.get("content") or "")) for message in messages)
    body = {"model": cfg.get("model") or "", "messages": messages,
            "max_tokens": int(max_tokens), "temperature": float(cfg["temperature"])}
    if cfg.get("stream"):
        body["stream"] = True
        if cfg.get("usage_in_stream"):
            body["stream_options"] = {"include_usage": True}
    if cfg.get("thinking") in ("on", "off"):
        body["chat_template_kwargs"] = {"enable_thinking": cfg["thinking"] == "on"}
    timeout = (float(cfg["connect_timeout"]), float(read_timeout or cfg["timeout"]))
    started = time.monotonic()
    response = None
    try:
        response = requests.post(cfg["chat_url"], json=body, stream=bool(cfg.get("stream")),
                                 timeout=timeout)
        result["status"] = response.status_code
        if response.status_code != 200:
            try:
                detail = snippet(response.text, 300)
            except Exception:
                detail = ""
            result["error"] = "http %d %s" % (response.status_code, detail)
        elif cfg.get("stream"):
            _read_stream(response, result, started)
        else:
            _read_json(response, result)
    except requests.exceptions.Timeout:
        result["timeout"] = True
        result["error"] = "request timed out after %.1fs" % (time.monotonic() - started)
    except Exception as exc:
        elapsed = time.monotonic() - started
        if elapsed >= timeout[1] - 0.5:
            result["timeout"] = True
        result["error"] = "%s: %s" % (type(exc).__name__, snippet(exc, 160))
    finally:
        result["latency_s"] = rnd(time.monotonic() - started, 4)
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
    _usage_counts(result, result.get("text") or "", prompt_chars)
    return result


def probe_transport(cfg):
    """Verify chat works and learn whether streaming and streamed usage are supported."""
    if requests is None:
        raise SystemExit("python 'requests' is required for a live run: pip install requests")
    cfg["stream"] = True
    cfg["usage_in_stream"] = True
    attempts = []
    result = None
    for attempt in range(3):
        result = chat_completion(cfg, [{"role": "user", "content": "Reply with the single word OK."}], 8)
        mode = "json"
        if cfg["stream"]:
            mode = "stream+usage" if cfg["usage_in_stream"] else "stream"
        attempts.append({"mode": mode, "status": result.get("status"),
                         "error": snippet(result.get("error"), 200)})
        if result.get("status") == 200:
            break
        lowered = str(result.get("error") or "").lower()
        if result.get("status") in (400, 404, 422) and cfg["usage_in_stream"] and (
                "stream_options" in lowered or "include_usage" in lowered):
            cfg["usage_in_stream"] = False
            continue
        if result.get("status") in (400, 404, 422) and cfg["stream"]:
            cfg["stream"] = False
            continue
        if attempt < 2 and (result.get("status") is None or
                            int(result.get("status") or 0) >= 500):
            time.sleep(2.0)
            continue
        break
    if result is None or result.get("status") != 200:
        raise SystemExit("the server at %s did not answer a chat probe: %s. This tool "
                         "never starts a server; start it first." % (
                             cfg["url"], snippet(result.get("error") if result else "no response", 400)))
    if result.get("streamed") is False:
        cfg["stream"] = False
    return {"stream": bool(cfg["stream"]), "usage_in_stream": bool(cfg["usage_in_stream"]),
            "attempts": attempts, "reply": snippet(result.get("text"), 80),
            "prompt_tokens": result.get("prompt_tokens"),
            "completion_tokens": result.get("completion_tokens"),
            "estimated_tokens": bool(result.get("estimated"))}



def _turn_record(turn_index, attempt, result, ok, why):
    return {"i": turn_index, "attempt": attempt, "ok": bool(ok), "why": snippet(why, 160),
            "reply": snippet(result.get("text"), 200),
            "latency_s": result.get("latency_s"), "ttft_s": result.get("ttft_s"),
            "prompt_tokens": int(result.get("prompt_tokens") or 0),
            "completion_tokens": int(result.get("completion_tokens") or 0),
            "error": snippet(result.get("error"), 160) if result.get("error") else None}


def run_task(cfg, task, slot, run_start):
    """Run every turn of a task; a deterministic check decides success. Never raises."""
    started = time.monotonic()
    record = {"index": task["index"], "seed": task["seed"], "slot": slot,
              "type": task["type"], "solved": False,
              "turns_total": len(task["turns"]), "turns_ok": 0, "checks": 0,
              "retries": 0, "timeouts": 0, "errors": 0, "deadline_hit": False,
              "ttcs_s": None, "fail": None,
              "start_s": rnd(started - run_start, 4),
              "queue_delay_s": rnd(started - run_start, 4), "end_s": None,
              "prompt_tokens": 0, "completion_tokens": 0, "estimated_tokens": False,
              "ttfts": [], "turns": []}
    messages = [{"role": "system", "content": SYS}]
    deadline = started + float(cfg["task_timeout"])
    solved = True
    for turn_index, turn in enumerate(task["turns"]):
        if time.monotonic() > deadline:
            record["deadline_hit"] = True
            record["fail"] = "task deadline exceeded before turn %d" % (turn_index + 1)
            solved = False
            break
        messages.append({"role": "user", "content": turn["prompt"]})
        attempts = 0
        while True:
            remaining = max(1.0, deadline - time.monotonic())
            budget = min(float(cfg["timeout"]), remaining)
            result = chat_completion(cfg, messages, cfg["max_tokens"], read_timeout=budget)
            record["checks"] += 1
            if result.get("ttft_s") is not None:
                record["ttfts"].append(rnd(result["ttft_s"]))
            record["prompt_tokens"] += int(result.get("prompt_tokens") or 0)
            record["completion_tokens"] += int(result.get("completion_tokens") or 0)
            if result.get("estimated"):
                record["estimated_tokens"] = True
            attempts += 1
            if result.get("error"):
                if result.get("timeout"):
                    record["timeouts"] += 1
                else:
                    record["errors"] += 1
                ok, why = False, "request error: %s" % snippet(result.get("error"), 120)
            else:
                try:
                    ok, why = turn["check"](result.get("text") or "")
                except Exception as exc:
                    ok, why = False, "check raised %r" % (exc,)
            if ok:
                record["turns_ok"] += 1
                record["turns"].append(_turn_record(turn_index, attempts, result, True, why))
                messages.append({"role": "assistant", "content": result.get("text") or ""})
                break
            record["turns"].append(_turn_record(turn_index, attempts, result, False, why))
            if result.get("timeout") or attempts > int(cfg["retries"]):
                record["fail"] = "turn %d: %s" % (turn_index + 1, snippet(why, 160))
                solved = False
                break
            record["retries"] += 1
            messages.append({"role": "assistant", "content": result.get("text") or ""})
            messages.append({"role": "user", "content": (
                "Your previous answer was rejected by the automatic check (%s). Answer the "
                "request above again and reply with only what was asked." % snippet(why, 100))})
        if not solved:
            break
        if turn_index < len(task["turns"]) - 1 and float(cfg["tool_wait"]) > 0:
            time.sleep(float(cfg["tool_wait"]))
    record["end_s"] = rnd(time.monotonic() - run_start, 4)
    if solved:
        record["solved"] = True
        record["ttcs_s"] = rnd(time.monotonic() - started, 4)
        record["fail"] = None
    return record


def _error_record(task, slot, run_start, exc):
    started = time.monotonic()
    return {"index": task.get("index", -1), "seed": task.get("seed", 0), "slot": slot,
            "type": task.get("type", "unknown"), "solved": False,
            "turns_total": len(task.get("turns") or []), "turns_ok": 0, "checks": 0,
            "retries": 0, "timeouts": 0, "errors": 1, "deadline_hit": False,
            "ttcs_s": None, "fail": "harness error: %r" % (exc,),
            "start_s": rnd(started - run_start, 4),
            "queue_delay_s": rnd(started - run_start, 4),
            "end_s": rnd(time.monotonic() - run_start, 4),
            "prompt_tokens": 0, "completion_tokens": 0, "estimated_tokens": False,
            "ttfts": [], "turns": []}


def execute_tasks(cfg, tasks, run_start):
    """Run tasks on per-slot queues (task i is pre-assigned to slot i % slots)."""
    records = []
    lock = threading.Lock()
    by_slot = {}
    slots = max(1, int(cfg["slots"]))
    rate = (float(cfg.get("arrival_rate") or 0.0)
            if cfg.get("arrivals") == "drain" else 0.0)
    order = {id(task): index for index, task in enumerate(tasks)}
    for task in tasks:
        by_slot.setdefault(int(task.get("slot", 0)) % slots, []).append(task)

    def worker(slot, queue):
        for task in queue:
            scheduled = None
            if rate > 0:
                scheduled = order.get(id(task), 0) / rate
                delay = run_start + scheduled - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            try:
                record = run_task(cfg, task, slot, run_start)
            except Exception as exc:
                record = _error_record(task, slot, run_start, exc)
            record["scheduled_start_s"] = rnd(scheduled) if scheduled is not None else None
            record["start_lag_s"] = (rnd(float(record.get("start_s") or 0.0) - scheduled)
                                     if scheduled is not None else None)
            with lock:
                records.append(record)

    with ThreadPoolExecutor(max_workers=max(1, len(by_slot))) as pool:
        futures = [pool.submit(worker, slot, queue) for slot, queue in sorted(by_slot.items())]
        for future in futures:
            future.result()
    records.sort(key=lambda item: item["index"])
    return records


def run_warm(cfg, count):
    """Discarded warm-up tasks: their records never enter the measured result."""
    count = max(0, int(count))
    if not count:
        return {"tasks": 0, "solved": 0, "wall_s": 0.0}
    specs = []
    for index in range(count):
        specs.append({"index": -1 - index, "seed": 1000 + index,
                      "slot": index % max(1, int(cfg["slots"])),
                      "type": cfg["mix"][index % len(cfg["mix"])]})
    tasks = [build_task(spec, cfg) for spec in specs]
    started = time.monotonic()
    records = execute_tasks(cfg, tasks, started)
    wall = time.monotonic() - started
    solved = sum(1 for record in records if record.get("solved"))
    print("warm: %d task(s) discarded, %d solved, %.1f s" % (count, solved, wall))
    return {"tasks": count, "solved": solved, "wall_s": rnd(wall)}



def _idle_intervals(intervals, wall):
    gaps = []
    cursor = 0.0
    for start, end in sorted(intervals):
        if start > cursor + 1e-9:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < wall - 1e-9:
        gaps.append((cursor, wall))
    return gaps


def _in_flight(records, wall):
    events = []
    busy = 0.0
    for record in records:
        start = max(0.0, float(record.get("start_s") or 0.0))
        end = float(record.get("end_s") or 0.0)
        if wall > 0:
            start = min(start, wall)
            end = min(end, wall)
        end = max(start, end)
        busy += end - start
        events.append((start, 1))
        events.append((end, -1))
    events.sort(key=lambda event: (event[0], event[1]))
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return {"mean_in_flight": rnd(busy / wall) if wall > 0 else None,
            "peak_in_flight": peak}



BASELINE_CONFIG_KEYS = ("slots", "turns", "tool_wait", "token_len", "max_tokens",
                        "warm", "arrivals")


def _signed(value):
    return "n/a" if value is None else "%+.2f" % float(value)


def service_distribution(values):
    """p50/p95/p99 (plus mean/min/max) over the service times that exist."""
    vals = [float(v) for v in values if v is not None]
    return {"p50_s": pct(vals, 0.5), "p95_s": pct(vals, 0.95), "p99_s": pct(vals, 0.99),
            "mean_s": mean(vals),
            "min_s": rnd(min(vals)) if vals else None,
            "max_s": rnd(max(vals)) if vals else None,
            "n": len(vals)}


def service_time(record):
    """First request to correct solution; None when the task never got there."""
    if not record.get("solved") or record.get("ttcs_s") is None:
        return None
    return float(record["ttcs_s"])


def load_ar_baseline(path):
    """Per-task service times of an earlier agentload run, keyed by task index."""
    try:
        payload = load_result(path)
    except SystemExit as exc:
        raise SystemExit("--ar-baseline: %s" % (exc,))
    per_task = {}
    for record in payload.get("tasks") or []:
        if not isinstance(record, dict) or record.get("index") is None:
            continue
        service = service_time(record)
        if service is not None:
            per_task[int(record["index"])] = service
    config = payload.get("config") or {}
    return {"path": os.path.abspath(str(path)),
            "model": payload.get("model") or "", "url": payload.get("url") or "",
            "note": payload.get("note") or "",
            "config": {key: config.get(key) for key in BASELINE_CONFIG_KEYS},
            "tasks": per_task,
            "service": service_distribution(per_task.values())}


def build_fairness(cfg, records, baseline=None):
    """Distribution of goodput across tasks, not just its average.

    A run can win on the aggregate and still starve a tail (Cadence, arXiv 2612.04294:
    +13 % throughput at 112 requests/step, 26 % of requests slower than plain AR).
    service is per-task TTCS; with --ar-baseline each task is matched by index against
    that run's service time and service_s > baseline_s counts as slower.
    """
    solved = [record for record in records if record.get("solved")]
    services = [value for value in (service_time(record) for record in records)
                if value is not None]
    rows = []
    deltas = []
    comparable = 0
    slower = 0
    baseline_tasks = baseline["tasks"] if baseline is not None else {}
    for record in records:
        index = record.get("index")
        service = service_time(record)
        reference = (baseline_tasks.get(int(index))
                     if baseline is not None and index is not None else None)
        delta = None
        is_slower = None
        if service is not None and reference is not None:
            delta = rnd(service - reference)
            is_slower = delta > 0
            comparable += 1
            deltas.append(delta)
            if is_slower:
                slower += 1
        rows.append({"task": index, "seed": record.get("seed"),
                     "type": record.get("type"), "solved": bool(record.get("solved")),
                     "service_s": rnd(service), "baseline_s": rnd(reference),
                     "delta_s": delta, "slower": is_slower})
    worst = sorted([{"task": row["task"], "delta_s": row["delta_s"]} for row in rows
                    if row["slower"]], key=lambda item: item["delta_s"], reverse=True)[:3]
    if baseline is None:
        block = None
        note = ("no --ar-baseline FILE: per-task service distribution only; the slow-task "
                "share is not computed")
    else:
        differed = ["%s %r vs %r" % (key, cfg.get(key), baseline["config"].get(key))
                    for key in BASELINE_CONFIG_KEYS
                    if cfg.get(key) != baseline["config"].get(key)]
        if cfg.get("model") != baseline["model"]:
            differed.append("model %r vs %r" % (cfg.get("model"), baseline["model"]))
        block = {"path": baseline["path"], "model": baseline["model"],
                 "url": baseline["url"], "note": baseline["note"],
                 "config": baseline["config"], "config_differs": differed,
                 "service": baseline["service"],
                 "rule": "slower = task service_s > the same task index's baseline ttcs_s",
                 "matched": comparable, "count_above": slower,
                 "share_above": rnd(slower / comparable) if comparable else None,
                 "delta_p50_s": pct(deltas, 0.5), "delta_p95_s": pct(deltas, 0.95),
                 "delta_max_s": rnd(max(deltas)) if deltas else None,
                 "worst": worst}
        if comparable:
            note = ("compared by task index against the baseline run; a task solved in "
                    "only one of the two runs has no delta")
        else:
            note = ("the baseline matched no solved task index: use the same --tasks, "
                    "--slots and --seeds as the baseline run")
    return {"basis": ("per-task TTCS: first request to correct solution, tool waits and "
                      "retries included; solved tasks only"),
            "service": service_distribution(services),
            "unsolved": len(records) - len(solved),
            "baseline": block, "note": note, "tasks": rows}


def fairness_lines(fairness):
    """The six printed lines: distribution, spread, and (with a baseline) the slow share."""
    service = fairness["service"]
    lines = [
        "fairness: service p50 %s s, p95 %s s, p99 %s s over %d solved task(s)" % (
            fmt(service["p50_s"]), fmt(service["p95_s"]), fmt(service["p99_s"]),
            service["n"]),
        "fairness: service spread min %s s, max %s s, mean %s s; %d unsolved task(s) "
        "have no service time" % (fmt(service["min_s"]), fmt(service["max_s"]),
                                  fmt(service["mean_s"]), fairness["unsolved"]),
    ]
    baseline = fairness["baseline"]
    if baseline is None:
        lines.extend([
            "fairness: no baseline: %s" % fairness["note"],
            "fairness: pass --ar-baseline <previous-run.json> to count tasks slower than "
            "that run and their share",
            "fairness: without it only the distribution is reported, by design",
            "fairness: per-task table (task, service_s, baseline_s, delta_s) is in the "
            "JSON under fairness.tasks",
        ])
        return lines
    differed = baseline.get("config_differs") or []
    share = baseline["share_above"]
    lines.append("fairness: vs baseline %s%s: %d of %d comparable task(s) slower (%s %%)" % (
        baseline["path"], (" [config differs: %s]" % "; ".join(differed)) if differed
        else "", baseline["count_above"], baseline["matched"],
        "n/a" if share is None else "%.1f" % (100.0 * share)))
    lines.append("fairness: delta p50 %s s, p95 %s s, max %s s (positive = slower)" % (
        _signed(baseline["delta_p50_s"]), _signed(baseline["delta_p95_s"]),
        _signed(baseline["delta_max_s"])))
    worst = baseline.get("worst") or []
    lines.append("fairness: worst task(s): %s" % (
        ", ".join("task %s %s s" % (item["task"], _signed(item["delta_s"]))
                  for item in worst) if worst else "none slower than the baseline"))
    lines.append("fairness: per-task table (task, service_s, baseline_s, delta_s) is in the "
                 "JSON under fairness.tasks")
    return lines


def aggregate(cfg, records, wall, server, warm, planned, started_at, ended_at,
              baseline=None):
    """Turn per-task records into the one result dict that --compare and the report use."""
    tasks = len(records)
    solved_records = [record for record in records if record.get("solved")]
    solved = len(solved_records)
    checks = sum(int(record.get("checks") or 0) for record in records)
    turn_passes = sum(int(record.get("turns_ok") or 0) for record in records)
    turns_planned = sum(int(record.get("turns_total") or 0) for record in records)
    retries = sum(int(record.get("retries") or 0) for record in records)
    timeouts = sum(int(record.get("timeouts") or 0) for record in records)
    errors = sum(int(record.get("errors") or 0) for record in records)
    deadlines = sum(1 for record in records if record.get("deadline_hit"))
    first_try = 0
    for record in records:
        for turn in record.get("turns") or []:
            if turn.get("ok") and int(turn.get("attempt") or 0) == 1:
                first_try += 1
    ttcs = [record.get("ttcs_s") for record in solved_records
            if record.get("ttcs_s") is not None]
    ttfts = [value for record in records for value in (record.get("ttfts") or [])
             if value is not None]
    queue = [record.get("queue_delay_s") for record in records
             if record.get("queue_delay_s") is not None]
    prompt_tokens = sum(int(record.get("prompt_tokens") or 0) for record in records)
    completion_tokens = sum(int(record.get("completion_tokens") or 0) for record in records)
    total_tokens = prompt_tokens + completion_tokens
    estimated = any(bool(record.get("estimated_tokens")) for record in records)
    clean = sum(1 for record in solved_records
                if not record.get("retries") and not record.get("timeouts"))
    failed_by_type = {}
    for record in records:
        if not record.get("solved"):
            key = record.get("type") or "unknown"
            failed_by_type[key] = failed_by_type.get(key, 0) + 1
    last_start = max([float(record.get("start_s") or 0.0) for record in records] or [0.0])
    slots = []
    starved_total = 0.0
    for slot in sorted(set(int(record.get("slot") or 0) for record in records)):
        slot_records = [record for record in records if int(record.get("slot") or 0) == slot]
        intervals = [(float(record.get("start_s") or 0.0),
                      float(record.get("end_s") or 0.0)) for record in slot_records]
        busy = sum(max(0.0, end - start) for start, end in intervals)
        starved = 0.0
        for start, end in _idle_intervals(intervals, wall):
            upper = min(end, last_start)
            if upper > start:
                starved += upper - start
        starved_total += starved
        slots.append({"slot": slot, "tasks": len(slot_records),
                      "solved": sum(1 for record in slot_records if record.get("solved")),
                      "busy_s": rnd(busy), "idle_s": rnd(max(0.0, wall - busy)),
                      "starved_s": rnd(starved),
                      "tokens": sum(int(record.get("prompt_tokens") or 0) +
                                    int(record.get("completion_tokens") or 0)
                                    for record in slot_records)})
    max_starved = max([slot["starved_s"] for slot in slots] or [0.0])
    hours = wall / 3600.0 if wall > 0 else 0.0
    in_flight = _in_flight(records, wall)
    return {
        "tool": "agentload", "version": VERSION,
        "url": cfg["url"], "model": cfg["model"], "note": cfg.get("note") or "",
        "started_at": started_at, "ended_at": ended_at,
        "config": {key: (list(cfg.get(key) or []) if key in ("seeds", "mix")
                         else cfg.get(key)) for key in CONFIG_KEYS},
        "server": server,
        "warm": warm,
        "run": {"wall_s": rnd(wall), "wall_hours": rnd(hours, 6),
                "tasks_planned": planned, "tasks_attempted": tasks},
        "counts": {"tasks": tasks, "solved": solved, "failed": tasks - solved,
                   "turns_planned": turns_planned, "checks": checks,
                   "turn_passes": turn_passes, "first_try_turns": first_try,
                   "retries": retries, "timeouts": timeouts, "request_errors": errors,
                   "task_deadlines": deadlines, "failed_by_type": failed_by_type},
        "rates": {"tasks_per_hour": rnd(solved / hours) if hours > 0 else None,
                  "success_rate": rnd(solved / tasks) if tasks else None,
                  "clean_rate": rnd(clean / tasks) if tasks else None,
                  "check_pass_rate": rnd(turn_passes / checks) if checks else None},
        "latency": {"ttcs_p50_s": pct(ttcs, 0.5), "ttcs_p95_s": pct(ttcs, 0.95),
                    "ttcs_mean_s": mean(ttcs), "n": len(ttcs)},
        "ttft": ({"p50_s": pct(ttfts, 0.5), "p95_s": pct(ttfts, 0.95), "n": len(ttfts)}
                 if ttfts else None),
        "tokens": {"prompt": prompt_tokens, "completion": completion_tokens,
                   "total": total_tokens,
                   "per_task": rnd(total_tokens / tasks) if tasks else None,
                   "per_solved_task": rnd(total_tokens / solved) if solved else None,
                   "estimated": estimated},
        "queue_delay": {"p50_s": pct(queue, 0.5), "p95_s": pct(queue, 0.95),
                        "mean_s": mean(queue)},
        "starvation": {"total_s": rnd(starved_total), "max_slot_s": rnd(max_starved),
                       "mean_slot_s": rnd(starved_total / len(slots)) if slots else None,
                       "ratio": rnd(starved_total / (wall * len(slots)))
                                if wall > 0 and slots else None,
                       "slots": slots},
        "paced": {"mode": cfg.get("arrivals") or "burst",
                  "offered_rate": float(cfg.get("arrival_rate") or 0.0),
                  "mean_in_flight": in_flight["mean_in_flight"],
                  "peak_in_flight": in_flight["peak_in_flight"]},
        "fairness": build_fairness(cfg, records, baseline),
        "tasks": records,
    }



def resolve_out(path):
    text = str(path or "results.json")
    if text.endswith(os.sep) or os.path.isdir(text):
        text = os.path.join(text, "results.json")
    if not text.endswith(".json"):
        text = text + ".json"
    return os.path.abspath(text)


def write_json(path, payload):
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")
    os.replace(temporary, path)


def print_summary(result, out_path):
    counts = result["counts"]
    rates = result["rates"]
    latency = result["latency"]
    print()
    print("run: %d task(s) in %.1f s" % (counts["tasks"], result["run"]["wall_s"]))
    print("solved: %d/%d = %.1f%% (%d failed); tasks/hour = %s" % (
        counts["solved"], counts["tasks"], 100.0 * (rates["success_rate"] or 0.0),
        counts["failed"], fmt(rates["tasks_per_hour"])))
    print("time-to-correct-solution: p50 %s s, p95 %s s (n=%d)" % (
        fmt(latency["ttcs_p50_s"]), fmt(latency["ttcs_p95_s"]), latency["n"]))
    ttft = result.get("ttft")
    if ttft:
        print("TTFT: p50 %s ms, p95 %s ms (n=%d)%s" % (
            fmt(None if ttft["p50_s"] is None else 1000.0 * ttft["p50_s"], 1),
            fmt(None if ttft["p95_s"] is None else 1000.0 * ttft["p95_s"], 1),
            ttft["n"], "" if result["server"]["probe"].get("stream") else " [non-stream]"))
    else:
        print("TTFT: omitted (the server did not stream first chunks)")
    print("retries %d, timeouts %d, request errors %d, task deadlines %d" % (
        counts["retries"], counts["timeouts"], counts["request_errors"],
        counts["task_deadlines"]))
    tokens = result["tokens"]
    print("tokens/task %s (prompt %d, completion %d)%s" % (
        fmt(tokens["per_task"], 0), tokens["prompt"], tokens["completion"],
        " [estimated]" if tokens["estimated"] else ""))
    queue = result["queue_delay"]
    print("queue delay: p50 %s s, p95 %s s" % (fmt(queue["p50_s"]), fmt(queue["p95_s"])))
    starvation = result["starvation"]
    print("slot starvation: total %s s (max slot %s s), %.2f%% of slot-time" % (
        fmt(starvation["total_s"]), fmt(starvation["max_slot_s"]),
        100.0 * (starvation["ratio"] or 0.0)))
    for line in fairness_lines(result["fairness"]):
        print(line)
    print("wrote %s" % out_path)


def print_plan(cfg):
    specs = build_specs(cfg)
    tasks = [build_task(spec, cfg) for spec in specs]
    print("agentload plan: %d task(s) = %d slot(s) x %d seed(s), %d turn(s) each" % (
        len(tasks), cfg["slots"], len(cfg["seeds"]), cfg["turns"]))
    print("mix: %s" % ",".join(cfg["mix"]))
    print("token_len: %d characters per user message; warm: %d discarded task(s)" % (
        cfg["token_len"], cfg["warm"]))
    print("no server is contacted by --plan")
    print()
    print("  %-5s %-6s %-6s %-14s %s" % ("idx", "slot", "seed", "type", "turn 1 prompt"))
    for task in tasks[:24]:
        print("  %-5d %-6d %-6d %-14s %s" % (
            task["index"], task["slot"], task["seed"], task["type"],
            snippet(task["turns"][0]["prompt"], 80)))
    if len(tasks) > 24:
        print("  ... %d more task(s)" % (len(tasks) - 24))
    print()
    seen = set()
    for task in tasks:
        if task["type"] in seen:
            continue
        seen.add(task["type"])
        turn = task["turns"][0]
        print("--- sample %s (seed %d, turn 1) ---" % (task["type"], task["seed"]))
        print(snippet(turn["prompt"], 520))
        print("expected: %s" % turn["expect"])
        print()
    return 0



COMPARE_ROWS = (
    ("tasks/hour", ("rates", "tasks_per_hour"), None, "rel", "%.2f"),
    ("success rate %", ("rates", "success_rate"), 100.0, "pp", "%.1f"),
    ("clean tasks %", ("rates", "clean_rate"), 100.0, "pp", "%.1f"),
    ("check pass %", ("rates", "check_pass_rate"), 100.0, "pp", "%.1f"),
    ("TTCS p50 s", ("latency", "ttcs_p50_s"), None, "rel", "%.2f"),
    ("TTCS p95 s", ("latency", "ttcs_p95_s"), None, "rel", "%.2f"),
    ("TTCS p99 s", ("fairness", "service", "p99_s"), None, "rel", "%.2f"),
    ("TTFT p50 ms", ("ttft", "p50_s"), 1000.0, "rel", "%.1f"),
    ("TTFT p95 ms", ("ttft", "p95_s"), 1000.0, "rel", "%.1f"),
    ("retries", ("counts", "retries"), None, "count", "%.0f"),
    ("timeouts", ("counts", "timeouts"), None, "count", "%.0f"),
    ("request errors", ("counts", "request_errors"), None, "count", "%.0f"),
    ("tokens/task", ("tokens", "per_task"), None, "rel", "%.0f"),
    ("queue p50 s", ("queue_delay", "p50_s"), None, "rel", "%.2f"),
    ("queue p95 s", ("queue_delay", "p95_s"), None, "rel", "%.2f"),
    ("starvation total s", ("starvation", "total_s"), None, "rel", "%.2f"),
    ("starvation max s", ("starvation", "max_slot_s"), None, "rel", "%.2f"),
    ("slow vs baseline %", ("fairness", "baseline", "share_above"), 100.0, "pp", "%.1f"),
    ("wall s", ("run", "wall_s"), None, "rel", "%.2f"),
    ("tasks", ("counts", "tasks"), None, "count", "%.0f"),
    ("solved", ("counts", "solved"), None, "count", "%.0f"),
)


def _dig(payload, path):
    current = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _row_value(result, path, scale):
    value = _dig(result, path)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number * scale if scale else number


def _delta(a, b, kind):
    if a is None or b is None:
        return "n/a"
    diff = b - a
    if kind == "count":
        return "%+d" % int(round(diff)) if abs(diff) >= 0.5 else "0"
    if kind == "pp":
        return "%+.1f pp" % diff
    if abs(a) < 1e-12:
        return "%+.3g" % diff
    return "%+.1f%%" % (100.0 * diff / a)


def load_result(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        raise SystemExit("cannot read result %s: %s" % (path, exc))
    if not isinstance(payload, dict) or "rates" not in payload or "counts" not in payload:
        raise SystemExit("%s is not an agentload result (missing rates/counts)" % path)
    return payload


def do_compare(path_a, path_b, label_a="A", label_b="B"):
    """Print the same fields for two result files with deltas; no server is contacted."""
    result_a = load_result(path_a)
    result_b = load_result(path_b)
    print("agentload compare")
    print("  %s: %s" % (label_a, path_a))
    print("  %s: %s" % (label_b, path_b))
    for label, path, result in ((label_a, path_a, result_a), (label_b, path_b, result_b)):
        config = result.get("config") or {}
        print("  %-10s model=%s slots=%s turns=%s token_len=%s max_tokens=%s warm=%s "
              "tasks=%s wall=%ss" % (
                  label, result.get("model") or "?", config.get("slots"),
                  config.get("turns"), config.get("token_len"), config.get("max_tokens"),
                  config.get("warm"), result.get("counts", {}).get("tasks"),
                  fmt(result.get("run", {}).get("wall_s"), 1)))
    mismatches = []
    config_a = result_a.get("config") or {}
    config_b = result_b.get("config") or {}
    for key in ("slots", "turns", "tool_wait", "token_len", "max_tokens", "warm", "seeds",
                "mix", "temperature", "thinking", "timeout", "task_timeout", "retries"):
        if config_a.get(key) != config_b.get(key):
            mismatches.append("%s: %s=%r %s=%r" % (key, label_a, config_a.get(key),
                                                   label_b, config_b.get(key)))
    if result_a.get("model") != result_b.get("model"):
        mismatches.append("model: %s=%r %s=%r" % (label_a, result_a.get("model"),
                                                  label_b, result_b.get("model")))
    if result_a.get("url") != result_b.get("url"):
        mismatches.append("url: %s=%r %s=%r" % (label_a, result_a.get("url"),
                                                label_b, result_b.get("url")))
    if mismatches:
        print("  WARN configs differ; this is not a like-for-like comparison:")
        for line in mismatches:
            print("    " + line)
    for label, result in ((label_a, result_a), (label_b, result_b)):
        tokens = result.get("tokens") or {}
        if tokens.get("estimated"):
            print("  WARN %s token counts were estimated from characters (no server usage)"
                  % label)
    print()
    print("  %-24s %16s %16s %14s" % ("metric", label_a, label_b, "B vs A"))
    print("  " + "-" * 74)
    for label, path, scale, kind, number_format in COMPARE_ROWS:
        value_a = _row_value(result_a, path, scale)
        value_b = _row_value(result_b, path, scale)
        shown_a = number_format % value_a if value_a is not None else "n/a"
        shown_b = number_format % value_b if value_b is not None else "n/a"
        print("  %-24s %16s %16s %14s" % (label, shown_a, shown_b,
                                          _delta(value_a, value_b, kind)))
    print()
    return 0



def self_test():
    """Exercise checks, retries, timeouts, aggregation and --compare with no server."""
    total = [0]
    failures = []

    def ok(condition, label):
        total[0] += 1
        if not condition:
            failures.append(label)
            print("FAIL %s" % label)

    ok(pct([1, 2, 3, 4, 5], 0.5) == 3.0, "p50 of 1..5")
    ok(abs(pct([1, 2, 3, 4, 5], 0.95) - 4.8) < 1e-9, "p95 of 1..5")
    ok(pct([], 0.5) is None, "p50 of nothing is None")
    ok(mean([2, 4]) == 3.0, "mean")

    text = 'prose {"a": 1} more\n{"b": [1, 2], "c": {"d": true}}\n'
    ok(last_json_object(text) == {"b": [1, 2], "c": {"d": True}}, "last JSON object wins")
    ok(last_json_object("no objects here") is None, "missing JSON is None")
    ok(last_json_object('{"x": "}"}') == {"x": "}"}, "braces inside JSON strings")
    ok(codes_in("ERR-1234, ERR-5678, ERR-12345, err-1234, XERR-1234, ERR-123") ==
       ["ERR-1234", "ERR-5678"], "codes and decoys")
    ok(_ints("x=5, y=-3") == [5, -3], "integers in text")

    cfg = default_cfg()
    cfg.update({"turns": 4, "token_len": 1500, "slots": 2, "retries": 1, "tool_wait": 0.0,
                "task_timeout": 60.0, "timeout": 30.0, "max_tokens": 64})
    for ttype in TASK_TYPES:
        spec = {"index": 0, "seed": 7, "slot": 0, "type": ttype}
        task = build_task(spec, cfg)
        twin = build_task(dict(spec), cfg)
        ok(len(task["turns"]) == 4, "%s: four turns" % ttype)
        ok([turn["prompt"] for turn in task["turns"]] ==
           [turn["prompt"] for turn in twin["turns"]], "%s: deterministic prompts" % ttype)
        for index, turn in enumerate(task["turns"]):
            size = len(turn["prompt"])
            ok(size >= cfg["token_len"],
               "%s turn %d padded to token_len (%d)" % (ttype, index, size))
            ok(size <= cfg["token_len"] + 400,
               "%s turn %d not over-padded (%d)" % (ttype, index, size))
            passed, why = turn["check"](turn["gold"])
            ok(passed, "%s turn %d accepts gold (%s)" % (ttype, index, why))
            rejected, _ = turn["check"](turn["counter"])
            ok(not rejected, "%s turn %d rejects counter" % (ttype, index))
            rejected, _ = turn["check"]("")
            ok(not rejected, "%s turn %d rejects empty" % (ttype, index))

    fake_cfg = dict(cfg)
    multi_task = build_task({"index": 5, "seed": 11, "slot": 0, "type": "multiturn"},
                            fake_cfg)

    def fake_factory(task, fail_first=None, always_wrong=False, timeout_at=None):
        mapping = {turn["prompt"]: index for index, turn in enumerate(task["turns"])}
        attempts = {}
        calls = [0]

        def fake(inner_cfg, messages, max_tokens, read_timeout=None):
            calls[0] += 1
            index = None
            for message in reversed(messages):
                if message.get("role") == "user" and message.get("content") in mapping:
                    index = mapping[message["content"]]
                    break
            if index is None:
                return {"text": "", "error": "fake could not identify the turn",
                        "timeout": False, "status": 200, "ttft_s": 0.01,
                        "latency_s": 0.02, "prompt_tokens": 10, "completion_tokens": 0,
                        "usage": None, "estimated": True}
            attempts[index] = attempts.get(index, 0) + 1
            if timeout_at is not None and index == timeout_at and attempts[index] == 1:
                return {"text": "", "error": "request timed out", "timeout": True,
                        "status": None, "ttft_s": None, "latency_s": 1.0,
                        "prompt_tokens": 100, "completion_tokens": 0, "usage": None,
                        "estimated": False}
            if always_wrong:
                reply = task["turns"][index]["counter"]
            elif fail_first is not None and index == fail_first and attempts[index] == 1:
                reply = task["turns"][index]["counter"]
            else:
                reply = task["turns"][index]["gold"]
            return {"text": reply, "error": None, "timeout": False, "status": 200,
                    "ttft_s": 0.01, "latency_s": 0.02, "prompt_tokens": 100,
                    "completion_tokens": 20, "usage": None, "estimated": True}

        return fake, calls

    def with_fake(fake, action):
        saved = globals()["chat_completion"]
        globals()["chat_completion"] = fake
        try:
            return action()
        finally:
            globals()["chat_completion"] = saved

    fake, calls = fake_factory(multi_task)
    record = with_fake(fake, lambda: run_task(fake_cfg, multi_task, 0, time.monotonic()))
    ok(record["solved"], "fake transport: clean multiturn task is solved")
    ok(record["retries"] == 0 and record["timeouts"] == 0,
       "fake transport: clean task has no retries/timeouts")
    ok(record["turns_ok"] == 4 and record["checks"] == 4,
       "fake transport: four checks passed")
    ok(record["ttcs_s"] is not None and record["end_s"] >= record["start_s"],
       "fake transport: timings recorded")
    ok(len(record["ttfts"]) == 4, "fake transport: TTFT recorded per request")

    fake, calls = fake_factory(multi_task, fail_first=1)
    record = with_fake(fake, lambda: run_task(fake_cfg, multi_task, 0, time.monotonic()))
    ok(record["solved"], "fake transport: retry recovers the task")
    ok(record["retries"] == 1, "fake transport: one retry counted")
    ok(record["checks"] == 5, "fake transport: five checks after one retry")

    fake, calls = fake_factory(multi_task, always_wrong=True)
    record = with_fake(fake, lambda: run_task(fake_cfg, multi_task, 0, time.monotonic()))
    ok(not record["solved"], "fake transport: always-wrong task fails")
    ok(record["retries"] == 1 and record["checks"] == 2,
       "fake transport: retry budget respected")

    fake, calls = fake_factory(multi_task, timeout_at=0)
    record = with_fake(fake, lambda: run_task(fake_cfg, multi_task, 0, time.monotonic()))
    ok(not record["solved"] and record["timeouts"] == 1 and record["retries"] == 0,
       "fake transport: timeout counted, not retried")

    def make_record(index, slot, start, end, solved=True, ttcs=1.0, retries=0,
                    timeouts=0, prompt_tokens=1000, completion_tokens=100, checks=4,
                    turns_ok=4):
        return {"index": index, "seed": 1, "slot": slot, "type": "exact-answer",
                "solved": solved, "turns_total": 4, "turns_ok": turns_ok,
                "checks": checks, "retries": retries, "timeouts": timeouts, "errors": 0,
                "deadline_hit": False, "ttcs_s": ttcs, "fail": None,
                "start_s": start, "queue_delay_s": start, "end_s": end,
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "estimated_tokens": False, "ttfts": [0.1],
                "turns": [{"i": 0, "attempt": 1, "ok": True}]}

    records = [make_record(0, 0, 0.0, 1.0, ttcs=1.0),
               make_record(1, 1, 0.0, 5.0, ttcs=5.0),
               make_record(2, 1, 5.0, 6.0, ttcs=1.0)]
    cfg_agg = dict(fake_cfg)
    cfg_agg.update({"url": "http://127.0.0.1:1", "model": "m"})
    result = aggregate(cfg_agg, records, 6.0, {"probe": {"stream": True}}, {"tasks": 0},
                       3, "start", "end")
    ok(result["counts"]["tasks"] == 3, "aggregate: task count")
    ok(result["counts"]["solved"] == 3, "aggregate: solved count")
    ok(abs(result["rates"]["tasks_per_hour"] - 1800.0) < 1e-6, "aggregate: tasks/hour")
    ok(abs(result["rates"]["success_rate"] - 1.0) < 1e-9, "aggregate: success rate")
    ok(abs(result["latency"]["ttcs_p50_s"] - 1.0) < 1e-9, "aggregate: TTCS p50")
    ok(abs(result["latency"]["ttcs_p95_s"] - 4.6) < 1e-9, "aggregate: TTCS p95")
    ok(abs(result["starvation"]["total_s"] - 4.0) < 1e-9, "aggregate: starvation total")
    ok(abs(result["starvation"]["max_slot_s"] - 4.0) < 1e-9,
       "aggregate: starvation max slot")
    ok(abs(result["starvation"]["ratio"] - (4.0 / 12.0)) < 1e-3,
       "aggregate: starvation ratio")
    ok(abs(result["queue_delay"]["p50_s"] - 0.0) < 1e-9, "aggregate: queue delay p50")
    ok(abs(result["tokens"]["per_task"] - 1100.0) < 1e-6, "aggregate: tokens/task")
    ok(result["ttft"] is not None and abs(result["ttft"]["p50_s"] - 0.1) < 1e-9,
       "aggregate: TTFT p50")

    slower = aggregate(cfg_agg, records, 12.0, {"probe": {"stream": True}}, {"tasks": 0},
                       3, "start", "end")
    directory = tempfile.mkdtemp(prefix="agentload-selftest-")
    try:
        path_a = os.path.join(directory, "a.json")
        path_b = os.path.join(directory, "b.json")
        write_json(path_a, result)
        write_json(path_b, slower)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = do_compare(path_a, path_b, "A", "B")
        table = buffer.getvalue()
        ok(code == 0, "compare: exits 0")
        ok("tasks/hour" in table and "success rate" in table,
           "compare: metric rows present")
        ok("TTFT p50" in table and "starvation total" in table,
           "compare: optional rows present")
        ok("B vs A" in table and "agentload compare" in table, "compare: table header")

        baseline = load_ar_baseline(path_a)
        ok(baseline["tasks"] == {0: 1.0, 1: 5.0, 2: 1.0},
           "fairness: baseline per-task ttcs keyed by index")
        ok(result["fairness"]["baseline"] is None
           and "ar-baseline" in result["fairness"]["note"],
           "fairness: without --ar-baseline only the distribution is reported")
        ok(len(fairness_lines(result["fairness"])) == 6,
           "fairness: six summary lines without a baseline")
        moved = [make_record(0, 0, 0.0, 2.0, ttcs=2.0),
                 make_record(1, 1, 0.0, 5.0, ttcs=5.0),
                 make_record(2, 1, 5.0, 7.0, ttcs=2.0)]
        fair = build_fairness(cfg_agg, moved, baseline)
        ok(fair["service"]["n"] == 3 and abs(fair["service"]["p50_s"] - 2.0) < 1e-9,
           "fairness: service p50 over solved tasks")
        ok(abs(fair["service"]["p99_s"] - 4.94) < 1e-9, "fairness: service p99")
        ok(fair["baseline"]["matched"] == 3, "fairness: three comparable tasks")
        ok(fair["baseline"]["count_above"] == 2, "fairness: two tasks slower than baseline")
        ok(abs(fair["baseline"]["share_above"] - rnd(2.0 / 3.0)) < 1e-9,
           "fairness: slow share is 2/3")
        ok(fair["tasks"][0]["service_s"] == 2.0
           and fair["tasks"][0]["baseline_s"] == 1.0
           and fair["tasks"][0]["delta_s"] == 1.0,
           "fairness: per-task row has service, baseline and delta")
        ok(fair["tasks"][1]["slower"] is False, "fairness: equal service is not slower")
        ok(len(fairness_lines(fair)) == 6
           and any("slower" in line for line in fairness_lines(fair)),
           "fairness: six summary lines with a baseline")
        with_baseline = aggregate(cfg_agg, moved, 6.0, {"probe": {"stream": True}},
                                  {"tasks": 0}, 3, "start", "end", baseline=baseline)
        ok(with_baseline["fairness"]["baseline"]["count_above"] == 2,
           "fairness: aggregate carries the block")
    finally:
        shutil.rmtree(directory, ignore_errors=True)

    parser = make_parser()
    args = parser.parse_args(["--url", "http://127.0.0.1:9999"])
    parsed = build_cfg(args)
    ok(parsed["slots"] == 8, "--slots default 8")
    ok(parsed["turns"] == 4, "--turns default 4")
    ok(parsed["token_len"] == 8000, "--token-len default 8000")
    ok(parsed["seeds"] == [1, 2, 3, 4], "--seeds default")
    ok(parsed["out"] == "results.json", "--out default")
    ok(parsed["ar_baseline"] == "", "--ar-baseline default none")
    ok(parsed["chat_url"] == "http://127.0.0.1:9999/v1/chat/completions", "chat URL")
    args = parser.parse_args(["--ar-baseline", "old.json", "--url", "http://127.0.0.1:9999"])
    parsed = build_cfg(args)
    ok(parsed["ar_baseline"] == "old.json", "--ar-baseline parsed")
    args = parser.parse_args(["--seeds", "5, 6", "--slots", "2", "--turns", "2",
                              "--mix", "edit,multiturn", "--url", "http://x:1/v1"])
    parsed = build_cfg(args)
    ok(parsed["seeds"] == [5, 6], "--seeds parsed")
    ok(parsed["mix"] == ["edit", "multiturn"], "--mix parsed")
    ok(parsed["chat_url"] == "http://x:1/v1/chat/completions", "URL ending in /v1")
    help_text = parser.format_help()
    for flag in ("--url", "--slots", "--turns", "--tool-wait", "--max-tokens", "--warm",
                 "--seeds", "--out", "--compare", "--token-len", "--ar-baseline"):
        ok(flag in help_text, "help lists %s" % flag)

    if failures:
        print("self-test FAILED: %d of %d checks" % (len(failures), total[0]))
        for label in failures:
            print("  - %s" % label)
        return 1
    print("self-test OK: %d checks passed (no server, no GPU)" % total[0])
    return 0



def default_cfg():
    models_url, chat_url, health_url = _endpoints(DEFAULT_URL)
    return {"url": DEFAULT_URL, "models_url": models_url, "chat_url": chat_url,
            "health_url": health_url, "model": "", "slots": 8, "turns": 4,
            "tool_wait": 1.0, "max_tokens": 512, "warm": 1, "seeds": [1, 2, 3, 4],
            "mix": list(TASK_TYPES), "token_len": 8000, "tasks": 0, "temperature": 0.2,
            "thinking": "default", "timeout": 300.0, "connect_timeout": 10.0,
            "task_timeout": 600.0, "retries": 1, "arrivals": "burst", "arrival_rate": 0.0,
            "wait": 30.0, "note": "", "ar_baseline": "",
            "out": "results.json", "stream": False, "usage_in_stream": False}


def parse_seeds(text):
    seeds = []
    for part in str(text or "").replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError:
            raise SystemExit("--seeds must be comma-separated integers, got %r" % part)
        if value not in seeds:
            seeds.append(value)
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")
    return seeds


def build_cfg(args):
    cfg = default_cfg()
    cfg["url"] = str(args.url or DEFAULT_URL).rstrip("/")
    if not cfg["url"].startswith("http"):
        raise SystemExit("--url must start with http:// or https://")
    cfg["models_url"], cfg["chat_url"], cfg["health_url"] = _endpoints(cfg["url"])
    cfg["model"] = str(args.model or "")
    cfg["slots"] = int(args.slots)
    cfg["turns"] = int(args.turns)
    cfg["tool_wait"] = float(args.tool_wait)
    cfg["max_tokens"] = int(args.max_tokens)
    cfg["warm"] = int(args.warm)
    cfg["seeds"] = parse_seeds(args.seeds)
    cfg["token_len"] = int(args.token_len)
    cfg["tasks"] = max(0, int(args.tasks))
    cfg["temperature"] = float(args.temperature)
    cfg["thinking"] = str(args.thinking)
    cfg["timeout"] = float(args.timeout)
    cfg["connect_timeout"] = float(args.connect_timeout)
    cfg["task_timeout"] = float(args.task_timeout)
    cfg["retries"] = int(args.retries)
    cfg["arrivals"] = str(args.arrivals)
    cfg["arrival_rate"] = max(0.0, float(args.arrival_rate))
    cfg["wait"] = max(0.0, float(args.wait))
    cfg["note"] = str(args.note or "")
    cfg["ar_baseline"] = str(args.ar_baseline or "")
    cfg["out"] = str(args.out or "results.json")
    if cfg["slots"] < 1:
        raise SystemExit("--slots must be at least 1")
    if cfg["turns"] < 1:
        raise SystemExit("--turns must be at least 1")
    if cfg["token_len"] < 0:
        raise SystemExit("--token-len must be >= 0")
    if cfg["max_tokens"] < 1:
        raise SystemExit("--max-tokens must be at least 1")
    if cfg["retries"] < 0:
        raise SystemExit("--retries must be >= 0")
    if cfg["warm"] < 0:
        raise SystemExit("--warm must be >= 0")
    if cfg["timeout"] <= 0 or cfg["task_timeout"] <= 0:
        raise SystemExit("--timeout and --task-timeout must be > 0")
    mix = [item.strip() for item in str(args.mix or "").split(",") if item.strip()]
    unknown = [item for item in mix if item not in TASK_TYPES]
    if unknown:
        raise SystemExit("unknown task type(s) %s; known: %s" % (", ".join(unknown),
                                                                ", ".join(TASK_TYPES)))
    if not mix:
        raise SystemExit("--mix must name at least one task type")
    if "multiturn" in mix and cfg["turns"] < 2:
        mix = [item for item in mix if item != "multiturn"]
        print("WARN: --turns %d < 2, dropping multiturn from the mix" % cfg["turns"])
        if not mix:
            raise SystemExit("multiturn needs --turns >= 2 and was the only type in --mix")
    cfg["mix"] = mix
    return cfg


def make_parser():
    parser = argparse.ArgumentParser(
        prog="agentload.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=("Goodput harness for many concurrent coding agents against an ALREADY "
                     "RUNNING OpenAI-compatible server. It attaches to --url and never "
                     "starts, stops or restarts a server and never touches a GPU. Goodput "
                     "is solved tasks per hour at a machine-checked quality bar, not "
                     "tokens/s."),
        epilog=("task types and deterministic success checks:\n"
                "  exact-answer  the reply must contain the exact canary value embedded in\n"
                "                the padded repository context\n"
                "  json-schema   the last JSON object in the reply must have the required\n"
                "                keys, types and values taken from a log line\n"
                "  edit          the reply must contain the exact renamed source line(s)\n"
                "  arithmetic    last integer must equal (a*b+c) mod m, or the reply must\n"
                "                list exactly the ERR-#### codes (variants alternate)\n"
                "  multiturn     turn 2 must recall a passphrase from turn 1, turn 3 must\n"
                "                use turn 1's number, turn 4 must combine them\n"
                "\n"
                "metrics: tasks/hour, success rate, p50/p95 time-to-correct-solution,\n"
                "retries, timeouts, tokens/task, TTFT p50/p95, per-slot starvation, queue\n"
                "delay, fairness: per-task service p50/p95/p99 and, with\n"
                "                --ar-baseline FILE, the count and share of tasks slower than\n"
                "                that run. --compare prints two result files side by side.\n"
                "\n"
                "examples:\n"
                "  python3 bench/agentload.py --self-test\n"
                "  python3 bench/agentload.py --plan\n"
                "  python3 bench/agentload.py --url http://127.0.0.1:8080 --slots 8 "
                "--turns 4 --token-len 8000 --warm 8 --out results.json\n"
                "  python3 bench/agentload.py --compare off.json on.json\n"))
    group = parser.add_argument_group("server to attach to (nothing is started here)")
    group.add_argument("--url", default=DEFAULT_URL,
                       help="base URL of the already running server (default %s)" % DEFAULT_URL)
    group.add_argument("--model", default="",
                       help="model id; default: the first id from /v1/models")
    group.add_argument("--wait", type=float, default=30.0,
                       help="seconds to wait for /v1/models before giving up (default 30)")

    group = parser.add_argument_group("load")
    group.add_argument("--slots", type=int, default=8,
                       help="concurrent agent slots (default 8)")
    group.add_argument("--arrivals", choices=("burst", "drain"), default="burst",
                       help="task arrivals: burst submits the whole batch at once (the "
                            "previous behaviour); drain paces task i to start at "
                            "i / --arrival-rate seconds (default burst)")
    group.add_argument("--arrival-rate", type=float, default=0.0,
                       help="offered arrival rate for --arrivals drain, tasks per second "
                            "(default 0 = as fast as slots allow)")
    group.add_argument("--turns", type=int, default=4,
                       help="turns per task (default 4)")
    group.add_argument("--tool-wait", type=float, default=1.0,
                       help="simulated tool latency between turns, seconds (default 1.0; "
                            "0 disables)")
    group.add_argument("--warm", type=int, default=1,
                       help="discarded warm-up tasks before the measured run (default 1)")
    group.add_argument("--seeds", default="1,2,3,4",
                       help="comma-separated integer seeds; task i uses seed i mod "
                            "len(seeds) (default 1,2,3,4)")
    group.add_argument("--tasks", type=int, default=0,
                       help="override the task count (default slots x number of seeds)")
    group.add_argument("--mix", default=DEFAULT_MIX,
                       help="comma-separated task types (default all five)")
    group.add_argument("--token-len", type=int, default=8000,
                       help="prompt size in characters per user turn, padded with "
                            "deterministic filler (default 8000)")

    group = parser.add_argument_group("model call")
    group.add_argument("--max-tokens", type=int, default=512,
                       help="max_tokens per turn (default 512)")
    group.add_argument("--temperature", type=float, default=0.2,
                       help="sampling temperature (default 0.2)")
    group.add_argument("--thinking", choices=("default", "on", "off"), default="default",
                       help="send chat_template_kwargs.enable_thinking when on/off; "
                            "default sends nothing")
    group.add_argument("--retries", type=int, default=1,
                       help="re-asks after a rejected check (default 1; timeouts are not "
                            "retried)")
    group.add_argument("--timeout", type=float, default=300.0,
                       help="per-request read timeout, seconds (default 300)")
    group.add_argument("--connect-timeout", type=float, default=10.0,
                       help="connect timeout, seconds (default 10)")
    group.add_argument("--task-timeout", type=float, default=600.0,
                       help="per-task deadline, seconds (default 600)")

    group = parser.add_argument_group("output and offline modes")
    group.add_argument("--out", default="results.json",
                       help="result JSON file or directory (default results.json)")
    group.add_argument("--note", default="",
                       help="free-form label stored in the result")
    group.add_argument("--plan", action="store_true",
                       help="print the task plan and sample prompts; no server contacted")
    group.add_argument("--self-test", action="store_true",
                       help="run the offline check suite; no server, no GPU")
    group.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"),
                       help="print an A/B table from two result files; no server contacted")
    group.add_argument("--label-a", default="A", help="column label for A in --compare")
    group.add_argument("--label-b", default="B", help="column label for B in --compare")
    group.add_argument("--ar-baseline", metavar="FILE", default="",
                       help="previous agentload result JSON to use as the plain-AR "
                            "reference: the fairness block then counts the tasks slower "
                            "than that run and their share, matched by task index "
                            "(default: distribution only)")
    return parser


def run_load(cfg):
    if requests is None:
        raise SystemExit("python 'requests' is required for a live run: pip install requests")
    baseline = (load_ar_baseline(str(cfg.get("ar_baseline")))
                if cfg.get("ar_baseline") else None)
    models, last_error = wait_server(cfg)
    if models is None:
        raise SystemExit("no server at %s within %.0f s (%s). This tool never starts a "
                         "server; start it first." % (cfg["url"], cfg["wait"], last_error))
    if not cfg["model"]:
        if models:
            cfg["model"] = models[0]
        else:
            raise SystemExit("the server lists no model id; pass --model")
    elif models and cfg["model"] not in models:
        print("WARN: model %r is not listed by /v1/models %r" % (cfg["model"], models[:5]))
    task_total = int(cfg["tasks"] or cfg["slots"] * len(cfg["seeds"]))
    print("agentload: attaching to %s model=%s slots=%d turns=%d tasks=%d" % (
        cfg["url"], cfg["model"], cfg["slots"], cfg["turns"], task_total))
    probe = probe_transport(cfg)
    cfg["stream"] = bool(probe["stream"])
    cfg["usage_in_stream"] = bool(probe["usage_in_stream"])
    print("transport: %s%s" % ("stream" if cfg["stream"] else "non-stream",
                               " + usage" if cfg["usage_in_stream"] else ""))
    if baseline is not None:
        print("AR baseline: %s, %d solved task(s), model=%s" % (
            baseline["path"], len(baseline["tasks"]), baseline["model"] or "?"))
    specs = build_specs(cfg)
    tasks = [build_task(spec, cfg) for spec in specs]
    warm = run_warm(cfg, cfg["warm"])
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    run_start = time.monotonic()
    records = execute_tasks(cfg, tasks, run_start)
    wall = time.monotonic() - run_start
    ended_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    server = {"url": cfg["url"], "models": models, "probe": probe}
    result = aggregate(cfg, records, wall, server, warm, len(tasks), started_at, ended_at,
                       baseline=baseline)
    out_path = resolve_out(cfg["out"])
    write_json(out_path, result)
    print_summary(result, out_path)
    return 0


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.compare:
        return do_compare(args.compare[0], args.compare[1], args.label_a, args.label_b)
    cfg = build_cfg(args)
    if args.plan:
        return print_plan(cfg)
    return run_load(cfg)


if __name__ == "__main__":
    sys.exit(main())
