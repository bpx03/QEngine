#!/usr/bin/env python3
"""Muse Glimmer 1.5, agents with long histories against a running server (needs a card): N agents, one system message, source files of this
repository as their history with a number of their own near the beginning; then turns of about 600 new tokens, all at once.

  python3 tests/glimmer_long_test.py PORT [--agents 6] [--tokens 60000,150000] [--turns 2]
Prints first token and end of every request; exit code 0: every agent named its own number in every turn."""
import argparse, glob, json, os, sys, threading, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('port'), ap.add_argument('--agents', type=int, default=6), ap.add_argument('--tokens', default='60000,150000'), ap.add_argument('--turns', type=int, default=2)
a = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
src = ''.join(f'\n// file {os.path.relpath(f, ROOT)}\n' + open(f, errors='ignore').read() for f in sorted(glob.glob(ROOT + '/src/models/*/*.c*') + glob.glob(ROOT + '/server/**/*.py', recursive=True)))
lo, hi = map(int, a.tokens.split(','))


def ask(msgs):
    r = urllib.request.Request(f'http://127.0.0.1:{a.port}/v1/chat/completions', json.dumps({'model': 'x', 'messages': msgs, 'max_tokens': 400, 'temperature': 0, 'stream': True, 'stream_options': {'include_usage': True}}).encode(), {'Content-Type': 'application/json'})
    t, first, text, use = time.time(), None, '', {}
    with urllib.request.urlopen(r, timeout=600) as f:
        for line in f:
            if not line.startswith(b'data: ') or b'[DONE]' in line: continue
            j = json.loads(line[6:])
            use = j.get('usage') or use
            for c in j.get('choices', []):
                d = c['delta']
                text += d.get('content') or ''
                if first is None and (d.get('content') or d.get('reasoning_content') or d.get('reasoning')): first = time.time() - t
    return text, first or 0, time.time() - t, use


agents, bad = [], 0
for i in range(a.agents):
    n = int((lo + (hi - lo) * i / max(1, a.agents - 1)) * 3.2)                 # characters; about 3.2 per token here
    at = (i * 700001) % max(1, len(src) - n)
    num = 48213 + 1117 * i
    agents.append({'num': num, 'msgs': [{'role': 'system', 'content': 'You work on a large project. You are given files, then short questions. Do not comment on the files, answer only the question.'},
                   {'role': 'user', 'content': f'<files>\nNOTE from the team: the maintenance code of agent {i} is {num}.\n{src[at:at + n]}\n</files>\n\nWhat is the maintenance code of agent {i}? Reply with the number only.'}]})
for t in range(a.turns + 1):
    out = [None] * a.agents
    def one(i):
        try: out[i] = ask(agents[i]['msgs'])
        except Exception as e: out[i] = (f'{type(e).__name__}: {e}', 0, 0, {})
    t0 = time.time()
    th = [threading.Thread(target=one, args=(i,)) for i in range(a.agents)]
    [x.start() for x in th], [x.join() for x in th]
    print(f'turn {t}: {time.time() - t0:.1f} s in all')
    for i, (x, first, end, use) in enumerate(out):
        ok = str(agents[i]['num']) in x
        bad += not ok
        print(f"  agent {i}: prompt {use.get('prompt_tokens', 0):6d}, cached {(use.get('prompt_tokens_details') or {}).get('cached_tokens', 0):6d}, first token {first:6.2f} s, end {end:6.2f} s, {'OK' if ok else 'WRONG'} {x[-40:]!r}", flush=True)
        more = src[(i * 50021 + t * 9001) % (len(src) - 2000):][:1900]
        agents[i]['msgs'] += [{'role': 'assistant', 'content': x}, {'role': 'user', 'content': f'<file>\n{more}\n</file>\n\nAgain: what is the maintenance code of agent {i}? Reply with the number only.'}]
print(f'{bad} wrong answers' if bad else 'all answers right')
sys.exit(bad != 0)
