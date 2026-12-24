#!/usr/bin/env python3
"""Muse Glimmer 1.5, requests against a running server (needs a card): chat, second turn, stream with the default sampling, tool calls
(auto and required, in one slot after the other), JSON schema, three at once, five agents with one system message over three turns.

  server/run.sh PORT --model DIR --max-ctx 131072 &    then    python3 tests/glimmer_live_test.py PORT
Exit code 0: every case is right."""
import json, sys, threading, time, urllib.request
B = f'http://127.0.0.1:{sys.argv[1]}'
def post(path, d, stream=False):
    r = urllib.request.Request(B + path, json.dumps(d).encode(), {'Content-Type': 'application/json'})
    t = time.time()
    with urllib.request.urlopen(r, timeout=50) as f:
        if not stream: return json.load(f), time.time() - t
        first, n, txt = None, 0, ''
        for line in f:
            if line.startswith(b'data: ') and b'[DONE]' not in line:
                j = json.loads(line[6:]); n += 1
                if j.get('choices'):
                    d_ = j['choices'][0]['delta']; txt += (d_.get('content') or '')
                    if first is None and (d_.get('content') or d_.get('reasoning_content') or d_.get('reasoning')): first = time.time() - t
        return txt, first, time.time() - t
threading.excepthook = lambda a: print('thread:', a.exc_type.__name__, flush=True)
BAD = []
def show(n, ok, s):
    if not ok: BAD.append(n)
    print(('OK    ' if ok else 'FAILED'), n, '|', str(s).replace('\n', ' ')[:260], flush=True)
def case(n, f):
    try: f()
    except Exception as e:
        body = e.read()[:300] if hasattr(e, 'read') else ''
        show(n, False, f'{type(e).__name__}: {e} {body}')
M = [{'role': 'user', 'content': 'What is the capital of Poland, and which river runs through it? One sentence.'}]
def a():
    r, t = post('/v1/chat/completions', {'model': 'x', 'messages': M, 'max_tokens': 300, 'temperature': 0})
    m = r['choices'][0]['message']; global A; A = m['content']
    show('chat', 'Warsaw' in (A or '') and 'Vistula' in A, f"{t:.2f} s, {r['usage']}, {r['choices'][0]['finish_reason']}: {A}")
def b():
    r, t = post('/v1/chat/completions', {'model': 'x', 'messages': M + [{'role': 'assistant', 'content': A}, {'role': 'user', 'content': 'And of Austria? One sentence.'}], 'max_tokens': 300, 'temperature': 0})
    show('second turn', 'Vienna' in r['choices'][0]['message']['content'], f"{t:.2f} s, {r['usage']}: {r['choices'][0]['message']['content']}")
def c():
    x, f, t = post('/v1/chat/completions', {'model': 'x', 'messages': [{'role': 'user', 'content': 'Count from 1 to 30, separated by commas.'}], 'max_tokens': 400, 'stream': True}, True)
    show('stream, default sampling', '28, 29, 30' in x or '28,29,30' in x, f'first {f}, all {t:.2f} s: {x}')
T = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather of a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'unit': {'type': 'string', 'enum': ['C', 'F']}}, 'required': ['city']}}}]
def d(choice):
    r, t = post('/v1/chat/completions', {'model': 'x', 'messages': [{'role': 'user', 'content': 'What is the weather in Oslo right now?'}], 'tools': T, 'tool_choice': choice, 'max_tokens': 1000, 'seed': 1})
    tc = r['choices'][0]['message'].get('tool_calls'); ok = bool(tc) and json.loads(tc[0]['function']['arguments']).get('city', '').startswith('Oslo')
    show(f'tool call, {choice}', ok, f"{t:.2f} s {r['choices'][0]['finish_reason']}: {tc and tc[0]['function']}")
def e():
    sch = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'year': {'type': 'integer'}}, 'required': ['name', 'year'], 'additionalProperties': False}
    r, t = post('/v1/chat/completions', {'model': 'x', 'messages': [{'role': 'user', 'content': 'Who wrote Pan Tadeusz and when was it published?'}], 'response_format': {'type': 'json_schema', 'json_schema': {'name': 'a', 'schema': sch, 'strict': True}}, 'max_tokens': 500})
    j = json.loads(r['choices'][0]['message']['content']); show('json schema', set(j) == {'name', 'year'} and j['year'] == 1834, f'{t:.2f} s {j}')
def f():
    out = {}
    def one(i, q, w): x, t1, t = post('/v1/chat/completions', {'model': 'x', 'messages': [{'role': 'user', 'content': q}], 'max_tokens': 300, 'stream': True, 'temperature': 0}, True); out[i] = (w in x, round(t1 or 0, 2), round(t, 2), x[-60:])
    th = [threading.Thread(target=one, args=x) for x in ((0, 'Name the largest planet. One word.', 'Jupiter'), (1, 'What is 17 * 23? Only the number.', '391'), (2, 'Which element has the symbol Fe? One word.', 'ron'))]
    [x.start() for x in th]; [x.join() for x in th]
    show('three at once', len(out) == 3 and all(v[0] for v in out.values()), out)
def g():
    r = json.load(urllib.request.urlopen(B + '/v1/models', timeout=5)); show('models', True, r)
def h():
    # 5 agents, one system message, long histories of their own, three turns: reuse and waiting
    import random
    W = 'server cache tensor kernel page window ring layer token draft graph batch slot pool prompt reply'.split()
    sysm = 'You are a coding agent. ' + ' '.join(random.Random(1).choices(W, k=1500))
    H = [[{'role': 'system', 'content': sysm}, {'role': 'user', 'content': f'Agent {i}. Log: ' + ' '.join(random.Random(10 + i).choices(W, k=5000 + 1000 * i)) + f' The secret number is {1000 + 37 * i}. Reply with OK only.'}] for i in range(5)]
    for t in range(3):
        o = [None] * 5
        def one(i): o[i] = post('/v1/chat/completions', {'model': 'x', 'messages': H[i], 'max_tokens': 300, 'stream': True, 'temperature': 0, 'reasoning_effort': 'low'}, True)
        th = [threading.Thread(target=one, args=(i,)) for i in range(5)]; [x.start() for x in th]; [x.join() for x in th]
        ok = t == 0 or all(str(1000 + 37 * i + (t - 1)) in o[i][0] for i in range(5))
        show(f'5 agents, turn {t + 1}', ok, [(x[0][-12:], round(x[1] or 0, 2), round(x[2], 2)) for x in o])
        for i in range(5): H[i] += [{'role': 'assistant', 'content': o[i][0]}, {'role': 'user', 'content': 'What is the secret number' + (' plus 1' if t else '') + '? Only the number.'}]
case('chat', a); case('second turn', b); case('stream', c); case('tool auto', lambda: d('auto')); case('tool required', lambda: d('required')); case('schema', e); case('three', f); case('models', g); case('agents', h)
print(f'{len(BAD)} cases failed' if BAD else 'all cases passed')
sys.exit(bool(BAD))
