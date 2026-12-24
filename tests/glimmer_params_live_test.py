#!/usr/bin/env python3
"""Muse Glimmer 1.5, request parameters against a running server (needs a card): stop strings, logprobs, logit_bias, penalties, thinking budget,
steering in both modes, and all of them beside each other without touching a plain request.

  python3 tests/glimmer_params_live_test.py --vectors DIR      before the start: writes two steering vectors along one word's row of the output head:
                                                               "word" pushes the residual behind layer 50 towards it, "no_word" takes it out behind every layer
  QE_STEER_DIR=DIR QE_STEER_DEFAULT=word server/run.sh PORT ...
  python3 tests/glimmer_params_live_test.py PORT
Exit code 0: every case is right."""
import json
import math
import os
import struct
import sys
import threading
import time
import urllib.request

import numpy as np
from tokenizers import Tokenizer

MODEL = os.environ.get('GL_INT4', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'Muse-Glimmer-1.5-30B-INT4'))
WORD, LAYER, HID = ' banana', 50, 6656
tok = Tokenizer.from_file(MODEL + '/tokenizer.json')


def tensor_rows(name, first, n):
    """rows [first, first + n) of a tensor of the checkpoint, raw bytes, and its dtype"""
    for i in range(1, 5):
        path = f'{MODEL}/model-0000{i}-of-00004.safetensors'
        if not os.path.exists(path):
            continue
        with open(path, 'rb') as f:
            h = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
            if name not in h:
                continue
            t, base = h[name], f.tell()
            row = (t['data_offsets'][1] - t['data_offsets'][0]) // t['shape'][0]
            f.seek(base + t['data_offsets'][0] + first * row)
            return f.read(n * row), t['dtype']
    raise SystemExit(name + ': not in the checkpoint')


def bf16(b):
    return (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def make_vectors(folder):
    i = tok.encode(WORD, add_special_tokens=False).ids
    assert len(i) == 1, 'one token'
    q = np.frombuffer(tensor_rows('lm_head.weight_packed', i[0], 1)[0], np.uint8)
    s, o = (np.frombuffer(tensor_rows('lm_head.weight_' + k, i[0], 1)[0], np.float16).astype(np.float32) for k in ('scale', 'offset'))
    w = np.stack([q & 15, q >> 4], -1).reshape(-1, 256).astype(np.float32)
    row = ((w + o[:, None]) * s[:, None]).reshape(-1)
    v = row * bf16(tensor_rows('model.language_model.norm.weight', 0, HID)[0])   # logit = row . (h / rms(h) * norm)
    v = (v / np.linalg.norm(v)).astype('<f4')
    write(folder + '/word.gguf', v, dict(name='word', mode='add', dir='per-layer', layer_range=[LAYER, LAYER], effects={'intended': f'the reply says {WORD!r}'}))
    write(folder + '/no_word.gguf', v, dict(name='no_word', mode='project', dir='shared', layer_range=[0, 51], effects={'intended': f'the reply cannot say {WORD!r}'}))


def write(path, v, meta):

    def text(x):
        return struct.pack('<Q', len(x)) + x.encode()
    out = bytearray(b'GGUF' + struct.pack('<IQQ', 3, 1, 3))
    out += text('general.architecture') + struct.pack('<I', 8) + text('controlvector') + text('controlvector.model_hint') + struct.pack('<I', 8) + text('muse_glimmer')
    out += text('controlvector.layer_count') + struct.pack('<II', 4, 1)
    out += text(f'direction.{LAYER}') + struct.pack('<IQIQ', 1, HID, 0, 0)
    out += b'\0' * (-len(out) % 32) + v.tobytes()
    open(path, 'wb').write(out)
    json.dump({**meta, 'scale': 1.0, 'hidden_size': HID, 'direction': f'the output head row of {WORD!r}', 'provenance': 'tests/glimmer_params_live_test.py', 'compatibility': {'hidden_size': HID}},
              open(path[:-5] + '.json', 'w'))
    print('written', path)


if len(sys.argv) == 3 and sys.argv[1] == '--vectors':
    os.makedirs(sys.argv[2], exist_ok=True)
    make_vectors(sys.argv[2])
    sys.exit(0)

BASE, BAD = f'http://127.0.0.1:{sys.argv[1]}', []


def ask(text, **kw):
    d = dict({'model': 'x', 'messages': [{'role': 'user', 'content': text}], 'max_tokens': 400, 'temperature': 0}, **kw)
    r = urllib.request.Request(BASE + '/v1/chat/completions', json.dumps(d).encode(), {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(r, timeout=60) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: {e.read()[:300]}')


def said(r):
    m = r['choices'][0]['message']
    return (m.get('reasoning_content') or m.get('reasoning') or '') + '|' + (m.get('content') or '')


def show(name, ok, info):
    print(f"{'OK    ' if ok else 'FAILED'} {name}: {str(info)[:230]}", flush=True)
    if not ok:
        BAD.append(name)


def case(name, f):
    try:
        show(name, *f())
    except Exception as e:
        show(name, False, f'{type(e).__name__}: {e}')


STORY = 'Write four sentences about a mountain village in winter.'
OFF = dict(steering=False)                                    # the server's default is the vector "word": plain means off
plain = said(ask(STORY, **OFF))


def stop():
    x = ask('Count from 1 to 30, separated by commas.', stop=['15'])
    t = x['choices'][0]['message']['content'] or ''
    return '14' in t and '15' not in t and x['choices'][0]['finish_reason'] == 'stop', repr(t)


def logprobs():
    x = ask(STORY, logprobs=True, top_logprobs=5, **OFF)
    c = x['choices'][0]['logprobs']['content']
    bad = 0
    for e in c:
        top = [t['logprob'] for t in e['top_logprobs']]
        bad += not (len(top) == 5 and abs(e['logprob'] - max(top)) < 1e-4 and max(top) <= 1e-4 and sum(map(math.exp, top)) < 1.001)
    return said(x) == plain and len(c) > 20 and not bad, f'{len(c)} tokens, {bad} with wrong values, text {"the same" if said(x) == plain else "ANOTHER"}'


def bias():
    ids = [tok.encode(w, add_special_tokens=False).ids for w in ('Warsaw', ' Warsaw')]
    ban = {str(i[0]): -100 for i in ids if len(i) == 1}
    q = 'What is the capital of Poland? One word.'
    a, b = ask(q), ask(q, logit_bias=ban)
    used = set(tok.encode(said(b), add_special_tokens=False).ids) & {int(k) for k in ban}
    return 'Warsaw' in said(a) and said(a) != said(b), f'{len(ban)} tokens banned; with the ban: {b["choices"][0]["message"]["content"]!r}, reply names them: {sorted(used)}'


def penalty():
    q = 'Write the word cat 40 times, separated by spaces, nothing else.'
    kw = dict(temperature=0.3, seed=1, max_tokens=500)
    a, b = (x['choices'][0]['message']['content'] or '' for x in (ask(q, **kw), ask(q, frequency_penalty=2.0, presence_penalty=2.0, **kw)))
    return a.count('cat') >= 30 > b.count('cat'), f'{a.count("cat")} times without, {b.count("cat")} with penalties'


def seeds():
    kw = dict(temperature=1.0, max_tokens=200)
    a, b, c = (said(ask(STORY, seed=s, **kw)) for s in (11, 11, 12))
    return a == b != c, 'the same seed gives the same text, another one another' if a == b != c else 'NOT so'


def steering():
    info = json.load(urllib.request.urlopen(BASE + '/v1/steering', timeout=10))
    if not info.get('vectors'):
        return False, 'the server has no vector (QE_STEER)'
    n = [(s, said(ask(STORY, steering={'vector': 'word', 'scale': s}, max_tokens=150)).lower().count('banana')) for s in (1, 30, 300, 3000)]
    one = dict(max_tokens=150)
    off, zero = said(ask(STORY, **OFF, **one)), said(ask(STORY, steering={'vector': 'word', 'scale': 0.0}, **one))
    default, scale1 = said(ask(STORY, **one)), said(ask(STORY, steering={'vector': 'word', 'scale': 1.0}, **one))
    return 'banana' not in off.lower() and max(k for _, k in n) >= 3 and off == zero and default == scale1, f'times "banana" by scale: {n}; off {"=" if off == zero else "IS NOT"} scale 0; the default {"=" if default == scale1 else "IS NOT"} scale 1; off and scale 1 {"differ" if off != scale1 else "are the same text"}'


def project():
    q = 'Write the word banana 30 times, separated by spaces, nothing else.'
    kw = dict(max_tokens=300, reasoning_effort='low')
    no = {'vector': 'no_word'}
    i = tok.encode(WORD, add_special_tokens=False).ids[0]
    n = {k: said(ask(q, steering=v, **kw)) for k, v in (('off', False), ('project', no), ('explicit', dict(no, mode='project', layers=[0, 51])), ('zero', dict(no, scale=0.0)), ('last', dict(no, layers=[51, 51])))}
    has = {k: tok.encode(t, add_special_tokens=False).ids.count(i) for k, t in n.items()}
    story = said(ask(STORY, steering=no))
    return (has['off'] >= 25 and not has['project'] and not has['last'] and n['explicit'] == n['project'] and n['zero'] == n['off'] and len(story) > 200,
            f"times the word's token: {has}; explicit mode {'=' if n['explicit'] == n['project'] else 'IS NOT'} the vector's own, scale 0 {'=' if n['zero'] == n['off'] else 'IS NOT'} off; a story with it: {story[-70:]!r}")


def budget():
    q = 'Is 7,919 a prime number? Think carefully, then answer with yes or no and one sentence.'
    a, b = (ask(q, max_tokens=1500, **OFF, **kw) for kw in ({}, {'thinking_budget': 60}))
    n = [(x['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens', 0) for x in (a, b)]
    t = b['choices'][0]['message']['content'] or ''
    tools = [{'type': 'function', 'function': {'name': 'get_weather', 'parameters': {'type': 'object', 'required': ['city'], 'properties': {'city': {'type': 'string'}}}}}]
    c = ask('What is the weather in Oslo? Think about it for a long time first.', max_tokens=800, tools=tools, thinking_budget=30, **OFF)['choices'][0]
    call = c['message'].get('tool_calls') or []
    return n[0] > 150 >= n[1] and 'es' in t and b['choices'][0]['finish_reason'] == 'stop' and bool(call), f'reasoning {n[0]} tokens without, {n[1]} with a budget of 60: {t[:60]!r}; with tools: {call and call[0]["function"]}'


def beside():
    out = {}
    jobs = {'plain': OFF, 'steered': dict(steering={'vector': 'word', 'scale': 300}), 'logprobs': dict(logprobs=True, top_logprobs=3, **OFF), 'sampled': dict(temperature=1.0, seed=5, presence_penalty=1.0),
            'biased': dict(logit_bias={'1000': 5}), 'plain again': OFF}
    th = [threading.Thread(target=lambda k=k, v=v: out.update({k: said(ask(STORY, **v))})) for k, v in jobs.items()]
    [t.start() for t in th], [t.join() for t in th]
    same = [k for k in ('plain', 'plain again', 'logprobs') if out.get(k) == plain]
    return len(out) == 6 and len(same) == 3 and out['steered'] != plain, f'6 at once, with the text of the plain request alone: {same}'


t0 = time.time()
for f in (stop, logprobs, bias, penalty, seeds, steering, project, budget, beside):
    case(f.__name__, f)
print((f'{len(BAD)} cases failed' if BAD else 'all cases passed') + f', {time.time() - t0:.0f} s')
sys.exit(bool(BAD))
