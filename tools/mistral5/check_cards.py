#!/usr/bin/env python3
"""One run that tells whether Mistral 5 Nano works on this machine's cards, and how fast: engine checks, speeds, a real server with requests. Prints a table and writes everything to a log directory.

  tools/mistral5/check_cards.sh --model DIR [--devices 0,1,2,3] [--out check_cards] [--only NAME,NAME] [--quick] [--port 18899]

DIR: the model as downloaded (params.json, tekken.json, safetensors). Needs the engine built from source (NG=4 src/models/mistral5/build.sh; build_mistral5_4/m5_run); without m5_run (container image) only the
server part runs. Nothing else may use the cards meanwhile. --quick: without the long history and the sampler. A check that does not fit the cards runs again with some experts in host RAM and says so.
"""
import argparse
import base64
import concurrent.futures as cf
import glob
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import urllib.request
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# a short question in the model's chat form, and how the official model (CPU, the vendor's arithmetic) goes on: the tokens on which all our reference runs agree
SHORT = ('1 17 8683 1907 1263 43005 23605 1046 7639 1320 42182 12938 1046 18 36 3745 69242 1322 7435 1719 1449 1557 1418 2358 23665 37 3 1065 14493 31399 50995 1722 1032 3067 1058 2295 1413 118762 1320 13125 1722 1032 '
         '1787 1058 2934 1046 4989 3779 4609 1327 31142 7203 1044 1413 4387 1460 1327 10671 14014 1784 1327 4171 1460 1032 35169 6124 3779 1063 4')
WANT = '34 1073 9420 14852 1724 1327 28054 1046 1032 3067 1058 2295 1376 1032 1787 1058 2934 1354 1032 1049 1104 4440 1354 1032 14866 2628 1354 1032 1049 1046 22729 4129 1342 1046'
rows = []


def add(name, ok, what):
    rows.append((name, ok, what))
    print('%-28s %-7s %s' % (name, {True: 'ok', False: 'FAILED', None: '-'}[ok], what), flush=True)


def smi(field):
    try:
        o = subprocess.run(['nvidia-smi', '--query-gpu=index,' + field, '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    v = {x.split(',')[0].strip(): x.split(',', 1)[1].strip() for x in o.strip().split('\n') if ',' in x}
    return [v.get(d, '?') for d in A.devices.split(',')]


def texts():
    """token files from this repository's own texts"""
    sys.path.insert(0, os.path.join(ROOT, 'server'))
    from model_profile import Profile
    tok = Profile(A.model).tokenizer()[0]
    t = []
    for p in sorted(glob.glob(ROOT + '/*.md') + glob.glob(ROOT + '/docs/**/*.md', recursive=True) + glob.glob(ROOT + '/server/**/*.py', recursive=True) + glob.glob(ROOT + '/src/models/**/*.cuh', recursive=True)):
        t += tok.encode(open(p, errors='replace').read(), add_special_tokens=False).ids
        if len(t) > 260000:
            break
    if len(t) < 140000:
        sys.exit('only %d tokens of text found below %s' % (len(t), ROOT))
    d = os.path.join(A.out, 'ids')
    os.makedirs(d, exist_ok=True)

    def put(name, v):
        f = os.path.join(d, name)
        open(f, 'w').write(' '.join(map(str, v)))
        return f
    nine = [put('t%d.txt' % i, [1] + t[i * 5000:i * 5000 + 299]) for i in range(9)]
    return {'short': put('short.txt', SHORT.split()), 'long': put('long.txt', [1] + t), 'nine': ','.join(nine), 'three': ','.join(put('r%d.txt' % i, [1] + t[i * 9000:i * 9000 + 2399]) for i in range(3))}


def run(name, args, cold=None, more=None):
    """m5_run with args (more: environment); its output, exit code. Not enough VRAM: once more with 64 experts a layer in host RAM"""
    log = os.path.join(A.out, name + '.log')
    cmd = [BIN, '--model', A.model] + args + (['--cold', str(cold)] if cold else [])
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=A.devices, **(more or {}))
    with open(log, 'w') as f:
        f.write(' '.join(['%s=%s' % x for x in (more or {}).items()] + cmd) + '\n')
        f.flush()
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            r = p.wait(A.limit)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            r = 'no end after %d s' % A.limit
    o = open(log, errors='replace').read()
    if r and not cold and re.search(r'cannot allocate|out of memory|no VRAM|does not fit', o):
        o, r, _ = run(name + '_cold', args, 64, more)
        return o, r, ' (with 64 of 512 experts a layer in host RAM: it did not fit otherwise)'
    return o, r, ''


def check(name, args, pat, say=None):
    if A.only and name not in A.only:
        return None
    o, r, note = run(name, args)
    m = re.search(pat, o)
    if m:
        add(name, r == 0, (say(o, m) if say else m[0]) + note)
    else:
        last = [x for x in o.strip().split('\n') if x][-1:]
        add(name, False, 'exit %s: %s' % (r, (last or [''])[0][:200]))
    return o if m else None


def links(t):
    """The same prompt and reply with every exchange as P2P and with all of them through host memory: the same tokens and the same bits of every card's state. The other checks compare the engine with
    itself on the links it chose; this one finds a wrong path"""
    if A.only and 'links' not in A.only:
        return
    got = []
    for name, env in (('links_p2p', {'QE_COMM': 'p2p', 'QE_DECODE_COMM': 'p2p'}), ('links_host', {'QE_P2P': '0'})):
        o, r, _ = run(name, ['--ids', t['long'], '--prompt-len', '40961', '--gen', '64', '--state-hash'], more=env)
        if name == 'links_p2p' and 'peer access between all' not in o:
            return add('links', None, 'no P2P between these cards: every exchange goes through host memory')
        v = [x for x in o.split('\n') if re.match(r'state \d+ card \d|gen 0:', x)]
        m = re.search(r'= (\d+) tok/s, chunk', o)
        if r or not v:
            return add('links', False, '%s ended with %s: see %s.log' % (name, r, os.path.join(A.out, name)))
        got.append((v, m[1] if m else '?'))
    (a, x), (b, y) = got
    pick = next((w for n, _, w in rows if n == 'exchange'), '')   # the way the start chose for the prompts by itself
    slow = x.isdigit() and y.isdigit() and 'prompts ' in pick and (int(x) < 0.85 * int(y) if 'prompts from card to card' in pick else int(y) < 0.85 * int(x))
    bad_ = next((i[:20] for i, j in zip(a, b) if i != j), None) if len(a) == len(b) else 'number of lines'
    add('links', bad_ is None and not slow, ('P2P and host memory give the same 64 tokens and states' if bad_ is None else 'P2P and host memory differ, first at: %s' % bad_) +
        '; 40,960 tokens read at %s tok/s with P2P, %s without' % (x, y) + ('; THE START CHOSE THE SLOWER WAY for the prompts' if slow else ''))


def engine(t):
    long_, ctx = t['long'], ['--ctx', '4096']
    want = WANT.split()

    def same(o, m):
        got = m[1].split()
        n = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        return '%d of %d tokens as the official model' % (n, len(want))
    for mode in ('int8', 'bf16'):
        o = check('text_' + mode, ['--ids', t['short'], '--gen', str(len(want)), '--gdp', mode] + ctx, r'gen 0:((?: \d+)+)', same)
        if o and not rows[-1][2].startswith('%d of' % len(want)):
            rows[-1] = (rows[-1][0], False, rows[-1][2])
            print('  ^ FAILED: the text leaves the official model too early')
        if o and mode == 'int8':
            x = re.search(r'mistral5: (\d cards: steps exchange .*)', o)
            if x:
                add('exchange', False if 'WARNING' in x[1] else None, x[1][:260])
            for x in o.split('\n'):
                if re.match(r'mistral5: .*(steps exchange|WARNING peer|experts per layer in host RAM)|\[comm\] (topology|decode|prefill)|card \d: engine', x):
                    print('    ' + x)
    links(t)
    n_ok = lambda o, m: '%s of %s' % (m[1], m[2])
    for kv in ('split', 'ram'):
        k = ['--kv', kv]
        check('rows_' + kv, ['--ids', t['three'], '--chunk', '2048', '--check-rows', '16'] + ctx + k, r'rows: (\d+) of (\d+) ok', n_ok)
        check('drafts_' + kv, ['--ids', long_, '--prompt-len', '1500', '--mtp', '5', '--check-mtp', '160'] + ctx + k, r'mtp: (\d+) of (\d+) ok', n_ok)
        check('batch_' + kv, ['--ids', t['nine'], '--chunk', '2048', '--mtp', '5', '--check-batch'] + ctx + k, r'batch: (\d+) of (\d+) ok', n_ok)
    check('cuts', ['--ids', long_, '--prompt-len', '8100', '--ctx', '9216', '--mtp', '5', '--check-cuts', '1003'], r'cuts: (\d+) of (\d+) states', n_ok)
    check('steering', ['--ids', long_, '--prompt-len', '901', '--chunk', '2048', '--check-steer'] + ctx, r'steering: all ok')
    check('long_select', ['--ids', long_, '--prompt-len', '40961', '--gen', '8', '--check-select'], r'decode 8 tokens', lambda o, m: '40,961 tokens, selection over all cards as a sort on the host')
    if not A.quick:
        check('sampler', ['--ids', long_, '--prompt-len', '1500', '--mtp', '7', '--check-sample', '800'] + ctx, r'sample: (\d+) of (\d+) ok', n_ok)
    rate = lambda o, m: '%s tok/s' % m[1]
    check('speed_prompt_8k', ['--ids', long_, '--prompt-len', '8193', '--gen', '8', '--pf-runs', '3'], r'prefill 8192 tokens .* = (\d+) tok/s, chunk', rate)
    check('speed_one', ['--ids', long_, '--prompt-len', '2400', '--gen', '600', '--mtp', '5'], r'with drafts after \d+: ([\d.]+) tok/s', lambda o, m: '%s tok/s, one conversation with drafts' % m[1])
    check('speed_nine', ['--ids', t['nine'], '--chunk', '2048', '--mtp', '5', '--gen', '250', '--batch'] + ctx, r'drafts 5, batch of 9, .*', lambda o, m: m[0][:150])
    if not A.quick:
        for kv in ('split', 'ram'):
            check('history_100k_' + kv, ['--ids', long_, '--prompt-len', '101500', '--ctx', '131072', '--kv', kv, '--pf-pieces', '600,600,100', '--gen', '8'], r'history (\d+) tokens in ([\d.]+) ms',
                  lambda o, m: 'history of %s tokens read in %.1f s; %s' % (m[1], float(m[2]) / 1e3, ', '.join('%s more tokens %s ms' % x for x in re.findall(r'turn of (\d+) tokens at \d+: ([\d.]+) ms', o))))


def ask(body, limit=300):
    q = urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions' % A.port, json.dumps(dict({'model': 'm', 'temperature': 0}, **body)).encode(), {'Content-Type': 'application/json'})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(q, timeout=limit))
    return r['choices'][0]['message'], r.get('usage') or {}, time.time() - t0


def page_effort(dump):
    """[srv-side-effort] a web page as Claude Code asks for it (one message, no tools, no `thinking`, its session in metadata; the session's effort is high) and an agent's turn at the same effort: the effort that stands in the rendered
    prompt (QE_DUMP_PROMPTS). The page: low, with QE_SIDE_EFFORT=0 the session's; the turn: always the session's"""
    page = 'Web page content:\n---\nThe harbour museum opens at 9:40 and closes at 17:15. On Mondays it stays closed.\n---\nWhen does the museum open? Answer with the time only.'
    tool = [{'name': 'get_weather', 'description': 'Weather of a city', 'input_schema': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}]
    got = []
    for more in ({}, {'tools': tool}):
        body = dict({'model': 'm', 'max_tokens': 1500, 'temperature': 0, 'messages': [{'role': 'user', 'content': page}], 'output_config': {'effort': 'high'},
                     'metadata': {'user_id': json.dumps({'session_id': 'check'})}}, **more)
        q = urllib.request.Request('http://127.0.0.1:%d/v1/messages' % A.port, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        t0 = time.time()
        r = json.load(urllib.request.urlopen(q, timeout=300))
        s, text = time.time() - t0, ''.join(x.get('text', '') for x in r['content'] if x['type'] == 'text')
        last = max((x for x in os.listdir(dump) if x.endswith('.txt')), key=lambda x: float(x[:-4]))
        e = re.findall(r'"reasoning_effort": "(\w+)"', open(os.path.join(dump, last)).read())
        got.append((e[-1] if e else '?', '9:40' in text, s, r['usage']['output_tokens']))
    v = os.environ.get('QE_SIDE_EFFORT', '').strip().lower()
    want = {'': 'low', 'low': 'low', 'minimal': 'low', 'xhigh': 'max', 'max': 'max'}.get(v, 'high')   # (0, off and an unknown word: the session's; medium is high on this model)
    add('server_page_effort', got[0][:2] == (want, True) and got[1][:2] == ('high', True),
        "session at high effort: a page's prompt at %s (%s expected; %.1f s, %d tokens), an agent's turn at %s (%.1f s, %d tokens); right answers %d of 2" % (got[0][0], want, got[0][2], got[0][3], got[1][0], got[1][2], got[1][3], got[0][1] + got[1][1]))


def server(t):
    if A.only and 'server' not in A.only:
        return
    log = os.path.join(A.out, 'server.log')
    before = smi('memory.used')
    dump = os.path.join(os.path.abspath(A.out), 'prompts')
    shutil.rmtree(dump, ignore_errors=True)
    env = dict(os.environ, QE_DEVICES=A.devices, CUDA_DEVICE_ORDER='PCI_BUS_ID', QE_READ_AHEAD='0', QE_DUMP_PROMPTS=dump)
    with open(log, 'w') as f:
        p = subprocess.Popen(['bash', ROOT + '/server/run.sh', str(A.port), '--host', '127.0.0.1', '--model', A.model, '--vision', '1'], stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen('http://127.0.0.1:%d/v1/models' % A.port, timeout=2)
                break
            except OSError:
                if p.poll() is not None or time.time() - t0 > 1200:
                    add('server_start', False, 'no server: see %s' % log)
                    print('\n'.join(open(log, errors='replace').read().strip().split('\n')[-8:]))
                    return
                time.sleep(1)
        add('server_start', True, 'ready after %.0f s; memory used per card, MiB: %s before, %s after' % (time.time() - t0, ' / '.join(before), ' / '.join(smi('memory.used'))))
        for x in open(log, errors='replace'):
            if re.search(r'mistral5: (\d cards|the cards differ|this start|WARNING|card \d.*host RAM|K/V|VRAM kept|.*mode, at most|.*pool)|\[comm\]|host-RAM|ready', x):
                print('    ' + x.rstrip()[:400])
        effort = {'reasoning_effort': 'low', 'max_tokens': 600}
        m, u, s = ask(dict(effort, messages=[{'role': 'user', 'content': 'What is 17 * 23? Answer with the number only.'}]))
        add('server_chat', '391' in (m.get('content') or ''), '%.1f s: %r' % (s, (m.get('content') or '')[:60]))
        tool = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather of a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
        m, u, s = ask(dict(effort, tools=tool, messages=[{'role': 'user', 'content': 'What is the weather in Lisbon right now?'}]))
        c = (m.get('tool_calls') or [{}])[0].get('function') or {}
        try:
            city = json.loads(c.get('arguments') or '{}').get('city', '')
        except ValueError:
            city = '?'
        add('server_tool_call', c.get('name') == 'get_weather' and 'isbon' in city, '%.1f s: %s(%s)' % (s, c.get('name'), city))
        try:
            page_effort(dump)
        except Exception as x:                                                   # (the checks below still run)
            add('server_page_effort', False, '%s: %s (see %s)' % (type(x).__name__, x, log))
        def chunk(k, d):
            return struct.pack('>I', len(d)) + k + d + struct.pack('>I', zlib.crc32(k + d))
        for name, w in (('server_image', 448), ('server_large_image', 1540)):   # one red square; the largest needs the most room on the encoder's card
            png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, w, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress((b'\0' + b'\xe0\x10\x10' * w) * w)) + chunk(b'IEND', b'')
            try:                                                                # (a refused image does not end the list: the checks below still run)
                m, u, s = ask(dict(effort, messages=[{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}},
                                                                                  {'type': 'text', 'text': 'Which colour is this image? One word.'}]}]))
            except Exception as x:
                add(name, False, '%d x %d: %s: %s (see %s)' % (w, w, type(x).__name__, x, log))
                continue
            add(name, 'red' in (m.get('content') or '').lower(), '%d x %d, %.1f s: %r' % (w, w, s, (m.get('content') or '')[:40]))
        # twenty: steps with many rows where the cards have room for them, a queue where they do not
        cities = {'France': 'Paris', 'Japan': 'Tokyo', 'Canada': 'Ottawa', 'Kenya': 'Nairobi', 'Peru': 'Lima', 'Norway': 'Oslo', 'Italy': 'Rome', 'Spain': 'Madrid', 'Greece': 'Athens', 'Egypt': 'Cairo',
                  'Cuba': 'Havana', 'Poland': 'Warsaw', 'Austria': 'Vienna', 'Hungary': 'Budapest', 'Portugal': 'Lisbon', 'Ireland': 'Dublin', 'Finland': 'Helsinki', 'Sweden': 'Stockholm',
                  'Chile': 'Santiago', 'Thailand': 'Bangkok'}
        with cf.ThreadPoolExecutor(20) as ex:
            f = {k: ex.submit(ask, dict(effort, messages=[{'role': 'user', 'content': 'Name the capital of %s, then write 150 words about it.' % k}])) for k in cities}
            r = {k: x.result() for k, x in f.items()}
        good = sum(cities[k] in (r[k][0].get('content') or '') for k in cities)
        n, w = sum(x[1].get('completion_tokens', 0) for x in r.values()), max(x[2] for x in r.values())
        add('server_twenty_at_once', good == 20, '%d of 20 name the right capital; %d tokens in %.1f s = %.0f tok/s together' % (good, n, w, n / w))
        filler = ' '.join('Line %d of the inventory: %d boxes on shelf %d.' % (i, i * 7 % 91, i % 40) for i in range(1, 2600))
        text = filler[:len(filler) // 3] + ' The code of the blue door is 48213. ' + filler[len(filler) // 3:]
        for turn, q in (('server_long_prompt', 'What is the code of the blue door? Answer with the number only.'), ('server_same_again', 'What is the code of the blue door? Only the number.')):
            m, u, s = ask(dict(effort, messages=[{'role': 'user', 'content': text + '\n\n' + q}]))
            add(turn, '48213' in (m.get('content') or ''), '%s prompt tokens, answer after %.1f s: %r' % (u.get('prompt_tokens'), s, (m.get('content') or '')[:40]))
        add('server_memory', None, 'memory used per card after the requests, MiB: ' + ' / '.join(smi('memory.used')))
    except Exception as x:   # a request that failed: the table says so, the log has the reason
        add('server_requests', False, '%s: %s (see %s)' % (type(x).__name__, x, log))
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--model', required=True)
    a.add_argument('--devices', default='0,1,2,3')
    a.add_argument('--out', default='check_cards')
    a.add_argument('--only', default='', type=lambda s: [x for x in s.split(',') if x])
    a.add_argument('--quick', action='store_true')
    a.add_argument('--port', type=int, default=18899)
    a.add_argument('--limit', type=int, default=900, help='seconds a check may take')
    A = a.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit('ended from outside'))   # through the finally blocks: the server has a session of its own and would stay on the cards
    n = len(A.devices.split(','))
    if n not in (2, 3, 4):
        sys.exit('2, 3 or 4 cards')
    A.model, A.out = os.path.abspath(A.model), os.path.abspath(A.out)
    BIN = os.path.join(ROOT, 'build_mistral5' + ('' if n == 3 else '_%d' % n), 'm5_run')
    os.makedirs(A.out, exist_ok=True)
    print('cards %s: %s; total MiB %s, used %s; driver %s' % (A.devices, ' / '.join(smi('name')), ' / '.join(smi('memory.total')), ' / '.join(smi('memory.used')), (smi('driver_version') or ['?'])[0]))
    if os.path.exists(BIN):
        try:
            t = texts()
        except ImportError as x:
            t = None
            add('engine', False, 'not checked, a Python module is missing (%s): run this with the Python of the server' % x)
        if t:
            engine(t)
    else:
        print('no %s: only the server is checked' % BIN)
    server(None)
    bad = sum(r[1] is False for r in rows)
    head = '| Check | Result | Details |\n|---|---|---|\n'
    table = head + '\n'.join('| %s | %s | %s |' % (x, {True: 'ok', False: 'FAILED', None: '-'}[y], z.replace('|', '/')) for x, y, z in rows)
    open(os.path.join(A.out, 'table.md'), 'w').write(table + '\n')
    print('\n%s\n\n%d of %d checks failed. Logs and this table: %s' % (table, bad, sum(r[1] is not None for r in rows), A.out))
    sys.exit(bad != 0)
