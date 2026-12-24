#!/usr/bin/env python3
"""Muse Glimmer 1.5, images against a running server (needs a card; server with --vision 1, its default for this model): numbers drawn into
images and asked for: one image, two images in order, a second question about them (nothing computed again), the same image in a new
conversation (the engine's cache), a small and a large image, an image beside running replies.

  python3 tests/glimmer_image_live_test.py PORT
Exit code 0: every answer is right."""
import base64
import io
import json
import sys
import threading
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

BASE = f'http://127.0.0.1:{sys.argv[1]}'
BAD = []


def ask(msgs, max_tokens=400):
    d = {'model': 'x', 'messages': msgs, 'max_tokens': max_tokens, 'temperature': 0, 'stream': True, 'stream_options': {'include_usage': True}}
    r = urllib.request.Request(BASE + '/v1/chat/completions', json.dumps(d).encode(), {'Content-Type': 'application/json'})
    t, first, text, use = time.time(), 0, '', {}
    with urllib.request.urlopen(r, timeout=60) as f:
        for line in f:
            if not line.startswith(b'data: ') or b'[DONE]' in line:
                continue
            j = json.loads(line[6:])
            use = j.get('usage') or use
            for c in j.get('choices', []):
                x = c['delta']
                text += x.get('content') or ''
                if not first and (x.get('content') or x.get('reasoning_content') or x.get('reasoning')):
                    first = time.time() - t
    return text, first, time.time() - t, use.get('prompt_tokens', 0), (use.get('prompt_tokens_details') or {}).get('cached_tokens', 0)


def picture(text, w, h, size, color=(20, 60, 160)):
    im = Image.new('RGB', (w, h), (245, 240, 225))
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=size)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
    d.text(((w - x1 + x0) / 2, (h - y1 + y0) / 2), text, fill=color, font=font)
    b = io.BytesIO()
    im.save(b, 'PNG')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()}}


def user(*parts):
    return {'role': 'user', 'content': [p if isinstance(p, dict) else {'type': 'text', 'text': p} for p in parts]}


def case(name, msgs, want, most_new=None):
    try:
        text, first, end, n, cached = ask(msgs)
        at = [text.find(w) for w in want]
        ok = min(at) >= 0 and at == sorted(at) and (most_new is None or n - cached <= most_new)
        print(f"{'OK    ' if ok else 'FAILED'} {name}: prompt {n}, cached {cached}, first token {first:.2f} s, end {end:.2f} s: {text[:120]!r}", flush=True)
    except Exception as e:
        ok, text = False, ''
        print(f'FAILED {name}: {type(e).__name__}: {e} {e.read()[:200] if hasattr(e, "read") else ""}', flush=True)
    if not ok:
        BAD.append(name)
    return text


Q = 'Which number is written in the image? Reply with the number only.'
one = [user(picture('73 918', 900, 600, 190), Q)]
a = case('one image, 900 x 600', one, ['918'])
case('second question about it', one + [{'role': 'assistant', 'content': a}, {'role': 'user', 'content': 'Which color do the digits have? One word.'}], ['lue'], 80)
case('the same image, another conversation', [{'role': 'system', 'content': 'You read images.'}] + one, ['918'])
case('two images, in order', [user('First image:', picture('4417', 700, 500, 200), 'Second image:', picture('8052', 500, 700, 180, (150, 30, 30)), 'Which numbers are written in the first and in the second image? Reply as: first, second.')], ['4417', '8052'])
case('a small image, 200 x 112', [user(picture('659', 200, 112, 80), Q)], ['659'])
case('a large image, 2400 x 1600', [user(picture('A7 30562', 2400, 1600, 330), 'What is written in the image? Reply with it only.')], ['30562'])
out = {}


def reply(i):
    out[i] = ask([{'role': 'user', 'content': f'Count from {i * 100 + 1} to {i * 100 + 60}, separated by commas.'}], 600)


threads = [threading.Thread(target=reply, args=(i,)) for i in range(3)]
for t in threads:
    t.start()
time.sleep(0.4)
case('an image beside three replies', [user(picture('27 441', 1200, 800, 260), Q)], ['441'])
for t in threads:
    t.join()
for i in range(3):
    ok = i in out and str(i * 100 + 60) in out[i][0]
    print(f"{'OK    ' if ok else 'FAILED'} the reply {i} beside it", flush=True)
    if not ok:
        BAD.append(f'reply {i}')
print(f'{len(BAD)} cases failed' if BAD else 'all cases passed')
sys.exit(bool(BAD))
