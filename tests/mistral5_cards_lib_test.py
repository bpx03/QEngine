#!/usr/bin/env python3
"""Which engine library the server takes for Mistral 5 Nano: a build of its own for 1, 2, 3 and 4 cards, a clear message for any other number and for a build that is missing. No cards.
python3 tests/mistral5_cards_lib_test.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'server'))
for v in ('QE_LIB', 'QE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
    os.environ.pop(v, None)
from core import args as A  # noqa: E402

bad = seen = 0


def chk(ok, what):
    global bad, seen
    seen += 1
    if not ok:
        bad += 1
        print('FAILED', what)


def choose(root, model, devices, extra=()):
    """the library's path below root, or the message of the refusal"""
    A.ROOT = root
    ap = type('Args', (), {})()
    ap.__dict__.update(model=model, devices=devices, split=None, served_name=None, mtp_k=None, prefill_chunk=None, prefill_chunk_idle=None, engine_lib=None, max_ctx=262144, max_ctx_given=False,
                       drop_empty_turns=None, merge_system=None, template=None, vision=0, stats_file=None, given={}, **dict(extra))
    try:
        A.resolve_model_args(ap)
    except SystemExit as x:
        return str(x)
    return os.path.relpath(ap.engine_lib, root)


with tempfile.TemporaryDirectory() as d:
    model = os.path.join(d, 'model')
    os.makedirs(model)
    json.dump({'gdp': {}, 'max_position_embeddings': 1048576}, open(os.path.join(model, 'params.json'), 'w'))
    json.dump({}, open(os.path.join(model, 'tekken.json'), 'w'))
    libs = {1: 'build_mistral5_1', 2: 'build_mistral5_2', 3: 'build_mistral5', 4: 'build_mistral5_4'}
    for n in libs.values():
        os.makedirs(os.path.join(d, n))
        open(os.path.join(d, n, 'libqmistral5.so'), 'w').close()
    for n, name in libs.items():
        got = choose(d, model, ','.join(map(str, range(n))))
        chk(got == name + '/libqmistral5.so', '%d cards take %s, got %s' % (n, name, got))
    for n in (5, 6):
        got = choose(d, model, ','.join(map(str, range(n))))
        chk('1 to 4 cards' in got and 'lists %d' % n in got, '%d cards: %s' % (n, got))
    for n, name in libs.items():
        os.remove(os.path.join(d, name, 'libqmistral5.so'))
        got = choose(d, model, ','.join(map(str, range(n))))
        chk('not built' in got and name in got and ('NG=%d ' % n in got) == (n != 3), 'no build for %d cards: %s' % (n, got))
print('%s: %d of %d checks failed' % ('FAILED' if bad else 'ok', bad, seen))
sys.exit(bad != 0)
