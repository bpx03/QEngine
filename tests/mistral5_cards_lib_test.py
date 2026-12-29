#!/usr/bin/env python3
"""Mistral 5 Nano has one engine library for every number of cards: the server takes the same one for 1, 2, 3 and 4 cards, refuses any other number with a clear message, and says so if the library is not built. No cards.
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
    ap.__dict__.update({**dict(model=model, devices=devices, split=None, served_name=None, mtp_k=None, prefill_chunk=None, prefill_chunk_idle=None, engine_lib=None, max_ctx=262144, max_ctx_given=False,
                               drop_empty_turns=None, merge_system=None, template=None, vision=0, stats_file=None, given={}), **dict(extra)})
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
    lib = 'build_mistral5/libqmistral5.so'
    os.makedirs(os.path.join(d, 'build_mistral5'))
    open(os.path.join(d, lib), 'w').close()
    for n in (1, 2, 3, 4):
        got = choose(d, model, ','.join(map(str, range(n))))
        chk(got == lib, '%d cards take %s, got %s' % (n, lib, got))
    for n in (5, 6):
        got = choose(d, model, ','.join(map(str, range(n))))
        chk('1 to 4 cards' in got and 'lists %d' % n in got, '%d cards: %s' % (n, got))
    # profiles of 2.7.2 and older name the library of a number of cards
    for old in ('build_mistral5_2/libqmistral5.so', 'build_mistral5_4/libqmistral5.so', 'build_mistral5_1/libqmistral5.so'):
        got = choose(d, model, '0,1', {'engine_lib': os.path.join(d, old)})
        chk(got == lib, 'a profile with %s takes the one library, got %s' % (old, got))
    os.makedirs(os.path.join(d, 'build'))
    open(os.path.join(d, 'build/qmistral5.dll'), 'w').close()
    chk(choose(d, model, '0,1', {'engine_lib': os.path.join(d, 'build/qmistral5_2.dll')}) == 'build/qmistral5.dll', 'and one with qmistral5_2.dll')
    os.makedirs(os.path.join(d, 'build_mistral5_2'))
    open(os.path.join(d, 'build_mistral5_2/libqmistral5.so'), 'w').close()
    chk(choose(d, model, '0,1', {'engine_lib': os.path.join(d, 'build_mistral5_2/libqmistral5.so')}) == 'build_mistral5_2/libqmistral5.so', 'an old library that is still there is taken as named')
    # one card on Windows: refused, unless the library is named by hand (#220)
    was, A.os.name = A.os.name, 'nt'
    try:
        got = choose(d, model, '0')
        chk('one card' in got and '--engine-lib' in got, 'one card on Windows: refused with the way out, got %s' % got)
        chk(choose(d, model, '0', {'engine_lib': os.path.join(d, lib)}) == lib, 'one card on Windows with a library named by hand')
        chk(choose(d, model, '0,1') == lib, 'two cards on Windows')
    finally:
        A.os.name = was
    os.remove(os.path.join(d, lib))
    for n in (1, 2, 3, 4):
        got = choose(d, model, ','.join(map(str, range(n))))
        chk('not built' in got and 'build_mistral5' in got and 'NG=' not in got, 'no build, %d cards: %s' % (n, got))
print('%s: %d of %d checks failed' % ('FAILED' if bad else 'ok', bad, seen))
sys.exit(bad != 0)
