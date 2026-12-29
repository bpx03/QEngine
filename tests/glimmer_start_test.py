#!/usr/bin/env python3
"""Muse Glimmer 1.5: qe_create on lists of cards that are too long, wrong, or partly in use (the choice itself, on made-up machines: glimmer_cards_unit.cpp).

  python3 tests/glimmer_start_test.py LIB MODEL_DIR CASE..     needs cards; CASE: DEVICES[:hog=CARD,GB][:whole][:vector=DIR[:block]]=EXPECTED, for example
    0,1,2,3,7=0,1,2             five numbers given, three cards here
    0,1,2:hog=1,21=0,2          21 GB of card 1 taken by another program
    0:hog=0,9.4=0               too little for everything: starts without the drafter, then with small buffers
    0,1,2:hog=1,15:whole=0      card 1 must hold all weights and cannot: the start on three cards fails, the one on a single card follows
    0:vector=DIR=0              with steering vectors (glimmer_params_live_test.py --vectors DIR): replies with one, 1 to 16 at once, may take no card memory behind
                                the start [gl15-steer-graphs]
    0:hog=0,1:vector=DIR:block=0   the pool as one block that cannot give way (QE_VRAM_ADAPT=0), 1 GB comes free behind the start: replies WITHOUT a vector take
                                none of it, their graphs were all there. A process of its own: the engine reads that switch once
Exit code 0: every start succeeded on the expected cards, on three cards the one without global pages has window rings for every slot, and (no hog) the memory guard
finds no other program behind the start: the graphs are the engine's own [gl15-own-graphs]."""
import ctypes
import os
import re
import sys
import tempfile
import time

lib_path, model, cases = sys.argv[1], sys.argv[2], sys.argv[3:]
rt = ctypes.CDLL('libcudart.so')
rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
rt.cudaFree.argtypes = [ctypes.c_void_p]
lib = ctypes.CDLL(lib_path)
lib.qe_create.restype, lib.qe_create.argtypes = ctypes.c_void_p, [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
lib.qe_destroy.argtypes = lib.qe_max_context.argtypes = lib.qe_mem_guard.argtypes = [ctypes.c_void_p]
lib.qe_pool_tokens.restype, lib.qe_pool_tokens.argtypes = ctypes.c_longlong, [ctypes.c_void_p]
lib.qe_warmup.restype, lib.qe_warmup.argtypes = ctypes.c_double, [ctypes.c_void_p, ctypes.c_int]
lib.qe_set_steering.argtypes, lib.qe_set_concurrent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float], [ctypes.c_void_p, ctypes.c_int]
lib.qe_start_begin.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.qe_prefill_more_slot.argtypes, lib.qe_start_finish_slot.argtypes, lib.qe_release.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int], [ctypes.c_void_p, ctypes.c_int], [ctypes.c_void_p, ctypes.c_int]
lib.qe_step_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]


def free_mb(cards):
    v = []
    for d in cards:
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        assert rt.cudaSetDevice(d) == 0 and rt.cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t)) == 0
        v.append(f.value / 1e6)
    return v


def replies(h, vector):
    """1 to 16 greedy replies at once, 40 steps with each number, with vector 0 or none: steps of many numbers of rows, each with a graph of its own. Tokens written"""
    from tokenizers import Tokenizer
    tok, n = Tokenizer.from_file(model + '/tokenizer.json'), 0
    lib.qe_set_concurrent(h, 1), lib.qe_set_steering(h, 0 if vector else -1, 1.)
    for together in range(1, 17):
        slots = []
        for i in range(together):
            ids = tok.encode(f'Conversation {together}.{i}. The numbers from {i} on, one per line, each with its square:\n').ids
            s = lib.qe_start_begin(h, (ctypes.c_int * len(ids))(*ids), len(ids), 0, 0, 0, None, 0, None, 0)
            assert s >= 0, f'start refused: {s}'
            while (r := lib.qe_prefill_more_slot(h, s, 4096)) == 0:
                pass
            assert r == 1 and lib.qe_start_finish_slot(h, s) >= 0
            slots.append(s)
        out, cnt = (ctypes.c_int * (64 * together))(), (ctypes.c_int * together)()
        for _ in range(40):
            lib.qe_step_batch(h, (ctypes.c_int * together)(*slots), together, out, cnt)
            assert min(cnt) > 0, 'a step without a token'
            n += sum(cnt)
        for s in slots:
            lib.qe_release(h, s)
    return n


bad = 0
for case in cases:
    given, want = case.rsplit('=', 1)
    devices, *more = given.split(':')
    held = vector = None
    block, took, wrote = 'block' in more, None, 0
    os.environ['QE_VRAM_ADAPT'] = '0' if block else '1'
    os.environ.pop('QE_STEER_DIR', None)
    os.environ.pop('GLIMMER_PART', None)
    for m in more:
        if m.startswith('hog='):
            card, gb = m[4:].split(',')
            held = ctypes.c_void_p()
            assert rt.cudaSetDevice(int(card)) == 0 and rt.cudaMalloc(ctypes.byref(held), int(float(gb) * 1e9)) == 0, 'no memory for the hog'
        elif m.startswith('vector='):
            vector = os.environ['QE_STEER_DIR'] = m[7:]
        elif m == 'whole':
            ctypes.CDLL(None).setenv(b'GLIMMER_PART', b'', 1)   # no card may be a part: the start fails where one has to be
    sys.stderr.flush()
    with tempfile.TemporaryFile() as f:                       # the engine writes to file descriptor 2
        old = os.dup(2)
        os.dup2(f.fileno(), 2)
        t = time.time()
        h = lib.qe_create(model.encode(), devices.encode(), 0, None)
        t = time.time() - t
        pool = 0
        if h:                                                 # as the server goes on
            lib.qe_warmup(h, 2)
            pool = lib.qe_pool_tokens(h)
            for _ in range(8):
                lib.qe_mem_guard(h), time.sleep(.1)
            if held and block:
                rt.cudaSetDevice(int(card)), rt.cudaFree(held)
                held = None
            if vector:
                cards = [int(d) for d in want.split(',')]
                was = free_mb(cards)
                wrote = replies(h, not block)
                took = [a - b for a, b in zip(was, free_mb(cards))]
        os.dup2(old, 2), os.close(old)
        f.seek(0)
        log = f.read().decode(errors='replace')
    ran = re.findall(r'runs on cards? ([\d, ]+)', log)
    ok = bool(h) and bool(ran) and ran[-1].replace(' ', '') == want
    for pages, slots, each in re.findall(r'(\d+) pages for (\d+) window rings of (\d+) pages', log):   # three cards: the one without global pages
        if int(pages) < int(slots) * int(each):
            ok = False
            print(f'         {pages} pages for the window rings of {slots} slots, {int(slots) * int(each)} needed: the last slot can hold no conversation')
    if h and not held and 'another program' in log:
        ok = False
    if took and max(took) > 64:
        ok = False
    print('OK    ' if ok else 'FAILED', case, f'| {t:.1f} s, context {lib.qe_max_context(h) if h else 0}, pool {pool} positions, {lib.qe_pool_tokens(h) if h else 0} behind the guard')
    if took:
        print(f'         {wrote} tokens {"without" if block else "with"} a vector took {", ".join(f"{x:.0f}" for x in took)} MB of the card{"s" * (len(took) > 1)} (at most 64)')
    for line in log.splitlines():
        if not ok or 'not used' in line or 'another program' in line or 'leaves' in line or 'room for' in line or 'steering:' in line or 'runs on' in line or 'failed' in line or 'free,' in line:
            print('        ', line[:220])
    sys.stdout.flush()
    bad += not ok
    if h:
        lib.qe_destroy(h)
    if held and 'whole' not in more:                          # (after a failed start the engine has reset that card)
        rt.cudaSetDevice(int(card)), rt.cudaFree(held)
    ctypes.CDLL(None).unsetenv(b'GLIMMER_PART')
sys.exit(bad != 0)
