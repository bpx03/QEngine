#!/usr/bin/env python3
"""Muse Glimmer 1.5: qe_create on lists of cards that are too long, wrong, or partly in use (the choice itself, on made-up machines: glimmer_cards_unit.cpp).

  python3 tests/glimmer_start_test.py LIB MODEL_DIR CASE..     needs cards; CASE: DEVICES[:hog=CARD,GB][:whole]=EXPECTED, for example
    0,1,2,3,7=0,1,2             five numbers given, three cards here
    0,1,2:hog=1,21=0,2          21 GB of card 1 taken by another program
    0:hog=0,9.4=0               too little for everything: starts without the drafter, then with small buffers
    0,1,2:hog=1,15:whole=0      card 1 must hold all weights and cannot: the start on three cards fails, the one on a single card follows
Exit code 0: every start succeeded on the expected cards, and on three cards the one without global pages has window rings for every slot."""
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
lib.qe_destroy.argtypes = lib.qe_max_context.argtypes = [ctypes.c_void_p]
bad = 0
for case in cases:
    given, want = case.rsplit('=', 1)
    devices, *more = given.split(':')
    held = None
    os.environ.pop('GLIMMER_PART', None)
    for m in more:
        if m.startswith('hog='):
            card, gb = m[4:].split(',')
            held = ctypes.c_void_p()
            assert rt.cudaSetDevice(int(card)) == 0 and rt.cudaMalloc(ctypes.byref(held), int(float(gb) * 1e9)) == 0, 'no memory for the hog'
        elif m == 'whole':
            ctypes.CDLL(None).setenv(b'GLIMMER_PART', b'', 1)   # no card may be a part: the start fails where one has to be
    sys.stderr.flush()
    with tempfile.TemporaryFile() as f:                       # the engine writes to file descriptor 2
        old = os.dup(2)
        os.dup2(f.fileno(), 2)
        t = time.time()
        h = lib.qe_create(model.encode(), devices.encode(), 0, None)
        t = time.time() - t
        os.dup2(old, 2), os.close(old)
        f.seek(0)
        log = f.read().decode(errors='replace')
    ran = re.findall(r'runs on cards? ([\d, ]+)', log)
    ok = bool(h) and bool(ran) and ran[-1].replace(' ', '') == want
    for pages, slots, each in re.findall(r'(\d+) pages for (\d+) window rings of (\d+) pages', log):   # three cards: the one without global pages
        if int(pages) < int(slots) * int(each):
            ok = False
            print(f'         {pages} pages for the window rings of {slots} slots, {int(slots) * int(each)} needed: the last slot can hold no conversation')
    print('OK    ' if ok else 'FAILED', case, f'| {t:.1f} s, context {lib.qe_max_context(h) if h else 0}')
    for line in log.splitlines():
        if not ok or 'not used' in line or 'runs on' in line or 'failed' in line or 'free,' in line:
            print('        ', line[:220])
    sys.stdout.flush()
    bad += not ok
    if h:
        lib.qe_destroy(h)
    if held and 'whole' not in more:                          # (after a failed start the engine has reset that card)
        rt.cudaSetDevice(int(card)), rt.cudaFree(held)
    ctypes.CDLL(None).unsetenv(b'GLIMMER_PART')
sys.exit(bad != 0)
