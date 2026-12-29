#!/usr/bin/env python3
"""Host parts of Glimmer's image tower (no GPU): the resize equals Pillow's byte for byte, token counts follow the processor's rule, weight
layouts, the embedding cache; with nvcc (NVCC, or on the PATH) also jobs, memory and the order between streams of vision.cu on a stand-in for
the CUDA runtime, and its memory beside the engine's other users.   python3 tests/test_glimmer_vision.py [room [NAME]: only the last, or one check of it; rest: only the weights that go back]"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def rule(w, h, cap):
    """(rows, cols) by the processor's rule, written from its description. cap < 0: of a pair of video frames, cells of 56 pixels"""
    cell, cap = 56 if cap < 0 else 28, abs(cap)
    ch, cw = h / cell, w / cell
    r = cw / ch
    if ch * cw > cap:
        ch = (cap / r) ** .5
        cw = ch * r
    c = [(a, b) for a in (math.floor(ch), math.ceil(ch)) for b in (math.floor(cw), math.ceil(cw)) if a >= 1 and b >= 1 and a * b <= cap]
    return min(c, key=lambda t: abs(t[0] / t[1] - h / w)) if c else (max(1, round(ch)), max(1, round(cw)))


def zeros(d):
    """A checkpoint with the tower's tensors, all zero: a sparse file, 1.8 GB long and empty on the disk"""
    D, FF, A, H = 1536, 8960, 4096, 6656
    t = {}

    def lin(name, n, k, bits):
        t[name + ('.weight_packed' if bits == 4 else '.weight')] = ('U8' if bits == 4 else 'I8', [n, k * bits // 8])
        for s in ('scale', 'min')[:3 - bits // 4]:
            t[f'{name}.weight_{s}'] = ('F16', [n, k // 32])
        t[name + '.bias'] = ('BF16', [n])
    V = 'model.vision_tower.'
    for i in range(50):
        p = f'{V}layers.{i}.'
        for m in ('k_proj', 'q_proj', 'proj'):
            lin(p + 'attn.' + m, D, D, 4)
        lin(p + 'mlp.fc1', FF, D, 4), lin(p + 'attn.v_proj', D, D, 8), lin(p + 'mlp.fc2', D, FF, 8)
        t.update({f'{p}norm{a}.{b}': ('BF16', [D]) for a in (1, 2) for b in ('weight', 'bias')})
    t.update({f'{V}ln_{a}.{b}': ('BF16', [D]) for a in ('pre', 'post') for b in ('weight', 'bias')})
    for name, shape in (('vision_adapter.fc1', [A, 4 * D]), ('vision_adapter.fc2', [A, A]), ('vision_projection', [H, A]),
                        ('vision_tower.patch_embedder.patch_embedding', [D, 1176]), ('vision_tower.patch_embedder.position_embedding_table', [1024, D])):
        t[f'model.{name}.weight'] = ('BF16', shape)
    head, at = {}, 0
    for name, (dt, shape) in t.items():
        n = math.prod(shape) * (1 if dt in ('U8', 'I8') else 2)
        head[name] = {'dtype': dt, 'shape': shape, 'data_offsets': [at, at + n]}
        at += n
    h = json.dumps(head).encode()
    h += b' ' * (-len(h) % 8)
    with open(os.path.join(d, 'model.safetensors'), 'wb') as f:
        f.write(len(h).to_bytes(8, 'little') + h)
        f.truncate(8 + len(h) + at)
    with open(os.path.join(d, 'model.safetensors.index.json'), 'w') as f:
        json.dump({'weight_map': {k: 'model.safetensors' for k in t}}, f)
    with open(os.path.join(d, 'config.json'), 'w') as f:
        json.dump({'vision_config': {'hidden_size': D, 'num_hidden_layers': 50, 'intermediate_size': FF, 'patch_size': 14}}, f)


def compiler():
    return next((x for x in (os.environ.get('NVCC'), shutil.which('nvcc'), '/usr/local/cuda/bin/nvcc') if x and os.path.exists(x)), None)


def room(d, cxx, nvcc, vision_o):
    """The tower's memory beside prompts, other programs and card 1's copies: glimmer_tower_room.cpp around the real sources. GL_ROOM_SRC: another tree's src (an older state must fail)"""
    src = os.environ.get('GL_ROOM_SRC') or os.path.join(HERE, '..', 'src')
    g, o = os.path.join(src, 'models', 'glimmer'), [os.path.join(d, 'room' + x) for x in ('.o', '.srv.o', '')]
    state, fronts = (open(os.path.join(g, n)).read() for n in ('state.cuh', 'kv_fronts.cuh'))
    a = state.find('constexpr int IMG_REST_MS')
    a = a if a >= 0 else state.index('struct Tower {')
    with open(os.path.join(d, 'gen_tower.inc'), 'w') as f:
        f.write(state[a:state.index('\n};', a) + 4])
    with open(os.path.join(d, 'gen_margin.inc'), 'w') as f:   # what stays free on a card (GLIMMER_KEEP_GB, Windows: the commit); a tree from before: one number
        a, m = state.find('inline double commit_left'), 'constexpr double FRONT_MARGIN = 600e6;\ninline bool commit_short(double) { return false; }\n'
        if a >= 0:
            b = state.index('inline bool commit_short', a)
            f.write('#include "%s"\n' % os.path.abspath(os.path.join(src, 'common', 'vram_free.h')))
            m = state[a:state.index('\n', b) + 1].replace('return 1e30;', 'return fake::commit;')   # (here the test says what is left)
        f.write('namespace gl {\n' + m + '}\n')
    a = fronts.index('bool Engine::Impl::more_copies')
    with open(os.path.join(d, 'gen_fronts.inc'), 'w') as f:
        f.write('namespace gl {\n' + fronts[a:fronts.index('// ---- copies of a run', a)] + '}\n')
    if not os.path.exists(vision_o):
        subprocess.run([nvcc, '-O1', '-std=c++20', '-ccbin', cxx, '-gencode', 'arch=compute_86,code=compute_86', '--expt-relaxed-constexpr', '-c', os.path.join(g, 'vision.cu'), '-o', vision_o], check=True)
    leaves = ['-DGL_LEAVES'] if 'pool_leaves' in open(os.path.join(g, 'memory_guard.cuh')).read() else []
    subprocess.run([nvcc, '-O1', '-std=c++20', '-ccbin', cxx, *leaves, '-I', g, '-I', d, '-x', 'c++', '-c', os.path.join(HERE, 'glimmer_tower_room.cpp'), '-o', o[0]], check=True)
    subprocess.run([cxx, '-O1', '-std=c++20', '-c', os.path.join(g, 'capi_srv.cpp'), '-o', o[1]], check=True)
    subprocess.run([cxx, '-O1', '-std=c++20', os.path.join(src, 'common', 'load_safetensors.cpp'), o[0], o[1], vision_o, '-lpthread', '-o', o[2]], check=True)
    r = subprocess.run([o[2], d, *sys.argv[2:3]], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
    print(r.stdout, end='')
    if r.returncode not in (0, 1):
        print('FAIL  it ended with', r.returncode, r.stderr[-500:])
    return r.returncode != 0


def tower(d, cxx, only=''):
    """vision.cu without a GPU: glimmer_vision_host.cpp, once more under the thread sanitizer"""
    nvcc = compiler()
    if not nvcc:
        print('SKIP  vision.cu on a stand-in for the CUDA runtime: no nvcc')
        return 0
    zeros(d)
    src, bad = os.path.join(HERE, '..', 'src'), 0
    for what, flags in (('all', []), ('race', ['-fsanitize=thread', '-g'])):
        if only == 'rest' and what == 'race':
            break
        o = [os.path.join(d, what + x) for x in ('.vision.o', '.host.o', '')]
        host = [y for x in flags for y in ('-Xcompiler', x)]
        cc = [nvcc, '-O1', '-std=c++20', '-ccbin', cxx, *host]
        subprocess.run([*cc, '-gencode', 'arch=compute_86,code=compute_86', '--expt-relaxed-constexpr', '-c', os.path.join(src, 'models', 'glimmer', 'vision.cu'), '-o', o[0]], check=True)
        subprocess.run([*cc, '-x', 'c++', '-c', os.path.join(HERE, 'glimmer_vision_host.cpp'), '-o', o[1]], check=True)
        if subprocess.run([cxx, '-O1', '-std=c++20', *flags, os.path.join(src, 'common', 'load_safetensors.cpp'), o[1], o[0], '-lpthread', '-o', o[2]]).returncode:
            print('SKIP  the thread sanitizer: not installed' if flags else 'FAIL  link')
            bad += not flags
            continue
        if only != 'rest':
            bad += host_run(o[2], d, what, flags)
        if not flags:                                        # the weights that go back: a process of its own, the switch is read once
            bad += host_run(o[2], d, 'rest', flags, GLIMMER_TOWER_REST_S='0.2')
    return bad + (room(d, cxx, nvcc, os.path.join(d, 'all.vision.o')) if not only and not os.environ.get('GL_ROOM_SRC') else 0)


def host_run(exe, d, what, flags, **env):
    run = (['setarch', '-R'] if flags and shutil.which('setarch') else []) + [exe, d, what]   # (the sanitizer wants a fixed address space)
    r = subprocess.run(run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, TMPDIR=d, **env), timeout=300)
    print(''.join(x + '\n' for x in r.stdout.splitlines() if x.startswith(('ok', 'FAIL', ' '*6)) or 'the process ends' in x), end='')
    races = r.stdout.count('WARNING: ThreadSanitizer')
    if flags:
        print('ok  ' if not races else 'FAIL', f' {races} data races')
    return r.returncode != 0 or races > 0


def main():
    os.environ.pop('LD_PRELOAD', None)   # the address sanitizer wants to be loaded first
    d = tempfile.mkdtemp()
    exe, bad = os.path.join(d, 'unit'), 0
    try:
        cxx = shutil.which('g++-15') or shutil.which('g++')
        if sys.argv[1:2] == ['room']:
            zeros(d)
            bad = room(d, cxx, compiler(), os.path.join(d, 'vision.o'))
            print('FAILED' if bad else 'all passed')
            return bad
        if sys.argv[1:] == ['rest']:
            bad = tower(d, cxx, 'rest')
            print('FAILED' if bad else 'all passed')
            return bad
        subprocess.run([cxx, '-O2', '-std=c++20', '-Wall', '-fsanitize=address,undefined', os.path.join(HERE, 'glimmer_vision_unit.cpp'), '-lpthread', '-o', exe], check=True)
        rng = np.random.default_rng(1)
        for w, h, ow, oh in [(640, 480, 644, 476), (1600, 900, 1596, 896), (3000, 2000, 2184, 1456), (37, 1000, 28, 1008), (28, 28, 28, 28),
                             (500, 28, 504, 28), (28, 501, 28, 504), (5, 3, 56, 28), (1, 1, 28, 28), (4000, 40, 2800, 28)]:
            for kind in ('noise', 'edges'):
                a = rng.integers(0, 256, (h, w, 3), np.uint8) if kind == 'noise' else (rng.integers(0, 2, (h, w, 3), np.uint8) * 255)
                out = subprocess.run([exe, 'resize', *map(str, (w, h, ow, oh))], input=a.tobytes(), stdout=subprocess.PIPE, check=True).stdout
                diff = int((np.frombuffer(out, np.uint8) != np.asarray(Image.fromarray(a).resize((ow, oh), Image.LANCZOS)).ravel()).sum())
                bad += diff > 0
                print('ok  ' if not diff else 'FAIL', f' resize {w}x{h} -> {ow}x{oh}, {kind}: {diff} of {len(out)} bytes differ from Pillow')
        wrong = n = 0
        for _ in range(300):
            w, h = (int(2 ** rng.uniform(0, 14)) for _ in range(2))
            cap = int(rng.choice([1, 256, 1024, 4096, -256]))
            got = tuple(map(int, subprocess.run([exe, 'cells', str(w), str(h), str(cap)], stdout=subprocess.PIPE, check=True).stdout.split()))
            wrong, n = wrong + (got != rule(w, h, cap)), n + 1
        bad += wrong > 0
        print('ok  ' if not wrong else 'FAIL', f' cells: {wrong} of {n} sizes differ from the rule')
        bad += subprocess.run([exe, 'self']).returncode != 0
        bad += tower(d, cxx)
    finally:
        shutil.rmtree(d)
    print('FAILED' if bad else 'all passed')
    return bad


if __name__ == '__main__':
    sys.exit(bool(main()))
