#!/usr/bin/env python3
"""All blocks of a row's selection wait for each other (Select::meet), so they must be on the card at once. For every served context: does the launch
that rows_block picks (step_rows.cuh: `sel_fits`, before that the condition `nsel > K * sms`) hold a row's blocks, with the registers the compiler gave its
kernels? CPU only. SMs: 3090 82, 4090 128, 5090 170.
  cuobjdump -arch sm_86 -res-usage build_mistral5/m5_run.o > res.txt;  python3 tests/mistral5_select_regs.py res.txt . [SMS=82]"""
import re, subprocess, sys
sms = int(sys.argv[3]) if len(sys.argv) > 3 else 82
src = open(sys.argv[2] + '/src/models/mistral5/step_rows.cuh').read()
m = re.search(r'if \(nsel > (\d+) \* sms\)', src)
K = int(m.group(1)) if m else 10 ** 9                      # 10^9: a source without the split
fits = src.count('if (sel_fits(c, T, j, nsel))') == 2       # the limit comes from the registers of the launch itself
cur, res = None, []
for l in open(sys.argv[1]):
    m = re.search(r'Function (\S+):', l)
    if m: cur = m.group(1).rstrip(':')
    m = re.search(r'REG:(\d+)', l)
    if m and cur: res.append((cur, int(m.group(1)))); cur = None
names = subprocess.run(['c++filt'], input='\n'.join(r[0] for r in res), capture_output=True, text=True).stdout.split('\n')
bad = 0
for (n, r), x in zip(res, names):
    x = x.replace('m5::', '')
    if 'k_stage<' not in x or 'Select' not in x: continue
    mr = '>, true>(' in x.replace('> >', '>>').replace('> >', '>>') or x.split('(Pack')[0].endswith(', true>')
    unsplit = 'ScanW' in x and 'ScIn' in x                # A2 of rows_block, split cache; it runs with mr only
    if ('ScanW' in x and 'ScIn' not in x) or (unsplit and not mr): continue   # --kv copy (1M does not fit); never launched
    per = 512 // max(8, (r + 7) // 8 * 8)                 # blocks of 128 threads in the 65,536 registers of an SM, as sm_blocks (step_plan.h)
    top = 0
    fail = [c for c in range(4096, 1048577, 4096) if not (unsplit and c // 4096 > (per if fits else K) * sms) and c // 4096 > per * sms]
    bad += bool(fail)
    kind = 'more than 5 / 8 rows' if x.find('ExS<false, 4, 2>') >= 0 else ''
    print('%-6s %3d registers, %d blocks per SM, %d at once: %s  %s %s' % ('ok' if not fail else 'FAILED', r, per, per * sms,
          'every context' if not fail else 'contexts %d..%d, a conversation above %d tokens never finishes' % (fail[0], fail[-1], per * sms * 4096), kind, x[13:75]))
print('launches that cannot hold a selection: %d' % bad); sys.exit(bad > 0)
