#!/usr/bin/env bash
# Review 7 M1, M2 (host, no cards): builds tests/mistral5_admit_room_unit.cpp against kv_pool.h / kv_form.h kv_split.h and the `wide`, `ring`, `room`
# lines of prefill.cuh of a rev (default: the working tree; e.g. 765befc5b: fails) and runs it.
set -euo pipefail
REV=${1:-tree}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cd "$ROOT"
for f in kv_pool.h kv_form.h kv_split.h kv_plan.h state_split.h prefill.cuh; do
  if [ "$REV" = tree ]; then cp "src/models/mistral5/$f" "$T/$f"; else git show "$REV:src/models/mistral5/$f" > "$T/$f" 2> /dev/null || rm "$T/$f"; fi
done
if grep -qs "struct Shape" "$T/state_split.h"; then cp tests/mistral5_cards.h "$T"; SHAPE=-DM5_SHAPE; fi   # (the number of cards is a value of the engine)
grep -E '^\s+((static )?bool wide\(int end\)( const)?|int ring\((int t)?\) const|int room\(\) const) ' "$T/prefill.cuh" > "$T/room_lines.h"
[ "$(wc -l < "$T/room_lines.h")" = 3 ] || { echo "prefill.cuh: wide / ring / room lines not found"; cat "$T/room_lines.h"; exit 2; }
MAP=""; ! grep -q 'struct KvMap' "$T/kv_split.h" || MAP=-DM5_MAP   # which card holds a position: a table since [m5-uneven-index]
OLD=""; grep -q 'struct JointRoom' "$T/kv_pool.h" || OLD=-DM5_OLD_ADMIT
g++ -std=c++20 -O1 ${SHAPE:-} $OLD $MAP -I"$T" tests/mistral5_admit_room_unit.cpp -o "$T/u"
"$T/u"
