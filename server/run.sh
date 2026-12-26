#!/usr/bin/env bash
# Start the QEngine server (OpenAI + Anthropic API), tensor parallel over the selected GPUs.
# usage: server/run.sh <port> [extra args for server/app.py]
#
# GPU selection (default: every GPU present (nvidia-smi -L; 0,1,2 without nvidia-smi); Inkling-2-Mini: one card;
# DeepSeek-V4.1-Flash: 3 cards, or 2 / 4 with DSV4_NC=2 / DSV4_NC=4):
#   QE_DEVICES=0,2 server/run.sh 8080     # physical GPU ids; sets CUDA_VISIBLE_DEVICES=0,2, --devices 0,1
#   CUDA_VISIBLE_DEVICES=0,2 server/run.sh 8080   # same, all visible GPUs are used
#   server/run.sh 8080 --devices 0,1      # explicit --devices (indices within CUDA_VISIBLE_DEVICES) is passed through
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-8080}"
shift || true

if [ -n "${QE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$QE_DEVICES"
else
  if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    # neither set: every GPU present (0..n-1), 0,1,2 when nvidia-smi cannot count them
    _n=0
    command -v nvidia-smi >/dev/null 2>&1 && _n=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
    if [ "${_n:-0}" -gt 0 ]; then CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((_n - 1))); else CUDA_VISIBLE_DEVICES=0,1,2; fi
  fi
  export CUDA_VISIBLE_DEVICES
fi
IFS=, read -ra _vis <<< "$CUDA_VISIBLE_DEVICES"

# --devices on the command line wins; otherwise every visible GPU is used
_devices=""; _model=""
for ((i = 1; i <= $#; i++)); do
  a="${!i}"
  case "$a" in
    --devices=*) _devices="${a#--devices=}" ;;
    --devices) j=$((i + 1)); _devices="${!j:-}" ;;
    --model=*) _model="${a#--model=}" ;;
    --model) j=$((i + 1)); _model="${!j:-}" ;;
  esac
done
_extra=()
# QE_RUNSH_DEVICES tells the server where --devices came from (Inkling keeps one card unless QE_DEVICES / --devices ask
# for more): given (on the command line), qe (QE_DEVICES mapped), all (every visible GPU)
export QE_RUNSH_DEVICES=given
if [ -z "$_devices" ]; then
  _devices=$(seq -s, 0 $((${#_vis[@]} - 1)))
  _extra=(--devices "$_devices")
  if [ -n "${QE_DEVICES:-}" ]; then QE_RUNSH_DEVICES=qe; else QE_RUNSH_DEVICES=all; fi
fi
IFS=, read -ra _req <<< "$_devices"

# sanity check: enough visible GPUs for the requested devices
_avail=${#_vis[@]}
if command -v nvidia-smi >/dev/null 2>&1; then
  _phys=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
  [ "${_phys:-0}" -gt 0 ] && [ "$_phys" -lt "$_avail" ] && _avail=$_phys
fi
# (an index may repeat: Flash-Next pipeline stages sharing a card, e.g. --devices 0,1,2,0 = 4 stages on 3 cards)
_uniq=$(printf '%s\n' "${_req[@]}" | sort -u | wc -l)
_max=$(printf '%s\n' "${_req[@]}" | sort -n | tail -1)
if [ "$_uniq" -gt "$_avail" ] || [ "${_max:-0}" -ge "$_avail" ]; then
  echo "QEngine: ${_uniq} devices requested (--devices $_devices) but only $_avail GPU(s) visible (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)" >&2
  exit 1
fi
# DeepSeek-V4.1-Flash (a GGUF split set, general.architecture deepseek41) runs on the first 3 visible cards, with
# DSV4_NC=2 on the first 2 or DSV4_NC=4 on the first 4 (both opt-in): with fewer, stop here instead of failing in the
# engine's load
_gg=""
if [ -n "${_model:-}" ] && [ -d "$_model" ]; then
  for f in "$_model"/*-00001-of-*.gguf "$_model"/*.gguf; do [ -f "$f" ] && { _gg=$f; break; }; done
fi
_ds4=0
if [ -n "$_gg" ] && LC_ALL=C grep -qa deepseek41 < <(head -c 65536 "$_gg"); then
  [ "${DSV4_NC:-3}" = 4 ] && _ds4=1
  case "${DSV4_NC:-3}" in
    2|3|4) ;;
    *) echo "QEngine: DSV4_NC=$DSV4_NC: DeepSeek-V4.1-Flash runs on 3 cards (the default), 2 (DSV4_NC=2, opt-in) or 4 (DSV4_NC=4)" >&2; exit 1 ;;
  esac
  if [ "${DSV4_NC:-3}" = 2 ] && [ "$_avail" -lt 2 ]; then
    echo "QEngine: DSV4_NC=2 needs 2 GPUs (24 GB each), but only $_avail GPU(s) visible (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES). Unset DSV4_NC for 3 cards" >&2
    exit 1
  fi
  if [ "${DSV4_NC:-3}" = 4 ] && [ "$_avail" -lt 4 ]; then
    echo "QEngine: DSV4_NC=4 needs 4 GPUs (24 GB each), but only $_avail GPU(s) visible (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES). Unset DSV4_NC for 3 cards" >&2
    exit 1
  fi
  if [ "${DSV4_NC:-3}" != 2 ] && [ "$_avail" -lt 3 ]; then
    echo "QEngine: DeepSeek-V4.1-Flash needs 3 GPUs (24 GB each), but only $_avail GPU(s) visible (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES). Select three cards with QE_DEVICES, e.g. QE_DEVICES=0,1,2 server/run.sh $PORT --model $_model" >&2
    exit 1
  fi
fi
# (tested on one card, so no warning at 1 card: Inkling-2-Mini, Qwen4-35B-A3B, Muse Glimmer 1.5; config.json model_type inkling2* / qwen4_moe* / muse_glimmer*)
_one=0
[ "${#_req[@]}" = 1 ] && [ -n "${_model:-}" ] && grep -qsE '"model_type": *"(inkling2|qwen4_moe|muse_glimmer)' "$_model/config.json" && _one=1
# (Mistral 5 Nano has a four-card mode of its own, and one for a single card: docs/models/mistral-5-nano.md)
{ [ "${#_req[@]}" = 4 ] || [ "${#_req[@]}" = 1 ]; } && [ -n "${_model:-}" ] && [ -f "$_model/tekken.json" ] && [ -f "$_model/consolidated.safetensors.index.json" ] && _one=1
if [ "$_one" = 0 ] && [ "$_ds4" = 0 ] && { [ "${#_req[@]}" -lt 2 ] || [ "${#_req[@]}" -gt 3 ]; }; then
  echo "QEngine: warning: ${#_req[@]} GPU(s) requested; the engines are tested on 2 and 3 GPUs (Flash-Next: 2 or 3 cards: tp; 4 cards: tp with peer access between all of them, else pp; 5+ cards: pp, pipeline stages; see docs/hardware.md)" >&2
fi
# no core dumps unless QE_CORE_DUMP=1 (issue #3): a crashed engine holds 50+ GB of pinned host memory and the GPU
# mappings; writing its core kept the GPUs busy for minutes (a restart failed meanwhile) and is rarely usable. The
# crash report (native + Python stacks) is in the log either way.
[ "${QE_CORE_DUMP:-0}" = 1 ] || ulimit -c 0
exec "${PYTHON:-python3}" server/app.py --host 127.0.0.1 --port "$PORT" "${_extra[@]}" "$@"
