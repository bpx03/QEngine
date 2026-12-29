#!/usr/bin/env bash
# Start the QEngine server (OpenAI + Anthropic API), tensor parallel over the selected GPUs.
# usage: server/run.sh --model <folder> [--port 8080] [more options, see python3 server/app.py --help]
#   Without a port it is 8080; a port as the first argument (server/run.sh 8080 --model ...) works too. It works from any folder, also with a relative --model.
#
# GPU selection (default: every GPU present (nvidia-smi -L; 0,1,2 without nvidia-smi); Inkling-2-Mini: one card;
# DeepSeek-V4.1-Flash: 3 cards, or 2 / 4 with DSV4_NC=2 / DSV4_NC=4):
#   server/run.sh --cards 0,2 --model <folder>   # the numbers that nvidia-smi shows; wins over the older ways below
#   QE_DEVICES=0,2 server/run.sh --port 8080     # physical GPU ids; sets CUDA_VISIBLE_DEVICES=0,2, --devices 0,1
#   CUDA_VISIBLE_DEVICES=0,2 server/run.sh --port 8080   # same, all visible GPUs are used
#   server/run.sh --port 8080 --devices 0,1      # explicit --devices (indices within CUDA_VISIBLE_DEVICES) is passed through
set -euo pipefail
_from=$PWD
cd "$(dirname "$0")/.."
PORT=8080
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then PORT=$1; shift; elif [ $# -gt 0 ] && [ -z "$1" ]; then shift; fi   # (an empty "$PORT" of a script: 8080)
# --port N and --port=N work too; --lsa takes 0, 1 or a word, any other number behind it is the port; a relative --model, --assistant, --steer or --drafts is looked for from the caller's folder first, then from QEngine's
_args=(); _next=""; _prev="-"
for a in "$@"; do
  case "$_next" in
    port) PORT=$a; _next=""; continue ;;
    drafts) _next=""; [[ "$a" =~ ^(auto|off|mtp|dflash)$ || "$a" == /* || ! -e "$_from/$a" ]] || a="$_from/$a"; _args+=("$a"); _prev=-; continue ;;
    folder) _next=""; [[ "$a" != /* && ( -e "$_from/$a" || -f "$_from/${a%:*}" ) ]] && a="$_from/$a"; _args+=("$a"); _prev=-; continue ;;   # (--steer FILE:SCALE)
  esac
  case "$a" in
    --port) _next=port; continue ;;
    --port=*) PORT=${a#--port=}; continue ;;
    --model|--assistant|--steer) _next=folder ;;
    --drafts) _next=drafts ;;
    --drafts=*) b=${a#*=}; [[ "$b" =~ ^(auto|off|mtp|dflash)$ || "$b" == /* || ! -e "$_from/$b" ]] || a="--drafts=$_from/$b" ;;
    --model=*|--assistant=*|--steer=*) b=${a#*=}; [[ "$b" != /* && ( -e "$_from/$b" || -f "$_from/${b%:*}" ) ]] && a="${a%%=*}=$_from/$b" ;;
  esac
  # the port at the end: a number that is no option's value
  if [ "$_prev" = lsa ] && [[ "$a" =~ ^[01]$ ]]; then _prev=-
  elif [ "$_prev" != - ] && [ "$_prev" != lsa ]; then _prev=-
  elif [[ "$a" =~ ^[0-9]+$ ]]; then PORT=$a; continue
  else _prev=-; case "$a" in
    --lsa) _prev=lsa ;;
    --disk-eager|--no-dspark|--no-prefix-share|--serial|--tier-reset) ;;   # these take no value
    --*=*) ;;
    --*) _prev=$a ;;
  esac; fi
  _args+=("$a")
done
[[ "$_next" != port && "$PORT" =~ ^[0-9]+$ ]] || { echo "QEngine: the port must be a number, for example: server/run.sh --port 8080 --model <folder>" >&2; exit 2; }
set -- "${_args[@]}"

_cards=""   # --cards (server/core/options.py checks its form and says what it replaces)
for ((i = 1; i <= $#; i++)); do
  case "${!i}" in
    --cards=*) _cards="${!i#--cards=}" ;;
    --cards) j=$((i + 1)); _cards="${!j:-}" ;;
  esac
done
_cards=${_cards// /}
[[ "$_cards" =~ ^[0-9]+(,[0-9]+)*$ ]] || _cards=""
if [ -n "$_cards" ]; then
  export CUDA_VISIBLE_DEVICES="$_cards"
elif [ -n "${QE_DEVICES:-}" ]; then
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
if [ -n "$_cards" ]; then
  _devices=$(seq -s, 0 $((${#_vis[@]} - 1))); QE_RUNSH_DEVICES=qe
elif [ -z "$_devices" ]; then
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
  if [ -n "$_cards" ] && [ "${_phys:-0}" -gt 0 ]; then
    for c in "${_vis[@]}"; do
      [ "$c" -lt "$_phys" ] || { echo "QEngine: --cards $_cards: there is no card $c. This computer has $_phys, numbered from 0 (nvidia-smi -L lists them)" >&2; exit 1; }
    done
  fi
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
  if [ -n "$_cards" ]; then   # (the number of cards comes from --cards)
    _nc=${#_vis[@]}; [ "$_nc" -gt 4 ] && _nc=4; [ "$_nc" -lt 2 ] && _nc=3
    [ -n "${DSV4_NC:-}" ] && [ "$DSV4_NC" != "$_nc" ] && echo "[settings] --cards $_cards is used, not DSV4_NC=$DSV4_NC" >&2
    export DSV4_NC=$_nc
  fi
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
    echo "QEngine: DeepSeek-V4.1-Flash needs 3 GPUs (24 GB each), but only $_avail GPU(s) visible (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES). Select three cards, e.g. server/run.sh --port $PORT --cards 0,1,2 --model $_model" >&2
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
# the environment of the setup (docs/build.md), when none is active and the packages are there
_py=${PYTHON:-python3}
if [ -z "${PYTHON:-}${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ] && [ -x .venv/bin/python ] && .venv/bin/python -c 'import fastapi' 2>/dev/null; then _py=$PWD/.venv/bin/python; fi
# Images need PyTorch, which ./start.sh does not put into .venv before somebody asks for images there: with --vision 1 the first Python that has it, too (PYTHON=... is always taken as it is;
# Muse Glimmer 1.5 needs none, the models that read text only neither)
_vision=0; _prev=""
for a in "$@"; do
  case "$a" in --vision=*) _vision=${a#*=} ;; *) if [ "$_prev" = --vision ]; then _vision=$a; fi ;; esac
  _prev=$a
done
if [ "$_vision" = 1 ] && [ -z "${PYTHON:-}" ] && ! grep -qsE '"model_type": *"(muse_glimmer|gpt_oss|glm|inkling)' "$_model/config.json"; then
  _found=""
  for p in "$_py" python3 "$PWD/.venv/bin/python"; do
    if "$p" -c 'import fastapi, sys; from importlib.util import find_spec as f; sys.exit(not (f("torch") and f("safetensors")))' 2>/dev/null; then _found=$p; break; fi
  done
  if [ -z "$_found" ]; then
    echo "[settings] warning: --vision 1 needs PyTorch, and no Python here has it. This installs it (several GB, once):  $(printf %q "$_py") -m pip install $(grep -oE '^torch==[0-9.]+' requirements.txt 2>/dev/null || echo torch) safetensors --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple" >&2
  elif [ "$_found" != "$_py" ]; then
    echo "[settings] --vision 1 needs PyTorch: the server runs with $(command -v "$_found"), which has it; $_py has not" >&2
    _py=$_found
  fi
fi
exec "$_py" server/app.py --host 127.0.0.1 --port "$PORT" "${_extra[@]}" "$@"
