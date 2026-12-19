#!/bin/sh
# nvcc launcher for reproducible builds (CMake CUDA_COMPILER_LAUNCHER, also of DSV4, and src/{gptoss,inkling}/build.sh):
#   nvcc_repro.sh nvcc ARGS...
# 1. No address randomization (setarch -R): cicc's output for some kernels depends on heap addresses, so two
#    compiles of one source can give other device code.
# 2. Fixed names for nvcc's intermediate files: by default they are /tmp/tmpxft_<nvcc pid>_..., and that name ends
#    up in the object's symbol table and in cicc's input. A compile with an output file (-o OUT, -o=OUT, -oOUT,
#    --output-file OUT / =OUT) keeps them in OUT.nvcc.d/ (--keep), removed afterwards (also on INT / TERM / HUP).
# Falls back to the plain command where setarch -R is not allowed (e.g. Docker's default seccomp profile).
# QE_REPRO_CUDA=0 / OFF / false / no runs the plain command (tools that want address randomization set it).
case "${QE_REPRO_CUDA:-1}" in
  0|OFF|off|Off|false|FALSE|no|NO) exec "$@" ;;
esac
PRE=""
if setarch -R true 2>/dev/null; then
  PRE="setarch -R"
fi
out=""
prev=""
for a in "$@"; do
  case "$prev" in
    -o|--output-file) out=$a ;;
  esac
  case "$a" in
    -o=*|--output-file=*) out=${a#*=} ;;
    -o?*) out=${a#-o} ;;
  esac
  prev=$a
done
if [ -z "$out" ]; then
  exec $PRE "$@"
fi
kd="$out.nvcc.d"
rm -rf "$kd"
mkdir -p "$kd" || exec $PRE "$@"
trap 'rm -rf "$kd"; exit 130' INT TERM HUP
$PRE "$@" --keep --keep-dir "$kd"
rc=$?
rm -rf "$kd"
exit $rc
