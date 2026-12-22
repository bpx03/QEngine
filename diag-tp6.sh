#!/usr/bin/env bash
# Diagnostico del crash de prefill TP6 (flash.cu:12224, sync tras graph n=96):
# relanzar con CUDA_LAUNCH_BLOCKING=1 para que el CUDA_CHECK señale el launch
# culpable. Cierra la ventana: termina SIEMPRE con TP3 restaurado salvo que
# TP6 quede sirviendo (rc=0 de qfn-tp6-up).
set -uo pipefail
W=$(cat ~/qfn-window-latest)
echo "== parada de produccion"
docker stop qengine-qfn-int8-pp2tp3-vision || { ~/bin/qwen-int8-working.sh start; echo "RESULT: TP3-RESTORED (stop fallo)"; exit 1; }
sleep 8
echo "== lanzamiento diag (env del lanzador + CUDA_LAUNCH_BLOCKING=1, split 1.27)"
~/bin/qfn-tp6-arm.sh diag 1.27,1.27,1.27,1,1,1 -e CUDA_LAUNCH_BLOCKING=1 > "$W/tp6-diag-run.txt" 2>&1
rc=$?
tail -3 "$W/tp6-diag-run.txt"
if [[ $rc -ne 0 ]]; then ~/bin/qwen-int8-working.sh start; echo "RESULT: TP3-RESTORED (run fallo rc=$rc)"; exit 1; fi
bash ~/bin/qfn-tp6-up.sh qengine-qfn-int8-tp6-diag
rc=$?
docker logs qengine-qfn-int8-tp6-diag > "$W/tp6-diag-boot.log" 2>&1
if [[ $rc -ne 0 ]]; then
  grep -n "CUDA error\|fatal signal\|last launch" "$W/tp6-diag-boot.log" | tail -8
  docker stop -t 30 qengine-qfn-int8-tp6-diag >/dev/null 2>&1
  ~/bin/qwen-int8-working.sh start
  echo "RESULT: TP3-RESTORED (diag rc=$rc)"
  exit 1
fi
echo "RESULT: TP6-DIAG-UP"
