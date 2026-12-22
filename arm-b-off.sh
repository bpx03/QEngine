#!/usr/bin/env bash
# Brazo B con FLASH_GRAPH=0 (criterio intermedio del coordinador): para el motor
# que sirva, lanza TP6 paridad sin grafos, bench n=3, y deja el motor arriba.
# Si el arranque cae, restaura TP3 dentro del mismo comando.
set -uo pipefail
W=$(cat ~/qfn-window-latest)
echo "== parada del motor que sirve"
docker stop qengine-qfn-int8-pp2tp3-vision || { ~/bin/qwen-int8-working.sh start; echo "RESULT: TP3-RESTORED (stop fallo)"; exit 1; }
sleep 8
echo "== lanzamiento B: TP6 paridad (split 1..1) + FLASH_GRAPH=0 + MTP_CONF=0 + DYN off"
~/bin/qfn-tp6-arm.sh b 1,1,1,1,1,1 -e FLASH_GRAPH=0 -e FLASH_MTP_CONF=0 -e FLASH_DYN_KVRAM=0 -e FLASH_DYN_SLOTS=0 > "$W/tp6-b-run.txt" 2>&1
rc=$?
tail -3 "$W/tp6-b-run.txt"
if [[ $rc -ne 0 ]]; then ~/bin/qwen-int8-working.sh start; echo "RESULT: TP3-RESTORED (run fallo rc=$rc)"; exit 1; fi
bash ~/bin/qfn-tp6-up.sh qengine-qfn-int8-tp6-b
rc=$?
docker logs qengine-qfn-int8-tp6-b > "$W/tp6-b-boot-log.txt" 2>&1
if [[ $rc -ne 0 ]]; then
  grep -n "CUDA error\|fatal signal\|last launch" "$W/tp6-b-boot-log.txt" | tail -6
  docker stop -t 30 qengine-qfn-int8-tp6-b >/dev/null 2>&1
  ~/bin/qwen-int8-working.sh start
  echo "RESULT: TP3-RESTORED (b boot rc=$rc)"
  exit 1
fi
{ nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv; free -g; } > "$W/b-state.txt" 2>&1
echo "== bench B-off (guard, n=3 narr+code, flags del dia 16; reintentos si hay trafico ajeno)"
grc=9
for try in 1 2 3 4; do
  bash ~/bin/qfn-window-guard.sh "$W/B-off-t$try" --requests 8 --idle-secs 300 -- bash -c "cd /Proyectos/QEngine/bench/club-3090-current && URL=http://127.0.0.1:8000 CONTAINER=qengine-qfn-int8-tp6-b WARMUPS=1 RUNS=3 MAX_TOKENS_CODE=1000 PREFILL_PROBE=0 scripts/bench.sh" > "$W/B-off.log" 2>&1
  grc=$?
  echo "GUARD_RC=$grc (intento $try)"
  [[ $grc -eq 0 ]] && break
  sleep 45
done
grep -aE "summary \[|decode_TPS|TTFT  |n-usable|fired=|status:|GUARD " "$W/B-off.log" | head -20
echo "RESULT: B-OFF-DONE"
