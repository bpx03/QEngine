#!/usr/bin/env bash
# Ventana TP6: UN comando atomico. Para el TP3 de produccion, pasa el fixture
# flash_tp5_unit --ranks 6 con las 6 libres, lanza TP6 con el lanzador de la
# rama (consentimiento no interactivo por stdin) y aserta arranque + QOK + MTP.
# Cualquier fallo: restaura TP3 con qwen-int8-working.sh start dentro del mismo
# script. Termina SIEMPRE con un motor sano o con el reporte de restauracion.
set -uo pipefail
W=$(cat ~/qfn-window-latest)
fail6() {  # $1 motivo
  echo "FAIL: $1"
  echo "-- restaurando TP3 --"
  ~/bin/qwen-int8-working.sh start || echo "RESTORE-FAIL: qwen-int8-working.sh no dejo el motor arriba"
  echo "RESULT: TP3-RESTORED ($1)"
  exit 1
}
echo "== 0. constancia del intento abortado (134, imagen vieja 1ad7052) y liberacion del nombre"
docker logs qengine-qfn-int8-tp6-vision > "$W/tp6-abort134-full.log" 2>&1 || true
docker rename qengine-qfn-int8-tp6-vision qengine-qfn-int8-tp6-vision-abort134 || { echo "el nombre ya estaba libre o renombro mal"; docker ps -a --format '{{.Names}}' | grep -x qengine-qfn-int8-tp6-vision && fail6 "no se pudo liberar el nombre"; }
echo "== 1. parada de produccion (UN solo hueco: este mismo script vuelve a servir)"
docker stop qengine-qfn-int8-pp2tp3-vision || { ~/bin/qwen-int8-working.sh start; echo "RESULT: TP3-RESTORED (stop fallo)"; exit 1; }
for i in $(seq 1 30); do [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]] && break; sleep 2; done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); echo "compute-apps tras parada: $apps"
free -g | head -2
echo "== 2. fixture GPU flash_tp5_unit --ranks 6 (imagen de test 630c1d02, driver real)"
# OJO: la imagen de test lleva CUDA_VISIBLE_DEVICES='' fijado (stage CPU); sin
# lista explicita el fixture ve 0 dispositivos (cudaErrorNoDevice).
sleep 10
docker run --rm --gpus all --ipc=host -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  --entrypoint /src/build/flash_tp5_unit \
  qengine:qfn-int8-tp6-cc22a6b-lf-test --ranks 6 > "$W/fixture-ranks6.log" 2>&1
frc=$?
tail -15 "$W/fixture-ranks6.log"
if [[ $frc -ne 0 ]]; then fail6 "fixture-ranks6 rc=$frc"; fi
echo "FIXTURE-OK rc=0"
echo "== 3. lanzamiento TP6 con el lanzador de la rama (consentimiento por stdin)"
printf 'TP6\n' | bash ~/bin/launch-qfn-int8-tp6.sh launch > "$W/launcher-launch.log" 2>&1
lrc=$?
tail -5 "$W/launcher-launch.log"
if [[ $lrc -ne 0 ]]; then fail6 "launcher rc=$lrc"; fi
echo "== 4. espera + aserciones de arranque (manifiesto 398+11, id servido, QOK, MTP)"
bash ~/bin/qfn-tp6-up.sh qengine-qfn-int8-tp6-vision || { docker stop qengine-qfn-int8-tp6-vision >/dev/null 2>&1; fail6 "arranque-tp6"; }
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv > "$W/tp6-final-state.csv" 2>&1
free -g >> "$W/tp6-final-state.csv"
echo "RESULT: TP6-UP"
