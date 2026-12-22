#!/usr/bin/env bash
# Espera al motor TP6, aserta el arranque (manifiesto 398+11), sonda QOK y
# MTP. Exit 0 = arriba y aserciones OK. No para nada: eso lo hace el llamador.
set -uo pipefail
name=${1:?nombre}
W=$(cat ~/qfn-window-latest)
deadline=700   # 35 min a 3 s
for i in $(seq 1 $deadline); do
  if curl -fsS -m 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "HEALTH-OK: tras ~$((i*3))s"; break
  fi
  st=$(docker inspect -f '{{.State.Status}}' "$name" 2>/dev/null || echo ausente)
  if [[ "$st" != running ]]; then
    echo "DOWN: contenedor $st tras ~$((i*3))s"; docker logs --tail 30 "$name" 2>&1 | tail -30; exit 1
  fi
  sleep 3
done
curl -fsS -m 5 http://127.0.0.1:8000/health >/dev/null 2>&1 || { echo "NO-HEALTH: $deadline*3s y :8000 no responde"; docker logs --tail 50 "$name" 2>&1 | tail -50; exit 1; }
docker logs "$name" > "$W/$name-boot-log.txt" 2>&1
# asercion 1: primera linea del port del loader
if ! grep -m1 -aF "validated manifest: 398 body + 11 MTP" "$W/$name-boot-log.txt"; then
  echo "ASSERT-FAIL: falta la linea 'validated manifest: 398 body + 11 MTP'"; head -20 "$W/$name-boot-log.txt"; exit 1; fi
# modelo servido
mid=$(curl -fsS -m 5 http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null) || { echo "ASSERT-FAIL: /v1/models"; exit 1; }
[[ "$mid" == qwen3.8-flash-next-qengine ]] || { echo "ASSERT-FAIL: id servido=$mid"; exit 1; }
# sonda QOK (igual que qfn-window-240.sh S7.5)
for try in 1 2; do
  out=$(curl -fsS -m 120 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"'"$mid"'","messages":[{"role":"user","content":"Responde exactamente: QOK"}],"max_tokens":8,"temperature":0}' \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])' 2>/dev/null) || true
  [[ "$out" == *QOK* ]] && { echo "QOK-OK: $out"; break; }
  sleep 5
done
[[ "${out:-}" == *QOK* ]] || { echo "ASSERT-FAIL: sonda QOK ($out)"; exit 1; }
# generacion extra para encender MTP y lectura de stats
curl -fsS -m 120 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"'"$mid"'","messages":[{"role":"user","content":"Escribe un parrafo de 120 palabras sobre el mar."}],"max_tokens":200,"temperature":0.6}' >/dev/null 2>&1 || true
if docker logs "$name" 2>&1 | grep -aq "SpecDecoding"; then echo "MTP-OK: lineas SpecDecoding presentes"; else echo "MTP-WARN: sin lineas SpecDecoding todavia"; fi
# RAM/VRAM y lineas clave
{ nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv; free -g; } > "$W/$name-state.txt" 2>&1
docker logs "$name" 2>&1 | grep -aE "host RAM plan|122|experts|VRAM pressure|\[layout\]" | head -40 >> "$W/$name-state.txt"
echo "UP: $name servida ($mid)"
