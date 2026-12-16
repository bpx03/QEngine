#!/usr/bin/env bash
# Rig only. No options = read-only preflight; launch requires an approved GPU window.
set -euo pipefail

mode=${1:-preflight}
case "$mode" in preflight|launch) ;; *) echo 'Usage: launch-qfn-int8-pp2tp3.sh [preflight|launch]' >&2; exit 2 ;; esac
fail() { printf 'NO-GO: %s\n' "$*" >&2; exit 1; }
image=qengine:vision-pp2tp3-5f053bd-lf
expected_id=sha256:bc5d32129c0f65d02f7ede0bd2790697bafc95041bfccd1486bd43d9b551309a
revision=5f053bdf43c2ace36e7cb6a28682c5867bff67ac
name=qengine-qfn-int8-pp2tp3-vision
models=/Proyectos/QEngine/models
model=$models/Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2
args=(docker run -d --name "$name" --pull never --gpus all --ipc=host
  --ulimit memlock=-1:-1 --restart=no -p 8000:8080 -p 127.0.0.1:9393:9393
  --mount "type=bind,src=$models,dst=$models,readonly"
  -v "$name-cache:/root/.cache/qengine"
  -e "QE_MODEL=$model" -e QE_DEVICES=3,4,5,2,0,1
  -e FLASH_PAR=pptp -e 'FLASH_PP_MAP=0,1,2|3,4,5' -e QE_PPTP_IMG=1
  -e FLASH_KV=ram -e FLASH_KV_PP=1 -e FLASH_KV_RAM_TOKENS=1048576
  -e FLASH_MAX_SEQS=4 -e FLASH_KV_ARCHIVE_GB=12 -e FLASH_PREFIX_GB=8
  -e FLASH_NGRAM=int8 -e FLASH_NGRAM_PIN=1 -e FLASH_EC=1 -e FLASH_EC_BUDGET=1
  -e FLASH_EC_MARGIN_MB=256 -e FLASH_OOM_RESERVE_MB=64 -e FLASH_PIN_VRAM_MB_PER_GB=2
  -e FLASH_PIN_THP=0 -e QE_DECODE_COMM=auto -e FLASH_COMM=auto -e QE_COMM_CACHE=refresh)
server=(--vision 1 --max-ctx 262144 --mtp-k 3 --vision-device cuda:3)
printf '%q ' "${args[@]}" "$image" "${server[@]}"; printf '\n'

for f in config.json qfn-int8-manifest.json preprocessor_config.json model_mtp.safetensors ngram_int8.safetensors; do
  [[ -s "$model/$f" && -r "$model/$f" ]] || fail "no se puede leer $model/$f"
done
listeners=$(ss -H -ltn '( sport = :8000 or sport = :9393 )') || fail 'ss falló'
id=$(docker image inspect --format '{{.Id}}' "$image") || fail "falta $image"
[[ "$id" == "$expected_id" ]] || fail "ID de imagen no revisado: $id"
actual=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$id")
[[ "$actual" == "$revision" ]] || fail "revisión inesperada: $actual"
[[ -z "$listeners" ]] || fail "puerto 8000 o 9393 ocupado: $listeners"
names=$(docker ps -a --format '{{.Names}}') || fail 'docker ps falló'
if grep -Fxq "$name" <<< "$names"; then fail "ya existe $name; no se reemplaza"; fi
printf 'Preflight sin GPU: %s, puertos libres. No confirma GPU libres.\n' "$id"
[[ "$mode" == launch ]] || exit 0
read -r -p 'Con revisión independiente, ventana autorizada y seis GPU libres, escribe PP2TP3: ' consent
[[ "$consent" == PP2TP3 ]] || fail 'lanzamiento no autorizado'
exec "${args[@]}" "$id" "${server[@]}"
