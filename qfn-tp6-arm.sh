#!/usr/bin/env bash
# Lanzador de brazos TP6: replica exactamente los args del lanzador de la rama
# (imagen pineada por ID sha256:qfn-int8-tp6-cc22a6b-lf) cambiando solo nombre,
# --split y los env extra del brazo. El brazo C real se lanza con el lanzador
# original; este script sirve para B/D/E/E2/CW y para relanzar C si hace falta.
#   qfn-tp6-arm.sh <sufijo> <split> [env-override -e ...]
set -euo pipefail
sfx=${1:?sufijo}; split=${2:?split}; shift 2
id=sha256:3d2dded9d6533a5969c1c9228f5b43ea2e6e8c75c85ca9829e8dfa1e6ad02ecf
name=qengine-qfn-int8-tp6-$sfx
models=/Proyectos/QEngine/models
model=$models/Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2
[[ "$(docker image inspect --format '{{.Id}}' qengine:qfn-int8-tp6-cc22a6b-lf)" == "$id" ]] || { echo "NO-GO: ID de imagen no revisado" >&2; exit 1; }
docker run -d --name "$name" --pull never --gpus all --ipc=host \
  --ulimit memlock=-1:-1 --restart=no -p 8000:8080 -p 127.0.0.1:9393:9393 \
  --mount "type=bind,src=$models,dst=$models,readonly" \
  -v "qengine-qfn-int8-tp6-vision-cache:/root/.cache/qengine" \
  -e "QE_MODEL=$model" -e QE_DEVICES=3,5,0,1,2,4 \
  -e FLASH_PAR=tp \
  -e FLASH_KV=ram -e FLASH_KV_RAM_TOKENS=1048576 \
  -e FLASH_MAX_SEQS=4 -e FLASH_KV_ARCHIVE_GB=12 -e FLASH_PREFIX_GB=8 \
  -e FLASH_NGRAM=int8 -e FLASH_NGRAM_PIN=1 -e FLASH_EC=1 -e FLASH_EC_BUDGET=1 \
  -e FLASH_EC_MARGIN_MB=256 -e FLASH_OOM_RESERVE_MB=64 -e FLASH_PIN_VRAM_MB_PER_GB=2 \
  -e FLASH_PIN_THP=0 -e QE_DECODE_COMM=auto -e FLASH_COMM=auto -e QE_COMM_CACHE=refresh \
  "$@" "$id" --vision 1 --max-ctx 262144 --mtp-k 3 --vision-device cuda:1 --split "$split"
