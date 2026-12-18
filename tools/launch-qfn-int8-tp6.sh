#!/usr/bin/env bash
# Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2 en TP6 puro: UNA etapa tensor-parallel de las 6 GPU, sin pipeline.
# Rig solo (6x3090 sm_86). Sin argumentos = preflight de solo lectura; "launch" pide confirmacion y arranca.
# Derivado de tools/launch-qfn-int8-pp2tp3.sh: misma casa (preflight sin GPU, imagen fijada por ID + revision,
# nombre de contenedor y puertos libres, lanzamiento con frase de consentimiento).
#
# La imagen fijada lleva el port del loader de manifiesto (cc22a6b; ver QFN-INT8-TP6-PLAN.md "Item 30"): sin él el
# arranque abortaba 134 con `cannot open .../mtp.safetensors`. El motor de esta rama ya fue ensanchado a 6 rangos
# (port TP5 5609236/3a97e96 + TP6 222e245/8c04245/41d3523): kCommMaxRanks = kMaxTp = 6 (src/kernels/comm.cuh:15,
# src/flash/flash.h:346), make_plan acepta 2 a 6 rangos (src/flash/plan.cu:11), la mascara de parejas dirigida
# es de 64 bits con las posiciones heredadas intactas para rangos 0..3 (comm_pair_bit, src/kernels/comm.cuh:19),
# y el guard de creacion admite FLASH_PAR=tp con 6 tarjetas ("qflash: 2 to 6 GPUs required", src/flash/flash_capi.cpp:4616).
# Sigue en 4: la seleccion AUTOMATICA de TP (pick_par, src/flash/pp_plan.h:1013 - "automatic TP selection is
# limited to 4 cards") y los exchanges de latencia baja xll (xll_ranks_ok, src/flash/flash.cu:7063). Con
# FLASH_PAR=tp y seis tarjetas no hay FLASH_PP_MAP que mapear: una etapa, las 13 capas partidas entre las 6.
# Receta del build y puntos de cambio: QFN-INT8-TP6-PLAN.md.
#
# ------------------------- delta de env contra launch-qfn-int8-pp2tp3.sh -------------------------
# (justificacion linea a linea contra el codigo del motor en QFN-INT8-TP6-PLAN.md)
#   FLASH_PAR=pptp             -> tp                 TP puro: una etapa, todas las capas partidas entre las 6
#                                                    tarjetas; es el modo que sirve imagenes sin opt-in.
#   FLASH_PP_MAP=0,1,2|3,4,5   -> (fuera)            no hay etapas de pipeline que mapear.
#   FLASH_KV_PP=1              -> (fuera)            solo se lee en la guarda de pipeline (src/flash/flash.cu:3216);
#                                                    en TP el pool se dimensiona por las 13 capas KV (flash.cu:3135).
#   QE_PPTP_IMG=1              -> (fuera)            opt-in de imagenes bajo PP x TP (flash_capi.cpp:6499-6502);
#                                                    en TP la guarda no se activa y server/engine.py no corta caps.
#   QE_DEVICES=3,4,5,2,0,1     -> 3,5,0,1,2,4        x16 delante (host 3,5,0), x8 detras (host 1,2,4): ver abajo.
#   --vision-device cuda:3     -> cuda:1             ordinal 1 = host GPU 5 = x16 y no es el rank 0.
#   --split (nuevo)            1.27,1.27,1.27,1,1,1  mas grupos de expertos en las x16, para que las x8 se
#                                                    queden con un reparto que cabe residente y apenas lean
#                                                    expertos de host (flash_capi.cpp:4804-4811 -> make_plan).
#   FLASH_MTP_CONF=0           (brazo paridad)       FLASH_PAR=pp lo apaga; en TP se enciende solo y mueve la
#                                                    anchura de draft de MTP (docs/advanced.md, FLASH_MTP_CONF).
#   sin cambios: FLASH_KV=ram, FLASH_KV_RAM_TOKENS=1048576 (= FLASH_MAX_SEQS 4 x 262144, el suelo "asientos x
#   ventana" del plan de RAM de host, src/host_budget.h:19-22), FLASH_MAX_SEQS=4, FLASH_KV_ARCHIVE_GB=12,
#   FLASH_PREFIX_GB=8, FLASH_NGRAM=int8, FLASH_NGRAM_PIN=1, FLASH_EC*, FLASH_OOM_RESERVE_MB, FLASH_PIN_*,
#   QE_DECODE_COMM=auto, FLASH_COMM=auto, QE_COMM_CACHE=refresh, --max-ctx 262144, --mtp-k 3.
#
# ------------------------- orden de QE_DEVICES con enlaces mixtos x16/x8 -------------------------
# Los collectives TP de este motor son todo-a-todo por pareja dirigida, no un anillo: el mask por par dirigido
# Comm::pullm y una fila de buffers por par (pll / pag / prs1 / prs2 / pxn / xfl / ... en src/kernels/comm.cuh:16-90).
# Con 6 rangos hablan las 15 parejas: NINGUN orden cambia QUE enlaces se usan, y el enlace propio de cada tarjeta
# (5 envios + 5 recibos por paso) es lo que limita el collective. Medido en el arranque del servicio de
# produccion (docker logs, solo lectura, sonda [comm] con FLASH_PAR=pptp): 13 GB/s entre x16 y x16, 6.6 GB/s
# cuando interviene una x8; el ancho de enlace manda (sysfs: host 0,3,5 = x16, host 1,2,4 = x8, todas Gen3).
# Lo que si se puede igualar es CUANTO trabajo cae en cada tarjeta, y ahi es donde se decide el orden:
#   - las tres x16 delante (ordinales 0,1,2) para que --split se lea de izquierda a derecha (x16,x16,x16,x8,x8,x8)
#     y para poder bajar la parte de las x8 sin cambiar el orden de las tarjetas;
#   - rank 0 (host 3, x16): lleva el trabajo de host, los logs y la sonda;
#   - el codificador visual, en ordinal 1 (host 5, x16): sus kernels se solapan con los collectives de su tarjeta
#     (qe_drv_gate) y ahi una x16 paga menos la espera; ademas no es el rank 0.
# Alternativa documentada: 3,4,5,2,0,1 (intercalado x16/x8, el de produccion). Con todo-a-todo no cambia el tiempo
# del collective - cada tarjeta sigue pagando su propio enlace - solo cambia que la tabla de sondas [comm] y el
# reparto por rangos queden mezclados, que es lo que se quiere si alguna vez se prueba un collective jerarquico
# (dos niveles: reduce dentro de x16 / entre grupos) o si el reparto de expertos se pesa por vecindad.
# -----------------------------------------------------------------------------------------------
set -euo pipefail

mode=${1:-preflight}
case "$mode" in preflight|launch) ;; *) echo 'Usage: launch-qfn-int8-tp6.sh [preflight|launch]' >&2; exit 2 ;; esac
fail() { printf 'NO-GO: %s\n' "$*" >&2; exit 1; }
warn() { printf 'AVISO: %s\n' "$*" >&2; }

# Imagen fijada el 2026-12-17 (build desde 10d6e62c, centinela ampliada a flash.cu en d1f6d551 — fix [qfn-tp6-pr4]: k_qsa_comb2_ll guardaba los registros de
# los peers en __shared__ pr[4] y sus bucles indexan pr[g] con g<p.ngpu; con 5 o 6 rangos escribia fuera y reventaba
# el primer draft qsa de decode_calibrate (illegal access "k_qsa_comb2": el 134 de las 19 h con GRAPH=1 via el sync
# de forward_mtp, y los dos 139-nil de las ventanas CONF=0/1 con GRAPH=0+KCHK; el nil es teardown race del exit(1)
# del KCHK, no un segundo bug — ver QFN-INT8-TP6-PLAN.md, "Cierre del 134-en-MTP"). Motor previo: 9ff90f0 (port
# a35403d down slot/win) y antes c93e0647 (fix [qfn-ple-w8] del PLE). Las dos imagenes fijadas hasta hoy
# (acdbe9f0/9ff90f0c y 8f65e604/c93e0647) llevan el pr[4] roto: con ellas la ventana TP6 morira SIEMPRE en el
# primer paso especulativo — no diagnosticar de nuevo sobre esas etiquetas. Build en el rig, contexto LF
# `git -c core.autocrlf=false archive | docker build --build-arg CUDA_ARCHS=86
# --build-arg REVISION=d1f6d551...`; primero --target test: sm_86 + ctest 33/33 (centinela nueva
# qfn_rank_shared_unit; el disk_tier_ram_unit flaky que reaparezca se documenta y se re-ejecuta igual) + python
# 19/19 sin tocar GPU, luego --target runtime, que es la que lleva la etiqueta. Los commits posteriores a d1f6d551
# son launcher/PLAN, no motor. Para reproducir:
#   git -c core.autocrlf=false archive --format=tar HEAD | ssh cristian@192.168.1.133 docker build \
#       -t qengine:qfn-int8-tp6-<sha7>-lf --build-arg CUDA_ARCHS=86 --build-arg REVISION=$(git rev-parse HEAD) \
#       -f Dockerfile -
# LA PROXIMA VENTANA: gate previo obligatorio = docker inspect del contenedor lanzado contra expected_id (el
# digest es la unica credencial; el lanzador del rig vive en ~/bin/launch-qfn-int8-tp6.sh, blob LF de este fichero).
image=qengine:qfn-int8-tp6-d1f6d551-lf
expected_id=sha256:b15e27b7efb89a5f21177a5ec331dba24a7d80fe7adca208f6039876a1cd43d0
revision=d1f6d551652dafa4a73ce38c83acdf1cd5500ab8
name=qengine-qfn-int8-tp6-vision

models=/Proyectos/QEngine/models
model=$models/Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2
prod=qengine-qfn-int8-pp2tp3-vision   # el servicio que ejecuta a este bot: no se toca, solo se mira
qdev=3,5,0,1,2,4                      # x16 (host 3,5,0) | x8 (host 1,2,4)
split=1.27,1.27,1.27,1,1,1            # pesos de grupos expertos por rango (mas parte en las x16)
vision_dev=cuda:1                     # host GPU 5: x16, y no es el rank 0
args=(docker run -d --name "$name" --pull never --gpus all --ipc=host
  --ulimit memlock=-1:-1 --restart=no -p 8000:8080 -p 127.0.0.1:9393:9393
  --mount "type=bind,src=$models,dst=$models,readonly"
  -v "$name-cache:/root/.cache/qengine"
  -e "QE_MODEL=$model" -e "QE_DEVICES=$qdev"
  -e FLASH_PAR=tp
  -e FLASH_KV=ram -e FLASH_KV_RAM_TOKENS=1048576
  -e FLASH_MAX_SEQS=4 -e FLASH_KV_ARCHIVE_GB=12 -e FLASH_PREFIX_GB=8
  -e FLASH_NGRAM=int8 -e FLASH_NGRAM_PIN=1 -e FLASH_EC=1 -e FLASH_EC_BUDGET=1
  -e FLASH_EC_MARGIN_MB=256 -e FLASH_OOM_RESERVE_MB=64 -e FLASH_PIN_VRAM_MB_PER_GB=2
  -e FLASH_PIN_THP=0 -e QE_DECODE_COMM=auto -e FLASH_COMM=auto -e QE_COMM_CACHE=refresh)
server=(--vision 1 --max-ctx 262144 --mtp-k 3 --vision-device "$vision_dev" --split "$split")
printf '%q ' "${args[@]}" "$image" "${server[@]}"; printf '\n'

# ---- preflight (solo lectura: ficheros del modelo, tag/revision, puertos, nombre de contenedor) ----
grep -q PLACEHOLDER <<< "$image$expected_id$revision" && fail 'imagen sin fijar: edita image / expected_id / revision'
for f in config.json qfn-int8-manifest.json preprocessor_config.json model_mtp.safetensors ngram_int8.safetensors \
         tokenizer.json vocab.json chat_template.jinja; do
  [[ -s "$model/$f" && -r "$model/$f" ]] || fail "no se puede leer $model/$f"
done
shards=$(find "$model" -maxdepth 1 -name 'model-000*-of-00007.safetensors' -size +100M 2>/dev/null | wc -l)
[[ "$shards" == 7 ]] || fail "$model: $shards/7 shards legibles"
listeners=$(ss -H -ltn '( sport = :8000 or sport = :9393 )') || fail 'ss falló'
id=$(docker image inspect --format '{{.Id}}' "$image") || fail "falta $image"
[[ "$id" == "$expected_id" ]] || fail "ID de imagen no revisado: $id"
actual=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$id")
[[ "$actual" == "$revision" ]] || fail "revisión inesperada: $actual"
[[ -z "$listeners" ]] || fail "puerto 8000 o 9393 ocupado: $listeners"
names=$(docker ps -a --format '{{.Names}}') || fail 'docker ps falló'
if grep -Fxq "$name" <<< "$names"; then fail "ya existe $name; no se reemplaza"; fi

# GPU y topologia (informativos; el rig tiene 6x3090 con enlaces mixtos verificados por sysfs)
gpus=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
[[ "${gpus:-0}" == 6 ]] || fail "se esperan 6 GPU visibles, hay ${gpus:-0}"
for i in ${qdev//,/ }; do
  b=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$i" 2>/dev/null | tr 'A-Z' 'a-z' | sed 's/^00000000/0000/')
  w=$(cat "/sys/bus/pci/devices/$b/current_link_width" 2>/dev/null || echo '?')
  printf 'rank: GPU host %s -> x%s\n' "$i" "$w"
done
printf 'orden QE_DEVICES=%s (x16 esperado en los 3 primeros rangos: host 3,5,0)\n' "$qdev"

# RAM de host: lo que se fija al arrancar (n-gram 51.8 + pool KV 14.2 + expertos host ~20-30 + margen)
avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
avail_gb=$((avail_kb / 1048576))
if (( avail_gb < 130 )); then
  warn "MemAvailable ${avail_gb} GB < 130 GB: el plan de RAM de host (n-gram 51.8 + pool 14.2 + expertos) apretara"
  printf 'MemAvailable: %s GB\n' "$avail_gb"
fi
running=$(docker ps --format '{{.Names}}') || fail 'docker ps falló'
if grep -Fxq "$prod" <<< "$running"; then
  warn "$prod en ejecucion (es el servicio de este bot): dos motores de 6 GPU no caben en VRAM ni en RAM"
fi
printf 'Preflight sin GPU: %s, puertos libres. No confirma GPU libres ni que la imagen sea un build TP6.\n' "$id"
[[ "$mode" == launch ]] || exit 0

# lanzar: en ventana, con la produccion parada a mano (esta receta no para ni arranca nada)
(( avail_gb >= 130 )) || fail "MemAvailable ${avail_gb} GB insuficiente para el plan de RAM de host"
grep -Fxq "$prod" <<< "$running" && fail "$prod en ejecucion: paralo tu antes de lanzar TP6 (no se para desde aqui)"
read -r -p 'Con revision independiente, ventana autorizada y seis GPU libres, escribe TP6: ' consent
[[ "$consent" == TP6 ]] || fail 'lanzamiento no autorizado'
exec "${args[@]}" "$id" "${server[@]}"
