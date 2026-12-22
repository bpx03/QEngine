# Ventana TP6 (INT8-V2 sobre 6 tarjetas) — informe 2026-12-17

Rama `cristianflorett/qwen-int8-tp6` @ `142e31d` (linaje gate SHIP). Imagen servible fijada:
`qengine:qfn-int8-tp6-cc22a6b-lf`, ID `sha256:3d2dded9…02ecf`, revisión `cc22a6b947…` (verificada por
`docker image inspect` al inicio y en cada arranque). Rig `cristian@192.168.1.133`.
Logs de la ventana: `/home/cristian/qfn-window-20261217-175620/` en el rig.
Regla de oro cumplida: cada parada de motor se hizo dentro del comando que relanzaba (o restauraba); en ningún
momento quedó el rig sin motor (verificado con `/health` al cerrar cada comando).

## Veredicto por brazo

| brazo | config | resultado |
|---|---|---|
| A control TP3 (5f053bd, producción) | n=3, WARMUPS=1, MAX_TOKENS_CODE=1000, PREFILL_PROBE=0, guard PASS (delta 8/8) | narrative **212,81** (CV 3,7 %) / code **291,66** (CV 3,7 %); TTFT corto ~50 ms; MTP fired 8/8, accept_len_mean 3,02. Referencia del 16 (212,45 / 288,64) reproducida |
| B TP6 paridad + FLASH_GRAPH=0 | split 1,1,1,1,1,1, MTP_CONF=0, DYN off, sin grafos | **no medible — TP6 no arranca** (crash idéntico al resto de intentos; ver bug) |
| C realista (lanzador) | split 1,27…, defaults | **no arranca** (crash en warmup de prefill; 2 boots: graphs on y graphs off) |
| D pesaje 1,15… / E FLASH_COMM=host / E2 p2p / F TP5 | — | cancelados por decisión del coordinador al confirmarse el bug |
| control down-INT8 (FLASH_MOE_WIN=0 + batch que desborda) | — | no ejecutado (exigía TP6 arriba); la línea de modo del bug sí quedó documentada del log de producción: `[flash] MoE down in slot windows: 2542-4096 rows x 11 slots over 22528 slot rows` — el modo ventanas entra con prefiils de ≥ ~2048 filas; decode (m ≤ 4) nunca entra |

**Decisión que informaba la ventana (B-off vs A): no obtenible.** TP6 con el build `cc22a6b` no sirve ni una
sola petición: muere en el prefill de warmup en los cuatro arranques, con grafos encendidos, apagados,
split 1,27 y split 1, y con `CUDA_LAUNCH_BLOCKING=1`. El fix del camino SP-HC de prefill a 6 rangos es
prerequisito de cualquier medición.

## TTFT profundo en TP3 (referencia, CON caveat de contaminación)

Sonda propia (haystack fresco salado, calibración por `usage.prompt_tokens`; 32 K cache-warm = mismo prompt
dos veces). Las dos pasadas quedaron contaminadas por tráfico concurrente en el motor (guard rc=3; delta
12/10 y 17/10 — el "main agent" de Orca usando el mismo motor), así que los valores son indicativos:

| medida | pasada 1 | pasada 2 |
|---|---|---|
| TTFT 10 K frío | 3 535 ms | 6 216 ms |
| TTFT 32 K frío | 8 593 ms | 16 738 ms (13 484 / 19 992) |
| TTFT 262 K frío | 119 490 ms | 91 929 ms |
| 32 K cache-hit | 245 ms (frío previo 16 289) | 545 ms (frío previo 10 956) |

Prefijo-caché activo y efectivo (×30-60). Para el criterio del PLAN (TTFT 262 K en TP6 vs TP3) habrá que
re-tomar la base con el rig quieto.

## Fixture GPU de la ventana

`flash_tp5_unit --ranks 6` (imagen de test `630c1d02`, las seis tarjetas libres): **PASS** —
«6 real ranks, host LL reduce/gather 70 graph units, HC pull all-reduce (P2P, every pair pulling),
FP32/FP16 staged exchanges, DeltaNet passed». Trampa encontrada: la imagen de test lleva
`CUDA_VISIBLE_DEVICES=''` fijado en el `Config.Env` (herencia del stage de tests en CPU) y el fixture veía
0 dispositivos (`cudaErrorNoDevice`); hay que pasarlo explícito (`-e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`).
Coste del fallo de la primera pasada: el swap restauró TP3 según protocolo y se repitió la ventana de parada.

## TP6: qué cuaja y dónde muere

Cuaja todo el camino nuevo hasta el primer prefill (idéntico en los 4 boots):

- primera línea del port del loader (Item 30): `[flash] validated manifest: 398 body + 11 MTP native INT8
  matrices in 7 shards; MTP headers validated; self-contained ngram — 320001446 rows plus 90 padding rows,
  51840267624 bytes` ✔
- `[comm]` con las 15 parejas dirigidas: 13,0 GB/s x16↔x16, 6,6 GB/s con x8; tax P2P 63,7 → prefill por
  copy-engine y decode por memoria de host fijada (el mismo veredicto que en producción) ✔
- modo `tp` forzado, 2..6 tarjetas aceptadas ✔; MTP cargada en los 6 rangos (377/478 grupos nativos W8 por
  rango) ✔; 122,7 GB de expertos + n-gram 51,8 GB fijado en 17,6 s solapado ✔

Muere en el warmup de arranque del server (`server/engine.py:214 _init`):

```
[flash] prefill: sequence-parallel HC
CUDA error cudaErrorInvalidValue at /src/src/flash/flash.cu:12224: invalid argument
qengine:   worker 0..5 host: last launch 'prefill batch (pos, rows)' (0, 96), 1 launches, 0.7 s ago
qengine: fatal signal 6 (SIGABRT) … engine job: qe_prefill_more_slot
```

- `flash.cu:12224` es el `CUDA_CHECK(cudaStreamSynchronize(st_))` de `prefill_batch`: el sync que recoge el
  error, no el sitio. Con `FLASH_GRAPH=0` (run_cached en eager) y con `CUDA_LAUNCH_BLOCKING=1` el punto no
  se mueve → **no es la captura del grafo**: un launch dentro del trunk de prefill SP-HC queda sin comprobar
  y su `invalid argument` salta en el primer check posterior.
- Repro exacto: imagen `cc22a6b-lf`, `FLASH_PAR=tp` con 6 rangos, primera pasada de prefill (chunk de 96
  filas, pos 0) con P2P concedido y `prefill: sequence-parallel HC`. No depende de `--split`,
  `FLASH_GRAPH`, `FLASH_MTP_CONF`, `FLASH_DYN_*` ni `CUDA_LAUNCH_BLOCKING`.
- Auditoría rápida para la ronda de build (apunta donde mirar, no es causa probada): el bloque SP-HC de
  `flash.cu:3778-3795` sí está dimensionado a `kMaxTp` (agflags/agscnt/sp_hu_); los launches de
  `Worker::row_ag` (`flash.cu:10205-10250`) llevan `KCHK`. Sospechosos restantes: launches sin comprobar
  dentro de `trunk_batch` en la rama SP-HC con 6 rangos (configuración de grid/smem o parámetros del kernel
  con arrays por rango que alguien dejó en 4/5 — máscaras `amask`/`pullm`, `Xchg`, buffers por pareja de
  `Comm` en su sitio de allocation), y `k_row_ag_mix/_pull/_fin` con `dim3(ngpu-1, 16)`. `xll_ranks_ok`
  sigue en ≤4 a propósito (documentado) y no entra en esta ruta.
- Nota de higiene para el siguiente lanzamiento TP6: los contenedores caídos quedan con el nombre del
  lanzador (`qengine-qfn-int8-tp6-vision-crash96`, `-diag`, `-nog`, `-b` en Exited); el lanzador NO-GO por
  nombre — el abort134 viejo ya quedó renombrado en esta ventana.

## RAM de host y VRAM por tarjeta en el arranque TP6 (de `tp6-abort-boot.log`)

- Plan de RAM del motor: «pinned at start **79,5 GB**, free above margin **209,9 GB**; expertos host
  **13,4 GB** (estimate 11,9), n-gram 51,8 GB, pool KV 14,2 GB». El PLAN esperaba expertos host ≈ 20-30 GB
  con 6 rangos (riesgo 6: estimación extrapolada); el arranque real pagó **menos** de lo previsto y ni aun
  así cuaja la VRAM.
- `[layout]` por rango y estado final de VRAM (split 1,27 — el del lanzador):
  - rangos 0-2 (x16): 23,7-23,75 GB «weights+state» + 4,2-5,0 GB de expertos fríos en host — libres
    **0,37-0,38 GiB** (el suelo declarado es 0,32; van justas como en producción)
  - rangos 3-5 (x8): 22,08-22,11 GB + 0,00 GB host-backed — libres **1,92-1,93 GiB**
  - MTP replica la parte densa en los 6 rangos y sus expertos van 377/478 por rango (reparto 1,27).
- El aviso del down-INT8 en modo ventanas no llegó a verse en TP6 (no llegó a servir batch), pero la
  condición existe en producción hoy: líneas `MoE down in slot windows` con 2542-4096 filas × 11 slots >
  22528 (batch ≥ ~2048 filas de prefill).

## Estado final de la ventana

**TP3 restaurado y sirviendo** (`~/bin/qwen-int8-working.sh start`, imagen `5f053bd` = `bc5d3212…`):
`/v1/models` id `qwen3.8-flash-next-qengine`, ctx 262144, slots 4; completion de texto («ORCA-OK») y
completion con imagen (prompt_tokens 1462, descripción coherente) — llamada tipo Orca funcionando.
Sin push, sin PR, sin tocar `/Proyectos/QEngine/models` ni contenedores ajenos (el `qengine-dsv4-tp6`
Exitado intacto). Renombrados solo los contenedores TP6 creados en esta ventana.

## Qué queda

1. Ronda de build: fix del prefill SP-HC a 6 rangos (repro arriba) → imagen nueva → re-pin del lanzador.
2. Ventana de medición completa (A-F + control down-INT8 + TTFT profundo limpio) con esa imagen.
3. Base TTFT-262K de TP3 limpia con el rig quieto (la de esta ventana está contaminada).
