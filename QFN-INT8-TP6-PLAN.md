# Qwen3.8-Flash-Next INT8 en TP6 puro (una etapa, 6 GPU, sin pipeline) — receta

Rama `cristianflorett/qwen-int8-tp6`. Arranque: `d79c1f332c0c97cd58638fd99b83f583ce36be06` (HEAD de
`vision/pptp-int8-v2` al abrir la rama). Nada ejecutado en el rig: solo lecturas (`docker logs`, `docker inspect`,
sysfs, ficheros del modelo). El arnés ni se arranca.

Lanzador: `tools/launch-qfn-int8-tp6.sh` (preflight de solo lectura por defecto; `launch` pide la frase `TP6`).

## Base de la rama (por qué esta línea y no `main`)

- `main` (`dd6b8b0`) es ancestro de esta línea: `git rev-list --left-right --count main...HEAD` = `0 82`. Salir de
  `main` no habría añadido nada y habría dejado fuera el cargador del checkpoint INT8-V2 (`main` no menciona
  `qfn-int8-manifest` en `src/`/`server/`), las correcciones de visión INT8 y el propio
  `tools/launch-qfn-int8-pp2tp3.sh` del que sale este (`main` tiene 11 ficheros en `tools/`, la línea 23).
- La imagen de producción (`qengine:vision-pp2tp3-5f053bd-lf`, ID `sha256:bc5d32…1309a`) lleva la revisión
  `5f053bd`, que **no está** en `main` ni en `HEAD`: vive en la rama `qe-pptp-img` (50 commits propios desde
  `dd6b8b0`; esta línea tiene 82 propios). Consecuencia importante: `HEAD` tiene `kMaxTp = 4`
  (`src/flash/flash.h:346`) mientras que la imagen en producción ya venía con el ancho a 5 rangos
  (`kMaxTp = kCommMaxRanks = 5`, `src/kernels/comm.cuh:15` en `5f053bd`). El ensanche de rangos se perdió al
  rehacer la línea sobre main 2.4.0 (`8de6d46`).

## Veredicto del motor: TP6 puro necesita build nuevo

La ruta sin pipeline es `FLASH_PAR=tp` (`src/flash/pp_plan.h:36-46`, `docs/hardware.md:127`: "every layer split
over the cards"). Las otras formas de "una sola etapa" no existen:

| intento | resultado en el código |
|---|---|
| `FLASH_PAR=tp` con 6 tarjetas | rechazado: `tp_max = kMaxTp = 4` (`flash_capi.cpp:4608-4616`, "qflash: 2 to 4 GPUs required (6 given)"); `make_plan` lanza con >4 rangos (`flash.cu:826-829`) |
| `FLASH_PAR=pptp FLASH_PP_MAP=0,1,2,3,4,5` | rechazado dos veces: 1 sola etapa < 2 etapas (`pp_plan.h:312`) y etapa de 6 > `kMaxGroupTp = 3` (`pp_plan.h:280,317`) |
| `FLASH_PAR=pptp FLASH_PP_TP=6` | mismo rechazo (los grupos salen del tamaño de `FLASH_PP_TP`) |

Con `FLASH_PAR` sin forzar, `auto` baja a `pp` en cuanto hay >4 tarjetas (`flash_capi.cpp:4607`), y con
`FLASH_KV=ram` en 5+ tarjetas se niega a arrancar si el peer access no está verificado
(`flash_capi.cpp:4631-4636`, `5230-5238`).

Límites estructurales que hay que tocar (todos tienen precedente de 5 rangos): arrays por rango dimensionados a
4/5 (`Comm::dev[4]`, `pll`, `pag`, `prs1/2`, `pxn/pxq/pxsc`, `pflags`, `cfl`, `xfl`, `xcnt`, `xsw`, `hrs`, `hag`,
`lbusy`: `src/kernels/comm.cuh:16-90`), la máscara por pareja dirigida con paso de 4 bits (`pullm`,
`comm.cuh:75-80`), y el `__shared__ unsigned keys[kMaxTp * IDX_TOPB]` del select de índices
(`src/flash/flash_kernels.cuh:3112-3118`).

### Receta del cambio (no ejecutada aquí)

Precedente exacto: `7d8bc7c` "Add five-rank tensor-parallel support (TP5) and fixtures" (+ `574b59d`, `71ab914`)
en `qe-pptp-img`: 712 inserciones en 10 ficheros (`flash.cu`, `flash.h`, `flash_capi.cpp`, `flash_kernels.cuh`,
`flash_main.cpp`, `pp_plan.h`, `comm.cu`, `comm.cuh`, `comm_probe.cuh`) más `tests/flash_tp5_unit.cu` (460 líneas).

1. `kMaxTp` = 6 en `flash.h:346` (o `kCommMaxRanks = 6` en `comm.cuh:15` y `kMaxTp = kCommMaxRanks` como en la
   imagen de producción) + `static_assert` de `Comm::dev` (`flash.h:347`).
2. Todos los arrays por rango de `Comm` a 6, y `pullm`: con 6 rangos el esquema actual (rangs 0..3 en bits
   `4·i+j`, rango 4 en los bits 16..24) desborda un `unsigned` → máscara de 64 bits con paso 6.
3. `make_plan` (`flash.cu:826-890`): los cabezales parten — `NQ = 24` y `LNV = 48` son divisibles por 6
   (`flash.h:101-102`): 4 cabezales q y 8 value por rango. `LNK = 16` cabezales key no parten exactos (8 value
   heads por rango sobre 3 value/key) → cabezales key compartidos en las fronteras, igual que hoy con 3 rangos
   (`flash.cu:866-872`); revisar los `static_assert` de reparto.
4. smem del select de índices: `kMaxTp · IDX_TOPB · 4 B` pasa de 8 KB a 12 KB por bloque (`IDX_TOPB = 512`,
   `flash.h:120`): comprobar el presupuesto de smem de esos kernels.
5. Reparto de KV por posición: `period = 512 · ngpu = 3072`, `own = 512` (`flash.cu:884-886`) — sale solo.
6. Llevar los fixtures TP5 a TP6 (tabla de planes, HC pull all-reduce, reglas de planificación en ctest).
7. Imagen: build completo, `git -c core.autocrlf=false archive` del árbol **entero** (el overlay de
   `tools/qfn-pp2tp3-lf-context.py` solo exporta `Dockerfile` + `server`; aquí cambia `src/`, y un CR en un `.cu`
   rompe el build) → `docker build --build-arg CUDA_ARCHS=86 --build-arg REVISION=$(git rev-parse HEAD)`.
   Luego fijar `image` / `expected_id` / `revision` en `tools/launch-qfn-int8-tp6.sh` (están en `PLACEHOLDER`).

Alternativa **sin build nuevo** para la misma ventana: TP5 puro (5 tarjetas) sobre la imagen de producción, que ya
admite `FLASH_PAR=tp` de 2 a 5 rangos — queda una tarjeta fuera, pero mide el salto de 2×TP3 a TP ancho sin
tocar imagen.

## Env TP6, justificado contra el código

| variable | producción (pp2tp3) | TP6 | por qué |
|---|---|---|---|
| `FLASH_PAR` | `pptp` | `tp` | TP puro es el modo sin pipeline (`pp_plan.h:40-44`); además es el modo para el que las imágenes no necesitan opt-in |
| `FLASH_PP_MAP` | `0,1,2\|3,4,5` | — | el mapa solo se lee en pptp (`flash_capi.cpp:4596-4603`) |
| `FLASH_KV_PP` | `1` | — | solo se lee en la guarda de pipeline (`flash.cu:3216-3218`); en TP `kv_nq_own` = 13 siempre (`flash.cu:3135`) |
| `QE_PPTP_IMG` | `1` | — | la guarda de imágenes solo salta con modo B y `nstage != nº rangos` (`flash_capi.cpp:6497-6502`, `pp_plan.h:1107-1114`); sin modo B el server no apaga la cap de visión (`server/engine.py:241-245`) |
| `QE_DEVICES` | `3,4,5,2,0,1` | `3,5,0,1,2,4` | ver "Orden de `QE_DEVICES`" |
| `FLASH_KV` | `ram` | `ram` | con el pool en VRAM el contexto de 262 144 y las colas de 4 asientos no caben; en TP el pool en host es el camino soportado (`flash.cu:3216`) |
| `FLASH_KV_RAM_TOKENS` | `1048576` | igual | 13 capas KV × 1 040 B/token = 13 520 B/token de máquina (`flash.h:97,109,296-298`, `host_budget.h:70`) → 14.2 GB (log de producción: "1.05M tokens = ~14.2 GB pinned"). Es exactamente `FLASH_MAX_SEQS × max-ctx` = 4 × 262 144, el suelo "asientos × ventana" del plan de RAM (`host_budget.h:21,174`) |
| `FLASH_MAX_SEQS` | `4` | igual | asientos del pool; ver riesgo 1 |
| `FLASH_KV_ARCHIVE_GB`, `FLASH_PREFIX_GB` | `12`, `8` | igual | presupuestos del archivo en host, ajenos al modo paralelo (`flash_capi.cpp:4944-4947`) |
| `FLASH_NGRAM=int8`, `FLASH_NGRAM_PIN=1` | sí | igual | la tabla n-gram es peso del bloque PLE: 51 840 267 624 B, una sola copia en host para todos los rangos (`host_budget.h:9-11`) |
| `FLASH_EC=1`, `FLASH_EC_BUDGET=1`, `FLASH_EC_MARGIN_MB=256`, `FLASH_OOM_RESERVE_MB=64`, `FLASH_PIN_VRAM_MB_PER_GB=2`, `FLASH_PIN_THP=0` | sí | igual | cache de expertos y márgenes de fijado en host: knobs del plan de memoria, no del reparto de capas |
| `QE_DECODE_COMM=auto`, `FLASH_COMM=auto`, `QE_COMM_CACHE=refresh` | sí | igual | con 15 parejas de anchos distintos decide la sonda por pareja push/pull/CE/host (`comm.cuh:73-90`) |
| `--max-ctx`, `--mtp-k`, `--vision` | `262144`, `3`, `1` | igual | 262 144 es el contexto nativo de Flash-Next; por encima solo con YaRN + pool en host (`flash_capi.cpp:4656-4660`) |
| `--vision-device` | `cuda:3` | `cuda:1` | el default del server es el último ordinal (`server/app.py:1526`); con `QE_DEVICES=3,5,0,1,2,4` el ordinal 1 es la GPU física 5 (x16) y no es el rank 0 |
| `--split` (nuevo) | — | `1.27,1.27,1.27,1,1,1` | pesos de grupos expertos por rango: `--split` → `qe_create(split_s)` → `flash_capi.cpp:4804-4811` → `make_plan` (`flash.cu:842-855`); ver "Reparto de expertos" |
| `FLASH_MTP_CONF=0` (solo brazo paridad) | n/a (pp lo apaga) | opt-in | en `pp` está apagado y en `tp` encendido por defecto: cambia la anchura de draft de 3 a 3..5 (`docs/advanced.md:170`) |
| `FLASH_DYN_KVRAM=0`, `FLASH_DYN_SLOTS=0` (solo brazo paridad) | n/a (pp los apaga) | opt-in | con KV en RAM y en TP, una conversación ociosa devuelve la memoria de su asiento al cache de expertos (`docs/advanced.md:157-158`) |

### Qué cambia el reparto al medir

- Pool KV en host, por tarjeta: TP6 = 13 × 1 040 / 6 = **2 253 B/posición** → 2.36 GB con 1 048 576 tokens.
  Hoy, con `FLASH_KV_PP`, el clamp al peor etapa (`worst-nq = 7`) cobra 7 × 1 040 / 3 = 2 427 B/posición →
  2.55 GB en el stage 1 y 2.18 GB en el 0 (log por rango: "nq_pool 7 (2427 B/pos, worst-nq clamp)"). El total de
  máquina es el mismo 14.2 GB; en TP6 desaparece el +25 % que pagan las etapas ligeras (`flash.cu:3228-3239`).
- Periodo de KV: 1536/512 → 3072/512 (`flash.cu:884-886`); para 262 144 posiciones cada rango guarda 86 periodos
  (44 032 filas) en vez de 171 (87 552).
- VRAM del modo KV en RAM: claves del indexador ≈ 145 MB por tarjeta (hoy 134 / 157) y cache de bloques
  ≈ 596 MB (hoy 409 / 477): `kvs_P_ = min(srows_/4, FLASH_KV_CACHE_BLOCKS=16384)` sale 11 008 en TP6 y se
  multiplica por 4 filas × 13 capas × 1 040 B (`flash.cu:3250-3252`). Palanca si aprieta: `FLASH_KV_CACHE_BLOCKS`.
- Reparto de expertos: por rango 48×512×5/6 = 20 480 grupos = **20.45 GB**, los mismos bytes que hoy
  (24 capas × 512 × 5/3). Lo que cambia es la capacidad de pagar la parte no residente: 6.6 GB/s en una x8
  frente a 13 GB/s entre x16. Con `--split 1.27,1.27,1.27,1,1,1` las x8 se quedan con ~18.2 GB (cabe residente:
  hoy 24.0 GB en tarjeta con 0.32 GiB libres, línea `[layout]`) y las x16 con ~23.1 GB. Probar también
  `1,1,1,1,1,1` y `1.15,1.15,1.15,1,1,1`.
- `lm_head`: partido por vocabulario entre **todos** los rangos, 248 320/6 ≈ 41 386 filas por tarjeta
  (`flash.cu:881-883`); hoy /3. `MTP`: se carga en cada rango cuyo plan es "last", y en TP los 6 planes cubren
  `[0, LAYERS)` → los 6 rangos cargan el bloque (`flash.cu:1924`, `flash.h:360`). La parte densa se replica;
  [inferencia] sus grupos expertos se reparten por rango con el mismo plano que el tronco (el plano es por
  `(experto, grupo)`, no por capa). Neto: ~+0.1 GB denso + 1/6 de los expertos MTP en las tres tarjetas que hoy
  no llevan MTP.

## Orden de `QE_DEVICES` con enlaces mixtos

Hecho: los collectives TP de este motor son **todo-a-todo por pareja dirigida, no un anillo**. La máscara
`Comm::pullm` es por pareja dirigida (`comm.cuh:75-80`) y hay una fila de buffers por pareja
(`pll`/`pag`/`prs`/`pxn`/`xfl`…, `comm.cuh:16-70`). Con 6 rangos hablan las 15 parejas, así que **ningún orden
cambia qué enlaces se usan**: cada tarjeta emite y recibe 5 cargas por paso por su propio enlace, y ese enlace es
el que manda. Medido en el arranque del servicio de producción (sonda `[comm]` en `docker logs`, solo lectura):
13.0 GB/s entre x16 y x16, 6.6 GB/s cuando interviene una x8 (el ancho de enlace manda; sysfs: físicas 0,3,5 = x16,
1,2,4 = x8, todas Gen3, `numa_node = -1`).

Lo que sí se puede igualar es cuánto trabajo cae en cada tarjeta. `QE_DEVICES=3,5,0,1,2,4`:

- rangos 0,1,2 = físicas 3,5,0 (x16): la parte buena del reparto queda a la izquierda en `--split` y las tres
  tarjetas que pueden absorber expertos de más son las tres primeras;
- rank 0 (física 3, x16): trabajo de host, logs y sondas de arranque;
- `--vision-device cuda:1` = física 5 (x16): los kernels del ViT se solapan con los collectives de su tarjeta
  (`qe_drv_gate`, `server/engine.py:266-276`) y ahí una x16 paga menos la espera; además no es el rank 0.

Alternativa documentada: `3,4,5,2,0,1` (intercalado x16/x8, el de producción). Con todo-a-todo no cambia el tiempo
del collective — cada tarjeta sigue pagando su propio enlace—, solo reparte la mezcla de anchos por rango, que es
lo que interesa si se implementa un collective jerárquico (reducción dentro del grupo x16 y luego entre grupos) o
si el peso del reparto llegara a mirar la vecindad.

## Riesgos

1. **262 144 en etapa única con el pool justo.** El pool es 4 × 262 144, el suelo "asientos × ventana"; la
   admisión es el mínimo entre rangos de los periodos libres (`flash_capi.cpp:831,5596`) y por encima del pool el
   motor recorta contexto o rechaza (`flash_capi.cpp:5968`). En TP6 ninguna tarjeta guarda las 13 capas enteras,
   pero todas dependen del mismo `cap_tok` (`flash.cu:3241-3247`): un pico de VRAM que baje residentes en una x8
   aprieta a las seis a la vez, sin la isolación por etapas que da hoy PP2xTP3.
2. **Sin clamp por etapa.** Ventaja (no se paga el +25 % de las etapas ligeras) y riesgo (no hay etapas: el
   dimensionado es único para las 6).
3. **VRAM al límite.** Hoy 24.0 GB por tarjeta con 0.32-0.34 GiB libres. TP6 añade MTP replicada en 3 tarjetas y
   ~120-190 MB de cache de bloques; el motor cede grupos fríos a host (`FLASH_VRAM_LOW_MB`, línea
   "VRAM pressure"), es decir, más PCIe justo donde el enlace es x8. Vigilar `[layout]` por rango.
4. **12 de las 15 parejas a 6.6 GB/s.** El collective termina cuando termina la x8 más cargada; `--split` es la
   palanca. Si la sonda manda muchas parejas a host-staged, el paso de decode paga además el rebote por RAM.
5. **Comparaciones sucias por defecto del modo TP**: `FLASH_MTP_CONF` y las ranuras dinámicas con KV en RAM se
   encienden solos (`docs/advanced.md:157-158,170`). Sin el brazo de paridad, una ganancia puede ser de k
   adaptativo, no de TP6.
6. **Estimaciones del plan de host extrapoladas.** `qfn_expert_host_est` está ajustado a arranques de 2 y 3
   tarjetas (`host_budget.h:105-112`); con 6 usa `10.44 GB / tarjetas` para lo no-experto. Confirmar en la
   ventana contra la línea "host RAM plan" y los GB host-backed por rango.
7. **Sin imagen no hay TP6**: hay que portar el ensanche TP5→TP6 y compilar. El preflight no puede comprobar que
   la etiqueta sea un build TP6 (lo diría el arranque del motor: "TP runs on 2 to 4 GPUs").

## Plan de bench para la ventana (aquí no se ejecuta nada)

Arnés del rig: `/home/cristian/club3090-quality/scripts/{quality-test.sh,concurrency-probe.sh,p2p-validate.sh}` y
`/home/cristian/club3090-runtime/run.sh`; mismas escenas y sampling del modelo; n = 3 por brazo, orden alternado
para el calentamiento.

| brazo | config | para qué |
|---|---|---|
| A | control producción PP2xTP3 (imagen actual) | referencia del día: 212.45 narrative / 288.64 code (n = 3) |
| B | TP6 paridad: `--split 1,1,1,1,1,1`, `FLASH_MTP_CONF=0`, `FLASH_DYN_KVRAM=0`, `FLASH_DYN_SLOTS=0` | efecto puro del modo paralelo sobre 212.45 / 288.64 |
| C | TP6 realista: valores del lanzador (`--split 1.27…`, MTP conf y ranuras dinámicas encendidas) | lo que se serviría si gana |
| D | TP6 `--split 1.15,1.15,1.15,1,1,1` | barrido del pesaje x16/x8 |
| E | TP6 con `QE_DECODE_COMM=host` | si el peaje de co-ejecución P2P en las x8 se nota en decode |
| F (opcional, sin build) | TP5 puro (5 tarjetas) sobre la imagen de producción | cuánto da el TP ancho sin esperar el build TP6 |

Qué mirar en cada brazo, en el arranque y sirviendo:

- **TTFT** con prompt largo (32 K y 262 K, caché activado y desactivado): aquí es donde PP gana hoy (micro-lotes
  en tubería, `docs/hardware.md:128`) y donde TP6 puede perder; es el criterio que puede tumbar el cambio.
- tok/s de decode con 1 conversación y con 4 simultáneas (arnés + `concurrency-probe.sh`).
- **acceptance de MTP** (borradores aceptados por paso, de las estadísticas del motor,
  `server/engine_stats.py`): con `FLASH_MTP_CONF=0` debe ser comparable al control.
- **VRAM por tarjeta**: `nvidia-smi --query-gpu=index,memory.used,memory.free` y las líneas `[layout]` /
  "VRAM pressure" (libres por tarjeta, grupos residentes, GB host-backed por rango).
- **RAM de host**: línea "host RAM plan" (fijado al arrancar, expertos en host, pool) y `MemAvailable` durante el
  run; referencia de producción: fijado 77.8 GB, libres sobre margen 210.2 GB, n-gram 51.8, pool 14.2, expertos
  11.8. Esperar en TP6 expertos más altos (≈ 20-30 GB) y pool igual.
- **enlaces**: tabla `[comm]` por pareja (esperado ~13 GB/s x16-x16, ~6.6 GB/s con x8) y el `tax`; si el motor
  elige host-staged o copy-engine en muchas parejas, apuntarlo con la config exacta.
- arranque: tiempo de carga (122.7 GB de expertos INT8) y rechazos de peer access; la ventana entera es con el
  servicio de producción parado (el contenedor `:8000` ejecuta a este bot).

Criterio: TP6 sustituye a PP2xTP3 solo si el brazo B iguala o supera 212.45 / 288.64 y el TTFT de 262 K no empeora
más de lo que el owner acepte; si el decode gana y el TTFT pierde, la decisión es por mezcla de carga (narrativa
larga frente a agente corto), no por el promedio.

Rollback: `~/bin/launch-qfn-int8-pp2tp3.sh launch`. Esta receta no para ni arranca el servicio: la parada de
producción la hace el owner en la ventana.

## Lo que queda para la ventana

1. Decidir la base del build TP6: `HEAD` de esta línea (puerto del parche TP5→TP6 encima) o `qe-pptp-img` (donde
   TP5 ya está, pero le faltan los 82 commits recientes de visión/INT8 de esta línea).
2. Portar los fixtures TP5→TP6 y compilar imagen con contexto LF completo; fijar `image` / `expected_id` /
   `revision` en el lanzador (hoy `PLACEHOLDER`, y el preflight se niega a lanzar con ellos).
3. Ventana con la producción parada: lanzamiento, brazos A-F, y vuelta a PP2xTP3.
