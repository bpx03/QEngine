# Qwen3.8-Flash-Next INT8 en TP6 puro (una etapa, 6 GPU, sin pipeline) — receta

Rama `cristianflorett/qwen-int8-tp6`. Arranque: `d79c1f332c0c97cd58638fd99b83f583ce36be06` (HEAD de
`vision/pptp-int8-v2` al abrir la rama). Nada ejecutado en el rig: solo lecturas (`docker logs`, `docker inspect`,
sysfs, ficheros del modelo). El arnés ni se arranca.

Lanzador: `tools/launch-qfn-int8-tp6.sh` (preflight de solo lectura por defecto; `launch` pide la frase `TP6`).

## Base de la rama (por qué esta línea y no `main`)

- `main` (`dd6b8b0`) es ancestro de esta línea: `git rev-list --left-right --count main...HEAD` = `0 92`. Salir de
  `main` no habría añadido nada y habría dejado fuera el cargador del checkpoint INT8-V2 (`main` no menciona
  `qfn-int8-manifest` en `src/`/`server/`), las correcciones de visión INT8 y el propio
  `tools/launch-qfn-int8-pp2tp3.sh` del que sale este (`main` tiene 11 ficheros en `tools/` y no está entre ellos).
- La imagen de producción (`qengine:vision-pp2tp3-5f053bd-lf`, ID `sha256:bc5d32…1309a`) lleva la revisión
  `5f053bd`, que **no está** en `main` ni en `HEAD`: vive en la rama `qe-pptp-img` (50 commits propios desde
  `dd6b8b0`; esta línea tiene 92 propios). Consecuencia importante: `HEAD` tiene `kMaxTp = 4`
  (`src/flash/flash.h:346`) mientras que la imagen en producción ya venía con el ancho a 5 rangos
  (`kMaxTp = kCommMaxRanks = 5`, `src/kernels/comm.cuh:15` en `5f053bd`). Esta línea no llevó nunca ese ensanche:
  `git log -S "kMaxTp = " -- src/flash/flash.h` en `HEAD` solo devuelve `c3f8ca7` (la línea de main), y el snapshot
  de conformidade sobre main 2.4.0 (`8de6d46`, ancestro de `HEAD`) lo trajo así.

## Veredicto del motor: TP6 puro necesita build nuevo

La ruta sin pipeline es `FLASH_PAR=tp` (`src/flash/pp_plan.h:38-47`, la fila `tp` en 40; `docs/hardware.md:127`:
"every layer split over the cards"). Las otras formas de "una sola etapa" no existen:

| intento | resultado en el código |
|---|---|
| `FLASH_PAR=tp` con 6 tarjetas | rechazado: `tp_max = kMaxTp = 4` (`flash_capi.cpp:4608-4617`; el mensaje sale de `4615`: `qflash: 2 to 4 GPUs required (6 given)`); `make_plan` lanza con >4 rangos (`flash.cu:826-829`) |
| `FLASH_PAR=pptp FLASH_PP_MAP=0,1,2,3,4,5` | rechazado dos veces: 1 sola etapa < 2 etapas (`pp_plan.h:312`) y etapa de 6 > `kMaxGroupTp = 3` (`pp_plan.h:280,317`) |
| `FLASH_PAR=pptp FLASH_PP_TP=6` | mismo rechazo (los grupos salen del tamaño de `FLASH_PP_TP`) |

Las dos puertas de `FLASH_KV=ram` son **solo con `auto`**, y ninguna habla de "5 o más": `flash_capi.cpp:4631-4636`
se cumple con `e->ng == kMaxTp`, o sea **exactamente 4 tarjetas** (y con `!forced`), cuando el driver ya descarta el
peer access; `flash_capi.cpp:5230-5238` actúa después del pick, también bajo `!forced`, cuando el pick sale `pp` con
más de 3 tarjetas y el peer access no está verificado. Con `FLASH_PAR=tp` forzado no aplica ninguna de las dos: lo
que para el intento de 6 rangos es la comprobación de rango de arriba (`4608-4617`). Y bajo `auto`, con más de
4 tarjetas `par` se va a `pp` sin más (`flash_capi.cpp:4607`).

Límites estructurales que hay que tocar (todos con precedente de 5 rangos): los arrays por rango de `Comm` —
`pll` (35), `pag` (40), `prs1`/`prs2` (43-44), `pflags` (48), `pxn`/`pxq`/`pxsc` (51-53), `cfl` (58), `dev` y
`pstage` (59-60), `xfl`/`xcnt` (71-72), `xsw` (75), `hrs`/`hag` (76-77), `lbusy` (86), todos en
`src/kernels/comm.cuh` —, la máscara de parejas dirigida `pullm` (`comm.cuh:67`, decodificada con el paso literal
`4 · reader + owner` en `comm.cu:2029`), la puerta `c.ngpu <= 4` de la ruta de pull (`comm.cu:2163`) y el
`__shared__ unsigned keys[kMaxTp * IDX_TOPB]` del select de índices (`src/flash/flash_kernels.cuh:3112-3118`).

### Receta del cambio (no ejecutada aquí)

Precedente exacto: `8660953` "Add five-rank tensor-parallel support (TP5) and fixtures" y `574b59d` "tp5: exercise
the HC pull all-reduce, run the planning rules in ctest, skip honestly", los dos en `qe-pptp-img` (verificado con
`git merge-base --is-ancestor`: son ancestros de `qe-pptp-img` y no de `HEAD`; `7d8bc7c` y `71ab914` repiten esos
títulos en otra línea y **no** son ancestros de `qe-pptp-img`). El parche de 5 rangos: 14 ficheros,
795 inserciones y 281 borrados, con `tests/flash_tp5_unit.cu` de 460 líneas (`CMakeLists.txt`, `server/run.sh`,
`flash.cu`, `flash.h`, `flash_batch.cuh`, `flash_capi.cpp`, `flash_kernels.cuh`, `flash_main.cpp`, `flash_pfq.cuh`,
`pp_plan.h`, `comm.cu`, `comm.cuh`, `comm_probe.cuh`).

1. `kMaxTp` = 6 en `flash.h:346` (o `kCommMaxRanks = 6` en `comm.cuh:15` y `kMaxTp = kCommMaxRanks`, como en la
   imagen de producción) + `static_assert` de `Comm::dev` (`flash.h:347`).
2. Los arrays por rango de `Comm` a 6 (lista arriba, `comm.cuh:35-86`), incluido `pstage`, que es donde el
   all-reduce de pull deja las filas propias antes de que las lean los demás.
3. `pullm`: con 6 rangos hay **30 parejas dirigidas** (lector ≠ dueño, 6·5). El ensanche a 64 bits no lo obliga la
   aritmética, lo obliga conservar las posiciones de bits heredadas: el índice que respeta el bloque antiguo ocupa
   los bits 0..15 para las 12 parejas entre rangos 0..3 y necesita 18 slots más para las parejas que tocan al 4 o al
   5 → **34 bits**, y ahí `unsigned` no llega; un índice **denso** sobre las 30 parejas reales (30 bits) sí cabría en
   32. Lo que sí es obligatorio es cambiar el índice: en `HEAD` la posición es el desplazamiento literal
   `4 · reader + owner` (`comm.cuh:67`, `pull_pair` en `comm.cu:2029`), que con 6 rangos **choca** (la pareja (0,4)
   cae en el bit 4, que ya es de la (1,0)) y `pull_pair` devolvería el bit del vecino: la pareja se leería mal sin
   ningún aviso. La línea TP5 ya lo resolvió con una función de índice `comm_pair_bit` (en `8660953`,
   `comm.cuh:19-24`: 0..15 heredadas para rangos 0..3, 16..19 para el lector < 4 con dueño 4, 20..23 al revés, 24
   para (4,4)); con 6 hay que generalizar el índice (denso o heredado + 18) y, si se elige heredado, ensanchar el
   tipo a `unsigned long long` en todos los sitios que lo tocan: la declaración (`comm.cuh:67`), `pull_pair`
   (`comm.cu:2029`), la copia que viaja en el `Xchg` del prefill (`pm` y sus `acks[4]`,
   `flash_kernels.cuh:2050-2052`), y donde se compone, incluido el override de prueba `QE_COMM_PULLM` hoy
   convertido a `unsigned` (`comm_probe.cuh:1065-1066`).
4. `comm.cu:2163`: `bool stg = c.pullm != 0 && c.ngpu <= 4;`. Con 6 rangos la ruta de pull del all-reduce HC se
   apaga ella sola y se vuelve a la de push sin avisar; hay que subir ese tope a 6 y mirar smem/registros del
   kernel de pull (`allreduce_hc_pull_kernel`, `comm.cu:2030+`), que indexa por rango.
5. `make_plan` (`flash.cu:826-890`): los cabezales parten — `NQ = 24` y `LNV = 48` son divisibles por 6
   (`flash.h:101-102`): 4 cabezales q y 8 value por rango. `LNK = 16` cabezales key no parten exactos (8 value
   heads por rango sobre 3 value por key) → cabezales key compartidos en las fronteras, como hoy con 3 rangos
   (`flash.cu:874-879`, la rama Flash-Next; `866-872` es la de `QE_Q35`); revisar los `static_assert` de reparto.
6. smem del select de índices: `kMaxTp · IDX_TOPB · 4 B` pasa de 8 KB a 12 KB por bloque (`IDX_TOPB = 512`,
   `flash.h:120`): comprobar el presupuesto de smem de esos kernels.
7. Reparto de KV por posición: `period = 512 · ngpu = 3072`, `own = 512` (`flash.cu:884-886`) — sale solo.
8. Llevar los fixtures TP5 a TP6 (tabla de planes, HC pull all-reduce, reglas de planificación en ctest) y
   `CMakeLists.txt`, que es donde `8660953` registró la prueba.
9. Imagen: build completo, `git -c core.autocrlf=false archive` del árbol **entero** (el overlay de
   `tools/qfn-pp2tp3-lf-context.py` solo exporta `Dockerfile` + `server`; aquí cambia `src/`, y un CR en un `.cu`
   rompe el build) → `docker build --build-arg CUDA_ARCHS=86 --build-arg REVISION=$(git rev-parse HEAD)`.
   Luego fijar `image` / `expected_id` / `revision` en `tools/launch-qfn-int8-tp6.sh` (están en `PLACEHOLDER`).

Alternativa **sin build nuevo** para la misma ventana: TP5 puro (5 tarjetas) sobre la imagen de producción, que ya
admite `FLASH_PAR=tp` de 2 a 5 rangos — queda una tarjeta fuera, pero mide el salto de 2×TP3 a TP ancho sin
tocar imagen.

### Ejecutado en esta rama (delta real, 2026-12-17)

Linaje sobre `f0afcf0` (sin push, sin PR): `5609236` port TP5 (cherry-pick de `8660953` resuelto contra los 82
commits de drift de esta línea), `3a97e96` port `574b59d` (`make_plan`/`plan_groups` a `plan.cu`, reglas de
planificación en ctest, fixture HC pull, skip 77), `222e245` índice de parejas de 6 rangos y máscara de 64 bits,
`8c04245` puertas de plan/motor a 6, `41d3523` reglas TP6 en los checks, `1ad7052` exclusión de los fixtures GPU del
stage de test, y el cabezal del launcher actualizado. Delta total contra `f0afcf0`: 19 ficheros, +1040 −434.

Cómo quedó cada punto de la receta (citas repostadas sobre el árbol ejecutado):

1. `kCommMaxRanks = 6` en `src/kernels/comm.cuh:15` y `kMaxTp = kCommMaxRanks` en `src/flash/flash.h:346` (el
   `static_assert` de `Comm::dev` sigue debajo, `flash.h:347`). Los arrays por rango de `Comm` dimensión
   `kCommMaxRanks` — eran `[5]` tras el port TP5 y `[4]` en la base; ninguno quedó fijo.
2. Verificación de rangos: los `pv[kCommMaxRanks]` del all-reduce HC (`comm.cu:2061,2103`) son registros por hilo,
   escalan solos con el `#pragma unroll` acotado por `g < c.ngpu`.
3. `comm_pair_bit` generalizado en `comm.cuh:19-24`: 0..15 heredadas para rangos 0..3 (una máscara legítima de
   4 rangos sigue comparando igual — regla de no cambiar la producción), 16..23 lector < 4 con dueño 4/5,
   24..31 al revés, 32..35 las parejas entre 4 y 5 incluidas las propias. Span 0..35 → `pullm` es
   `unsigned long long` (`comm.cuh:79`), `pull_pair` (`comm.cu:2030`), `RowAg::pm`
   (`flash_kernels.cuh:2040`) y `ag_pull` (`flash_kernels.cuh:2049`), el `pm` de la sonda (`comm_probe.cuh:813`,
   el `1ull <<` en 833) y el override `QE_COMM_PULLM`, que pasó de `strtoul` a `strtoull` (`comm_probe.cuh:1065`).
   Nota TP5→TP6: las posiciones del rango 4 cambiaron respecto a `8660953` (allí 16..24); nada las persiste —
   se construyen y consumen con la misma función en el mismo build — y el fixture las calcula con `comm_pair_bit`.
4. La puerta de pull es `c.ngpu <= kCommMaxRanks` (`comm.cu:2164`), o sea 6; el tope de `flat` (2058) también.
5. `make_plan` vive en `src/flash/plan.cu:8-65` (movido por `3a97e96`, el mismo TU que linkea el ctest CPU):
   acepta 2..6 (`plan.cu:11-12`); los `static_assert` de reparto no cambiaron (`plan.cu:13-17`) — 24 q y 48 value
   parten exactos con 6 (4 y 8 por rango, `flash.h:372-380`), los 16 key comparten fronteras como con 3 rangos
   (`k_begin`/`k_end` por valor de los rangos value, `flash.h:381-382`). El reparto de expertos sale 428/428/428/
   427/427/427 con pesos iguales (verificado por simulación del interleave antes de fijar el assert,
   `tests/tp5_plan_checks.h`).
6. smem del select: `keys[kMaxTp * IDX_TOPB]` en `flash_kernels.cuh:3107` y `:3278`, 10 KiB → 12 KiB por bloque
   (`IDX_TOPB = 512`, `flash.h:120`); el presupuesto del kernel lo valida el build sm_86 (`ptxas` rechazaría
   pasarse).
7. `period = 512 · ngpu`, `own0 = 512 · r` (`plan.cu:60-62`): sale solo, 3072/512.
8. Fixtures: `flash_tp5_unit.cu` acepta `--ranks 2..6` (`tests/flash_tp5_unit.cu:462`); sus guardas de
   observabilidad del último rango se generalizaron de "rank 4" a `n-1`. `tp5_plan_checks.h` cubre n ≤ 6,
   la política auto sigue PP con 5 y con 6, `comm_wanted(6, tp)` construye el comm, el reparto 428/427 y los
   36 bits de parejas en máscara de 64 bits. El stage de test del `Dockerfile` excluye `flash_tp5_unit` además
   de los otros tres (`Dockerfile:127`): enlaza `libcuda` y en el contenedor sin driver ni siquiera arranca;
   el que corre en CPU es `flash_tp5_plan_unit` (`CMakeLists.txt:267-274`).
9. Compuertas del motor: el guard de creación admite 2..6 con `FLASH_PAR=tp` (`flash_capi.cpp:4606-4619`, mensaje
   `"2 to 6"`; el de `5244` también) y `comm_wanted` construye el comm para TP forzado a cualquier nº
   (`pp_plan.h:986-988`). Siguen en 4 a propósito: la selección **automática** de TP (`pp_plan.h:1013`) y los
   exchanges de latencia baja xll (`xll_ranks_ok`, `flash.cu:7063-7068`) — con 6 rangos se usan las rutas de
   exchange probadas; `QllSend`/`PllSend` ya viajan con `xd[kMaxTp]` (`flash_kernels.cuh:1735,4286`) para
   habilitarlos en una pasada futura sin tocar buffers.

Verificación (sin tocar el contenedor de producción ni asignar VRAM): traducción unitaria y build sm_86 en el rig
vía `git -c core.autocrlf=false archive --format=tar HEAD | ssh cristian@192.168.1.133 docker build --target test
-f Dockerfile -` (compila los TU tocados sin GPU; `--target test` además corre ctest y los tests de Python sin
modelo). Resultado del build `1ad7052` en el rig (`/tmp/tp6-build-1ad7052.log`): compilación completa sm_86 +
`flash_tp5_unit` linkeado, **ctest 29/29** (baseline 28 + `flash_tp5_plan_unit`, que es donde viven las reglas TP6
en CPU) y **python CPU tests: 19 of 19 passed**; imagen `qengine:qfn-int8-tp6-1ad7052-lf` etiquetada sin servir.

Ronda 2 (gate bloque 3): `fece5d9` mete `plan.cu` en `flash_run_q35` / `qflash_q35` (sin él, el enlace reventaba
desde que `make_plan` / `plan_groups` salieron de `flash.cu`) y condición el `static_assert` de divisibilidad por
6 a Flash-Next — las dims `QE_Q35` (16 q / 32 value) parten desiguales a propósito en 3 / 5 / 6 rangos por las
ramas genéricas, como en la base (`f0afcf0` tenía el `#ifdef`); `2094c2e` añade `flash_q35_plan_unit`, el mismo
centinela CPU con las dims q35 (particiones 1..6 rangas, [q35-tp3] 5/5/6 fijado, cubrimientos exactos, 7
rechazado), que además fija las dims q35 en ctest —un olvido de `plan.cu` en una target es un fallo de enlace del
build, no de ctest, y eso lo caza el build de imagen, no el centinela—; `9d0187c` deja
constancia del bug del down INT8 en modo ventanas. Re-verificado en el rig desde el tip de ronda 2
(`/tmp/tp6-build-9d0187c.log`): el stage de test compiló y enlazó `flash_q35_plan_unit` (con su `plan.cu`
`-DQE_Q35`), **ctest 30/30** (los 29 de antes + el centinela q35) y **python CPU tests:
19 of 19 passed**. `flash_run_q35` no está en las targets que el `Dockerfile` construye (`T` en `Dockerfile:58`
solo lleva `qengine qflash flash_run qflash_q35`), así que su enlace se verificó aparte, sin GPU y sin servir:
`docker run --rm --entrypoint /bin/bash qengine:qfn-int8-tp6-9d0187c-lf-test -c 'cmake --build build --target
flash_run_q35'` → `[9/9] Linking CXX executable flash_run_q35` (`/tmp` del rig; `qflash_q35` sí enlazó dentro del
build: `Linking CXX shared library libqflash_q35.so`).

### Item 30: port del loader de manifiesto (INT8-V2 traía MTP y tabla por ficheros sueltos)

**Fallo** (lanzamiento del owner con `qengine:qfn-int8-tp6-1ad7052-lf`, ID `sha256:69d77ece…`):
`qengine-qfn-int8-tp6-vision` abortó (134) antes de `/v1/models` con
`cannot open /Proyectos/QEngine/models/Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2/mtp.safetensors`. La base 2.4.0 abre
el MTP por ficheros sueltos — `e->mst.open(model + "/mtp.safetensors")` + `mtp-int4.safetensors`
(`main:src/flash/flash_capi.cpp:2945-2946`, ruta añadida en main desde `2d62792`) —, `SafeTensors::open` lanza
(`src/safetensors.cpp:88`) y en esa ruta no había `catch` → `terminate` → 134. Con el bypass por flag del plan el
arranque llegaba más lejos y moría con SIGSEGV en `Worker::load`.

**Checkpoint real** (rig, solo lectura 2026-12-17): cuerpo `model-00001..00007-of-00007.safetensors` (~130 GB),
MTP `model_mtp.safetensors` (2.67 GB), tabla `ngram_int8.safetensors` (51.8 GB) y
`qfn-int8-manifest.json` (391 KB) con `outputs.mtp = model_mtp.safetensors`, `outputs.ngram =
ngram_int8.safetensors` y 398 + 11 matrices convertidas; `mtp.safetensors` / `mtp-int4.safetensors` no existen.
Experts y MTP del V2 son `weight_packed` I32 offset-binary INT8 (K = ancho·4: el discriminator INT8/INT4 de
`checkpoint.h:532-538`); sin la ruta de manifiesto el motor los expande como nibbles INT4 — el SIGSEGV.

**Referencia canónica**: la revisión construida de la imagen servida, `5f053bdf` (rama `qe-pptp-img`), no el árbol
de la rama antigua (`9db874d` no compila). `src/flash/checkpoint.h` es idéntico entre revisiones (blob `1b843d5`;
solo difieren los bits de modo): lo que faltaba estaba entero en el llamador. Porta `cc22a6b`:

1. `FE` guarda la fachada y `st` / `mst` aliasan sus dos bloques, como en `5f053bdf:394-396`
   (`Checkpoint checkpoint; SafeTensors& st=checkpoint.body; SafeTensors& mst=checkpoint.mtp;`)
   → `flash_capi.cpp:575-580`.
2. El open es el de `5f053bdf:2865` (`e->checkpoint.open(model,true,env_str("FLASH_MTP_FILE")?…:"")`, con el
   comentario 2861-2864: el MTP se abre con el cuerpo porque `FLASH_MTP_K=0` solo apaga el draft y `&e->mst` sigue
   llegando a todo `Worker::load` y a los constructores de pipeline). La coexistencia la decide el llamador por
   presencia de `qfn-int8-manifest.json` con la misma sonda `symlink_status` de `Checkpoint::open`
   (`checkpoint.h:491-501`: un symlink colgado del nombre reservado es rechazo de la ruta de manifiesto, nunca
   caída al scan). Sin manifiesto queda intacta la ruta liberada: escaneo `open_scanned` + los dos ficheros sueltos
   + `open_mtp_ft` — cero deriva para INT4. El `try/catch` del open imprime `qflash: …` y devuelve null en vez de
   abortar (el 134 del lanzamiento).
3. El formato lo manda el manifiesto: la imagen servida pasa `checkpoint.format` al `format_` de cada Worker
   (`5f053bdf`: `flash_capi.cpp:3477/3482/3529`, `Worker::format_` en `flash.h:1269`); aquí la decisión vive en banderas del proceso (`g_int8()` comanda `load_w8p`, los experts WF-1
   y el bloque MTP de `flash.cu:1854-1867`), así que tras `ckpt_format_init` se fuerzan `g_int8()` / `g_grp_bytes`
   desde `Checkpoint::format`: `ckpt_int8` (`src/flash/flash.h:685-688`) sondea el `.weight` I8 del layout g128 de
   Qwen4-35B, que en el V2 no existe (capa 0: `gate_up_proj.weight_packed` I32 [512,1280,640], sin `.weight`).
4. El n-gram sale de `Checkpoint::ngram_tensors()` (`5f053bdf:2870`): en la ruta de manifiesto es el fichero
   registrado (128 `ngram_q8.shard_i`, U8 [2 500 012 × 162]); `bf16` lo rechaza ya `checkpoint.h` y las copias
   q6/q5/q4g32 son ficheros del scan → la decisión con manifiesto es q8 y pedir otra cosa se avisa. Las lecturas de
   los 128 shards (`ht.ngram8`, `ngram8_file` del disk tier, el lo/hi del plan de RAM de host y el pin) usan ese
   `SafeTensors`, y el pin de un solo span se decide con `checkpoint_detail::ngram_span` como en
   `5f053bdf:2968-2971,3094-3097` (sin manifiesto sigue el escaneo de mappings, sin exigencia de contigüidad). El
   `page_out` del issue #6 pasa a cubrir también el mapping de la tabla (`in_use` ya protege el modo disco).

**Verificación sin VRAM** (rig 2026-12-17):

- Driver CPU enlazado contra el checkpoint real (`g++ 13 -std=c++20` + `src/safetensors.cpp`, sin CUDA, en
  `/tmp/qfn-probe` del host, sin tocar docker ni GPU): `PROBE-OK` — manifiesto validado (398 body + 11 MTP,
  cabeceras MTP, n-gram autocontenido), `format=Int8`, la sonda g128 de `ckpt_int8` ausente (el force es
  carga), presentes los siete tensores MTP que lee `Worker::load` (experts, fc, mixer, norms) y `ngram_span` que
  cubre los 128 shards en un fichero: offset 18 792, 51 840 248 832 B, igual a la suma de los shards. La parte del
  loader que copia a W8 / WF-1 es GPU y queda para la ventana.
- Stage de test `cc22a6b` (imagen `qengine:qfn-int8-tp6-cc22a6b-lf-test`, ID `630c1d02…`, contexto LF, sm_86):
  **ctest 30/30** — 100 % passados, 0 fallidos, recuentos re-leídos en contenedor desechable sin GPU (patrón de
  ronda 2; `flash_q35_plan_unit` 30/30 incluido) — y **python CPU tests: 19 of 19 passed** (dicho por el propio
  build, que falla si alguno cae). Los fixtures de etiqueta GPU (`flash_int8_unit`, `flash_tp5_unit`) siguen
  excluidos del stage: enlazan `libcuda` y su ventana es la de las seis tarjetas.
- Launcher: `bash -n` sobre el contenido commiteado (LF, 0 CR) y preflight de solo lectura en el rig con la
  imagen nueva: modelos legibles, ID `sha256:3d2dded9…` y revisión `cc22a6b947…` validadas por las puertas del
  propio lanzador, y parada en el NO-GO legítimo — `puerto 8000 o 9393 ocupado` mientras `qengine-qfn-int8-pp2tp3-vision`
  sirve (la ventana lo libera). Fijado en `abeeb2b`.

## Env TP6, justificado contra el código

| variable | producción (pp2tp3) | TP6 | por qué |
|---|---|---|---|
| `FLASH_PAR` | `pptp` | `tp` | TP puro es el modo sin pipeline (`pp_plan.h:38-47`, la fila `tp` en 40); además es el modo para el que las imágenes no necesitan opt-in |
| `FLASH_PP_MAP` | `0,1,2\|3,4,5` | — | el mapa solo se lee en pptp (`flash_capi.cpp:4596-4603`) |
| `FLASH_KV_PP` | `1` | — | solo se lee en la guarda de pipeline (`flash.cu:3216-3218`); en TP `kv_nq_own` = 13 siempre (`flash.cu:3135`) |
| `QE_PPTP_IMG` | `1` | — | la guarda de imágenes solo salta con modo B y `nstage != nº rangos` (`flash_capi.cpp:6497-6502`, `pp_plan.h:1107-1114`); sin modo B el server no apaga la cap de visión (`server/engine.py:241-245`) |
| `QE_DEVICES` | `3,4,5,2,0,1` | `3,5,0,1,2,4` | ver "Orden de `QE_DEVICES`" |
| `FLASH_KV` | `ram` | `ram` | con el pool en VRAM el contexto de 262 144 y las colas de 4 asientos no caben; en TP el pool en host es el camino soportado (`flash.cu:3216`) |
| `FLASH_KV_RAM_TOKENS` | `1048576` | igual | 13 capas KV × 1 040 B/token = 13 520 B/token de máquina (`flash.h:101-102,109,296-298`, `host_budget.h:70`) → 14.2 GB (log de producción: "1.05M tokens = ~14.2 GB pinned"). Es exactamente `FLASH_MAX_SEQS × max-ctx` = 4 × 262 144, el suelo "asientos × ventana" del plan de RAM (`host_budget.h:21,174`) |
| `FLASH_MAX_SEQS` | `4` | igual | asientos del pool; ver riesgo 1 |
| `FLASH_KV_ARCHIVE_GB`, `FLASH_PREFIX_GB` | `12`, `8` | igual | presupuestos del archivo en host, ajenos al modo paralelo (`flash_capi.cpp:4944-4947`) |
| `FLASH_NGRAM=int8`, `FLASH_NGRAM_PIN=1` | sí | igual | la tabla n-gram es peso del bloque PLE: 51 840 267 624 B, una sola copia en host para todos los rangos (`host_budget.h:9-11`) |
| `FLASH_EC=1`, `FLASH_EC_BUDGET=1`, `FLASH_EC_MARGIN_MB=256`, `FLASH_OOM_RESERVE_MB=64`, `FLASH_PIN_VRAM_MB_PER_GB=2`, `FLASH_PIN_THP=0` | sí | igual | cache de expertos y márgenes de fijado en host: knobs del plan de memoria, no del reparto de capas |
| `QE_DECODE_COMM=auto`, `FLASH_COMM=auto`, `QE_COMM_CACHE=refresh` | sí | igual | con 15 parejas de anchos distintos decide la sonda por pareja: `FLASH_COMM` rige el prefill (`auto\|p2p\|ce\|host`, `comm.cuh:282`; la regla del `auto` es pura en `src/kernels/comm_rule.h`) y `QE_DECODE_COMM` el decode (`advanced.md:637`); en este rig el `auto` ya dejó el prefill en copy-engine y el decode en memoria fijada de host (nota bajo la tabla de brazos) |
| `--max-ctx`, `--mtp-k`, `--vision` | `262144`, `3`, `1` | igual | 262 144 es el contexto nativo de Flash-Next; por encima solo con YaRN, y ese YaRN exige `FLASH_KV=ram` (`flash_capi.cpp:4652-4654` la regla, `4663-4674` la rama que avisa y recorta a 262 144 cuando no hay pool en host, mensaje en `4668-4671`) |
| `--vision-device` | `cuda:3` | `cuda:1` | el default del server es el último ordinal (`server/app.py:1526`); con `QE_DEVICES=3,5,0,1,2,4` el ordinal 1 es la GPU física 5 (x16) y no es el rank 0 |
| `--split` (nuevo) | — | `1.27,1.27,1.27,1,1,1` | pesos de grupos expertos por rango: `--split` → `qe_create(split_s)` → `flash_capi.cpp:4804-4811` → `make_plan` (`flash.cu:842-855`); ver "Reparto de expertos" |
| `FLASH_MTP_CONF=0` (solo brazo paridad) | n/a (pp lo apaga) | opt-in | en `pp` está apagado y en `tp` encendido por defecto: cambia la anchura de draft de 3 a 3..5 (`docs/advanced.md:170`) |
| `FLASH_DYN_KVRAM=0`, `FLASH_DYN_SLOTS=0` (solo brazo paridad) | n/a (pp los apaga) | opt-in | ranuras dinámicas: en TP una conversación ociosa cede su memoria al cache de expertos y, con KV en RAM, también la devuelve; la fila de `FLASH_DYN_SLOTS` dice "Not in `FLASH_PAR=pp` / `pptp`" (`docs/advanced.md:151`) y `FLASH_DYN_KVRAM` añade el extra con KV en host (`docs/advanced.md:157`) |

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
`Comm::pullm` es por pareja dirigida (`comm.cuh:67`, índice `4 · reader + owner` en `comm.cu:2029`) y hay una fila
de buffers por pareja (`pll`/`pag`/`prs1`/`prs2`/`pxn`/`pstage` en `comm.cuh:35-60`, `xfl`/`hrs`/`hag` en
`comm.cuh:71-77`). Con 6 rangos hablan las 15 parejas, así que **ningún orden
cambia qué enlaces se usan**: cada tarjeta emite y recibe 5 cargas por paso por su propio enlace, y ese enlace es
el que manda. Medido en el arranque del servicio de producción (sonda `[comm]` en `docker logs`, solo lectura):
13.0 GB/s entre x16 y x16, 6.6 GB/s cuando interviene una x8 (el ancho de enlace manda; sysfs: físicas 0,3,5 = x16,
1,2,4 = x8, todas Gen3, `numa_node = -1`). El argumento no depende del transporte: lo que se sirve hoy son copias de
copy-engine en el prefill y rebenque por host en el decode (ver "Brazos"), y ambos suben y bajan por los mismos
enlaces — en la sonda, la peor pareja daba P2P 7, CE 7 y host 4 GB/s (en la otra etapa del mismo arranque, host 3;
el veredicto copy-engine no cambia).

Lo que sí se puede igualar es cuánto trabajo cae en cada tarjeta. `QE_DEVICES=3,5,0,1,2,4`:

- rangos 0,1,2 = físicas 3,5,0 (x16): la parte buena del reparto queda a la izquierda en `--split` y las tres
  tarjetas que pueden absorber expertos de más son las tres primeras;
- rank 0 (física 3, x16): trabajo de host, logs y sondas de arranque;
- `--vision-device cuda:1` = física 5 (x16): los kernels del ViT se solapan con los collectives de su tarjeta
  (`qe_drv_gate`, `server/engine.py:260-272`) y ahí una x16 paga menos la espera; además no es el rank 0.

Alternativa documentada: `3,4,5,2,0,1` (intercalado x16/x8, el de producción). Con todo-a-todo no cambia el tiempo
del collective — cada tarjeta sigue pagando su propio enlace—, solo reparte la mezcla de anchos por rango, que es
lo que interesa si se implementa un collective jerárquico (reducción dentro del grupo x16 y luego entre grupos) o
si el peso del reparto llegara a mirar la vecindad.

## Riesgos

1. **262 144 en etapa única con el pool justo.** El pool es 4 × 262 144, el suelo "asientos × ventana"; la
   admisión es el mínimo entre rangos de los periodos de KV disponibles (`flash_capi.cpp:1144` en `refresh_np`,
   y el mismo mínimo en el helper del pool admitible, `flash_capi.cpp:9222`) y por encima del pool el
   motor recorta contexto o rechaza (`flash_capi.cpp:5968`). En TP6 ninguna tarjeta guarda las 13 capas enteras,
   pero todas dependen del mismo `cap_tok` (`flash.cu:3241-3247`): un pico de VRAM que baje residentes en una x8
   aprieta a las seis a la vez, sin el aislamiento por etapas que da hoy PP2xTP3.
2. **Sin clamp por etapa.** Ventaja (no se paga el +25 % de las etapas ligeras) y riesgo (no hay etapas: el
   dimensionado es único para las 6).
3. **VRAM al límite.** Hoy 24.0 GB por tarjeta con 0.32-0.34 GiB libres. TP6 añade MTP replicada en 3 tarjetas y
   ~120-190 MB de cache de bloques; el motor cede grupos fríos a host (`FLASH_VRAM_LOW_MB`, línea
   "VRAM pressure"), es decir, más PCIe justo donde el enlace es x8. Vigilar `[layout]` por rango.
4. **12 de las 15 parejas a 6.6 GB/s.** El collective termina cuando termina la x8 más cargada; `--split` es la
   palanca. Y en este rig las dos rutas pesadas ya están fuera de P2P (prefill por copy-engine, decode por memoria
   fijada de host, ver la nota bajo la tabla de brazos): el techo que sujeta el paso es el ancho CE/host por esos
   mismos enlaces x8, no el P2P.
5. **Comparaciones sucias por defecto del modo TP**: `FLASH_MTP_CONF` (`docs/advanced.md:170`) y las ranuras
   dinámicas (`docs/advanced.md:151`, y su variante con KV en RAM en `docs/advanced.md:157`) se encienden solos en
   `tp` y están apagadas en `pp` / `pptp`. Sin el brazo de paridad, una ganancia puede ser de k adaptativo, no de
   TP6.
6. **Estimaciones del plan de host extrapoladas.** `qfn_expert_host_est` está ajustado a arranques de 2 y 3
   tarjetas (`host_budget.h:105-112`); con 6 usa `10.44 GB / tarjetas` para lo no-experto. Confirmar en la
   ventana contra la línea "host RAM plan" y los GB host-backed por rango.
7. **Sin imagen no hay TP6**: hay que portar el ensanche TP5→TP6 y compilar. El preflight no puede comprobar que
   la etiqueta sea un build TP6; lo diría el arranque del motor con el mensaje verbatim
   `qflash: 2 to 4 GPUs required (6 given)` (`flash_capi.cpp:4615`).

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
| E | TP6 con `FLASH_COMM=host` | prefills por memoria de host fijada en vez de copy-engine: uno de los dos únicos deltas de transporte que quedan (el otro es E2), porque el `auto` ya sacó el prefill de P2P y lo puso en CE (ver nota) |
| E2 | TP6 con `FLASH_COMM=p2p` | cuánto cuesta el peaje: devuelve el prefill a los SM sobre los enlaces taxados pese al `tax` severo; si no pierde, el `auto` deja rendimiento en la mesa y habría que mirar `QE_COMM_TAX_SEVERE` (`comm_probe.cuh:882`) |
| F (opcional, sin build) | TP5 puro (5 tarjetas) sobre la imagen de producción | cuánto da el TP ancho sin esperar el build TP6 |

Qué eligió el `auto` en este rig, verbatim del log del contenedor de producción (solo `docker logs`, nada tocado):

```
[comm] prefill transfers: copy engine (FLASH_COMM=auto, auto: P2P tax 68.80 (median of 4 runs, 68.30-70.66; cap
      1.30, 1 NUMA node cap 1.90 on a narrow link, severe 3.00, 1 NUMA node, narrowest link x8 = narrow),
      CE tax 1.08, P2P 7 CE 7 host 4 GB/s: -> copy engine (P2P tax severe (any NUMA layout)))
[comm] decode collectives (all-reduce, all-gather, attention exchanges): pinned host memory (QE_DECODE_COMM=auto,
      the prefill rule leaves P2P: P2P tax severe (any NUMA layout))
```

**Las dos rutas pesadas ya están fuera de P2P.** El `tax` de 68,80 (en otro arranque, 62,85) pasa del umbral
`severe` = 3.00 (`QE_COMM_TAX_SEVERE`, `comm_probe.cuh:882`), la regla lo cierra en `comm_rule.h:37` ("P2P tax severe
(any NUMA layout)": salir de P2P sea cual sea el layout NUMA) y el destino lo elige `comm_probe.cuh:890`:
copy-engine si su ancho es ≥ 0.8× el de host-staged (aquí 7 vs 4 GB/s, sí); el aviso es `comm_probe.cuh:1073`. El
decode hereda ese veredicto (`comm_select_decode`, `comm_probe.cuh:340-419`; el "the prefill rule leaves P2P" del log
es la `why` de `comm_decode_rule`, `comm_rule.h:95-99`) y acaba en memoria fijada de host. Consecuencia para los
brazos: `FLASH_COMM=ce` y `QE_DECODE_COMM=host` **no miden nada** (es exactamente lo que hace el `auto` hoy), y los
deltas que sí miden algo son `FLASH_COMM=host` (E) y `FLASH_COMM=p2p` (E2; un modo forzado se queda además con el
transporte que el chequeo de datos marque corrupto, con aviso en `comm_probe.cuh:940-942`). Valores: `FLASH_COMM` /
`QE_COMM` = `auto | p2p | ce | host` (`comm.cuh:282`); `QE_DECODE_COMM` = `auto | remeasure | p2p | host`
(`comm_probe.cuh:346-348`, documentado en `docs/advanced.md:637`).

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
- **enlaces**: tabla `[comm]` por pareja (esperado ~13 GB/s x16-x16, ~6.6 GB/s con x8) y el `tax`; hoy el `auto` ya
  dejó el prefill en copy-engine y el decode en memoria de host, así que los únicos deltas de transporte son los
  brazos E (prefill por host en vez de CE) y E2 (volver a P2P para valorar cuánto cuesta el peaje que rechazó el
  `auto`). Apuntar la config exacta con la que se mide cada brazo.
- arranque: tiempo de carga (122.7 GB de expertos INT8) y rechazos de peer access; la ventana entera es con el
  servicio de producción parado (el contenedor `:8000` ejecuta a este bot).

Criterio: TP6 sustituye a PP2xTP3 solo si el brazo B iguala o supera 212.45 / 288.64 y el TTFT de 262 K no empeora
más de lo que el owner acepte; si el decode gana y el TTFT pierde, la decisión es por mezcla de carga (narrativa
larga frente a agente corto), no por el promedio.

Rollback: `~/bin/launch-qfn-int8-pp2tp3.sh launch`. Esta receta no para ni arranca el servicio: la parada de
producción la hace el owner en la ventana.

## Lo que queda para la ventana

1. ~~Decidir la base~~ — decidido y hecho: `HEAD` de esta línea con el port TP5→TP6 encima (linaje arriba).
2. Fijar `image` / `expected_id` / `revision` en el lanzador: **hecho de nuevo** — tras el port del loader de
   manifiesto (`cc22a6b`) la imagen verificada es `qengine:qfn-int8-tp6-cc22a6b-lf` (ID `sha256:3d2dded9…`,
   revisión `cc22a6b947…`, `--target runtime` tras el gate de test, mismo contexto LF; pin en `abeeb2b`). La
   anterior (`1ad7052` / `69d77ece`) quedó inservida: abortaba 134 en `cannot open .../mtp.safetensors` (sección
   "Item 30" arriba). Preflight de solo lectura pasado hasta la puerta esperada de producción (ID/revisión/modelos
   OK; `NO-GO: puerto 8000 o 9393 ocupado` mientras `qengine-qfn-int8-pp2tp3-vision` sirve — la ventana la libera).
   Servir sigue requiriendo la ventana.
3. En la ventana, antes que los brazos: `flash_tp5_unit --ranks 6` con las 6 tarjetas libres (el fixture GPU
   TP5/TP6 no corre en el stage de test) y el arranque del launcher mirando la sonda `[comm]` (pares pull/push
   con máscara de 64 bits, `QE_COMM_PULLM` ahora acepta hasta 36 bits hex). El arranque de la imagen nueva es
   además la prueba del port: la primera línea del motor debe ser
   `[flash] validated manifest: 398 body + 11 MTP native INT8 matrices in 7 shards; MTP headers validated;
   self-contained ngram` (verificada en CPU contra el checkpoint real; ver "Item 30"), luego los `122.7 GB` de
   carga de expertos y el QOK con MTP (`--mtp-k 3`) es lo que el CPU no puede probar.
4. Ventana con la producción parada: lanzamiento, brazos A-F, y vuelta a PP2xTP3.

### Nota: la imagen de los brazos lleva el bug del down INT8 en modo ventanas (heredado de la base `ea4c03e`)

No lo introduce TP6: viene en la línea base y viaja también en la imagen fijada hoy (`qengine:qfn-int8-tp6-cc22a6b-lf`,
ID `sha256:3d2dded9…`; ya viajaba en la anterior `qengine:qfn-int8-tp6-1ad7052-lf`, ID `sha256:69d77ece…`, ambas
revisadas por `docker image inspect` en el rig el 2026-12-17). En el prefill MoE, el modo
slot / ventanas (`slot || win`, `flash.cu:8715`) fuerza para formatos con record el down v2 `k_moe_dn_q2<2,1>` —
el único que consulta `job_s8` y enruta los trabajos etiquetados al dequant W8 `dn2_job<n,2>` — **solo bajo
`#ifdef QE_Q35`** (`flash.cu:8754-8765`). En el build Flash-Next con checkpoint INT8 (`L.wf == 1`, el que sirve),
con los defaults `FLASH_MOE_DQT=2 / FLASH_MOE_DN2=0`, el down de slot/ventanas cae en `k_moe_dn_q` v1
(`flash.cu:8766-8770`), que no consulta `job_s8` y dequantiza el record INT8 como NF4 — el mismo error que
`be0e212` corrigió en el test unitario, vivo en el motor. La ruta `!slot && !win` sí enruta (`k_moe_dn_pf<2,1>`,
`flash.cu:8776`).

Control sugerido para que la paridad B-vs-A no se lea como topología lo que es el bug (misma imagen, sin tocar
código): una pasada de cada brazo con el down fuera de ventanas — batch que desborda el búfer de slots y
`FLASH_MOE_WIN=0` (`flash.cu:8627`) fuerza `k_moe_dn_pf<2,1>`, formato correcto, pérdida de reproducibilidad
declarada en el log (`MoE down of N rows over float atomics`, `flash.cu:8633-8635`); el modo realmente usado por
cada corrida se lee en la misma línea de log (`MoE down in slot windows: …`). Si el delta A-B se achica o
desaparece en esa pasada respecto a la corrida por defecto, lo que se estaba midiendo es el down, no la
topología.

## Diagnostico del 134 en MTP (micro-ventana 0b55672) y diferencias con la linea vision validada — referencia para repetir en la ROMED8

Cadena de evidencia (ventana instrumentada, lectura del `docker logs` del exited, cero GPU): el SIGABRT es
`cudaErrorIllegalAddress` (134), no el SIGSEGV (139) del item 28 — el env no lleva `FLASH_MTP_FILE` (linea 4 del
log), el manifiesto abrio `model_mtp.safetensors` (49) y el abort cae DELANTE de `weights loaded` + los 6
`[layout]`, en runtime. El mensajero es `CUDA_CHECK(cudaStreamSynchronize(st_))` de `Worker::forward_mtp`
(`flash.cu:13466`): con IllegalAddress el contexto queda envenenado y reporta quien sincroniza primero; el
breadcrumb (96,1) viene de `decode_calibrate` (`flash_capi.cpp:9594+`), que lanza el PRIMER `qe_spec_step` del
proceso con prompt dummy de 96 en su primera pata (`set_dpath(kXferP2P)`, warm). Cero lineas `[prefill-cuda]` con
el PLE ya fixeado: el prefill paso; es ejecucion, no lanzamiento. El cuerpo de `mtp_core` es identico por contenido
a `820eef9` (el diff solo trae los PCHK de instrumentacion) y todos los arrays del MTP/decode van dimensionados
por rango (`kCommMaxRanks=6`: `comm.cu:1645-1691`; `agflags_/xflags_/xscnt_/xpcnt_` a `kMaxTp`,
`flash.cu:3792-3960`; `comm_pair_bit` 64 bits cubre las parejas 4/5, `comm.cuh:19-24`).

Tabla A (tip de la rama) vs B (`820eef9` en `vision/pptp-int8-v2`), veredictos:

| # | Contenido | A | B | Veredicto |
|---|---|---|---|---|
| 1 | `FLASH_MTP_CONF` y su guarda | `flash.cu:3731` default 1 en builds no-Q35 y `tp` pasa la guarda `!p_.pp()`: conf ON por defecto | default 1 igual en la rama no-Q35 (`flash.cu:3798` en 820eef9; `5f053bdf:2282` igual en la imagen servida) — lo que apaga el conf head en la linea servida es la guarda `&& !p_.pp()` (`flash.h:361`: pptp es pipeline con `nstage > 1`), no el default | **sospechoso-principal**: conf head (`flash.cu:9581-9583`, kernels `flash_kernels.cuh:7221/7264`) + k adaptativo corriendo por primera vez A 6 RANGOS (en pure tp ya corria en la barrida de la feature, pero la linea servida jamas: la guarda se lo come), en el mismo paso que revienta. No es port: perilla de ventana (`FLASH_MTP_CONF=0` vs `=1` con `FLASH_GRAPH=0 FLASH_KCHK=1 CUDA_LAUNCH_BLOCKING=1`) |
| 2 | gate del down slot/win INT8 | era `#ifdef QE_Q35` pelado en `flash.cu:8767` (slot mode activo: `moe_slots_` se asigna incondicional, `flash.cu:3014`) | a35403d: `#if defined(QE_Q35) \|\| defined(QE_FLASH_WF)` | **causa numerica secundaria** (records W8 desquantizados como nibbles NF4 en todo prefill qflash; el 134 no viene de aqui). **PORTADO** en esta ronda con su centinela `tests/qfn_int8_slot_down_unit.cpp` (ctest 32) |
| 3 | intercambio q etiquetado | `xll_ranks_ok` exige `ngpu<=4` (`flash.cu:7080`) => con 6 rangos corre el protocolo de flags | TP3 corre el etiquetado (NQ%3==0) | no-aplica como defecto (es diseno, review M1: "el etiquetado a 6 no esta medido"), pero el protocolo de flags a 6 rangos es territorio jamas corrido: apuntarlo en la ventana |
| 4 | `FzAr.pll[4]` | `kernels/fzar.cuh:16`, copiado `g<4` (`flash.cu:7273`) | igual | mina latente: `fz_allowed` exige `FLASH_FZAR` (default 0) y `ngpu==2` (`flash.cu:7266-7268`) — no tocar ahora; si algn da se enciende FzAr con >4 rangos, dimensionar `pll` a `kCommMaxRanks` y copiar `kMaxTp` primero |
| 5 | `ckpt_int8` packed-trio | dense-only (`flash.h:685`) + formato fijado por manifiesto (`flash_capi.cpp:4869`) | `checkpoint.h` reconoce el trio (2c27618) | no-aplica: este checkpoint abrio INT8 por manifiesto (log 49). Port de endurecimiento opcional con su test rojo 9434a1e |
| 6 | guards StartGuard / loaders / `FLASH_KV_PP` / pricing del plan PP / override `FLASH_MTP_FILE` | ae1fa69 0449018 f5e647a b1181b5 34f1a81 b3e425e 82ecb28 en B | — | **NO PORTAR** al TP puro: son de la pila pipeline que el modo `tp` no ejercita |

En la ROMED8 repetir: la tabla entera contra el tip local antes de cualquier ventana (el item 1 no es un env
distinto: es la guarda `!p_.pp()` que el modo `tp` salta y el `pptp` no — verificar el modo y el valor efectivo de
`FLASH_MTP_CONF`), la centinela `qfn_int8_slot_down_unit`, y la pata `FLASH_MTP_CONF=0` como
primer brazo de cualquier 134-en-MTP.

### Cierre del 134-en-MTP: pr[4] en k_qsa_comb2_ll (fix 2026-12-17) y tres mensajeros de un mismo sitio

Culpable unico (ventanas CONF=0/CONF=1 del 2026-12-17 sobre c93e0647, ambas SIGSEGV-nil con `kernel k_qsa_comb2:
an illegal memory access` en el primer draft): `k_qsa_comb2_ll` declaraba `__shared__ float pr[4][HD + 2 + 6]` y sus
dos bucles indexan `pr[g]` con `g < p.ngpu` - con ngpu >= 5 se escribe fuera del shared (centinela ahora:
`tests/qfn_rank_shared_unit`, ctest 33). Consecuencias apuntadas para no repetir diagnosticos falsos:

1. **El SIGSEGV-nil post-KCHK no es un segundo bug**: `KCHK` es `cudaDeviceSynchronize` + `exit(1)` desde el thread
   del worker; el exit corre el teardown con los otros cinco threads del engine todavia dentro de qsa, y ese
   empalme da el `fatal signal 11 (nil)` con backtrace en `Worker::qsa`. El error real es SIEMPRE la linea previa
   `kernel <nombre>: ...` - no perseguir el nil.
2. **ngpu=5 esta muerto en esa ruta**: con 5 rangos g = 4 ya cae justo fuera de pr[4]; las reglas CPU de los flags
   de `k_qsa_comb2` viven en `flash_tp5_plan_unit` (el fixture GPU `flash_tp5_unit` nunca corrio el decode
   especulativo), asi que ni el smoke de 5 lo aviso. En la ROMED8:
   cualquier ventana de 5 o 6 con esta imagen vieja revienta igual.
3. **Mecanismo GRAPH=1 (por que el 134 de las 19 h senalaba forward_mtp)**: con graphs el qsa se CAPTURA (los KCHK
   de captura no ejecutan), el replay falla en async, el error pegajoso lo recoge el primer sync - el
   `CUDA_CHECK(cudaStreamSynchronize)` de `forward_mtp` (`flash.cu:13466`) - y de ahi el SIGABRT con la pista
   equivoca. Con `FLASH_GRAPH=0 + FLASH_KCHK=1 + CUDA_LAUNCH_BLOCKING=1` el culpable se nombra solo. La rama que
   revienta es la LL: la puerta del consumidor usa `xll_on()` sin `xll_ranks_ok` (`flash.cu:8191` en c93e0647),
   que es correcta (emisor y consumidor LL son simetricos a cualquier ngpu) - NO tocar la regla.
4. **La ventana de las 20 h corrio imagen vieja**: el lanzador del rig estaba desactualizado y arranco
   8f65e604/c93e0647 (motor sin el down slot/win de a35403d ni el pr[kMaxTp]); el gate de la centinela slot-down
   (`tests/qfn_int8_slot_down_unit`) mira el dispatch de `Worker::moe()` y NO toca esta ruta - un verde de slot-down
   no dice nada del 134. Desde `ee682c1` el lanzador fija d1f6d551/b15e27b7 y la proxima ventana debe pasar el gate
   `docker inspect ... Id == expected_id` antes de observar nada: el digest es la unica credencial de que el motor
   observado es el que se cree estar observando.
5. **Confederacion de mensajeros, un solo sitio**: GRAPH=1 dio el 134 de `forward_mtp` (sync de graphs), GRAPH=0+
   KCHK dio el 139-nil post-`k_qsa_comb2`, y el KCHK de 20 h sobre la imagen vieja dio el mismo nombre con motor
   antiguo - las tres pistas apuntaban al mismo `pr[4]` de `k_qsa_comb2_ll`; `FLASH_MTP_CONF` es irrelevante para
   el fallo. Ningun cambio en FzAr.pll, xll_ranks_ok, semantica KCHK ni PCHK: el diagnostico fino es instrumenta-
   cion permanente ya integrada, no una perilla que haya que mantener encendida.
