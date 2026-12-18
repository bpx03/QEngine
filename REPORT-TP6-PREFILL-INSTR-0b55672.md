# TP6 prefill SP-HC — instrumentación permanente + tabla estática smem/dims (ronda 0b55672)

Rama `cristianflorett/qwen-int8-tp6`, commit `0b55672` sobre `142e31d` (sin rebase, sin push).
Reanudación del dispatch detenido `ctx_b20a353d7708`. Rig `cristian@192.168.1.133`; cero ejecución en
GPU; servicio :8000 (TP3) intacto.

## 1. Instrumentación (commit 0b55672, +148 líneas, todo en `src/flash/flash.cu`)

Mecanismo nuevo (Worker-scope): `PCHK(expr)` → `PREFILL_LAUNCH_CHECK` → `cudaGetLastError()` tras cada
launch; en fallo imprime `[prefill-cuda] fichero:linea ngpu=N after <expr>: <error>` y aborta. Sin sync:
`cudaErrorInvalidValue` de configuración de launch es síncrono por API, lo que salta aquí en el sitio exacto
donde antes se tragaba hasta el `cudaStreamSynchronize` de `prefill_batch`. `PREFILL_CUDA_CHECK` eq. para
calls con return. 136 puntos de comprobación:

- `prefill_batch` + `prefill_multi`: `pp_in_rows` / `pp_out_rows` (lanzan `k_pp_unpack16`),
  `comm_begin_unit` (lanza `bump_epoch*` en comm.cu), post-call de `trunk_batch`. El resto del cuerpo
  (memcpyAsync/eventos) ya iba con `CUDA_CHECK`.
- `Stage` del `trunk_batch`: post `k_xpar_align`.
- `trunk_batch_sp` (rama SP-HC, la que muere): los 8 heredados de `ar_unit` conservados y completados —
  `k_pf_bump`/`k_step_bump`, `k_embed`, `allreduce_add_hc`, `steer`, `hc_rows` (agq owner y sp-next),
  `row_ag(1/2)`, `k_agq_unpack`, `ple`, `dfl_tap`, `qsa`/`gdn` por chunk, `qsa_back`,
  `rows8(dn_in/dn_out unit)`, `hc_read(hca/hcm)`, `moe(L part)`, hashes debug, `k_nancnt`, `ends_R`,
  `last_row_R`, `hc_read(mixer)`, `head/head_sample/head_sample_b`, sección MTP completa
  (`k_set_last_tok`, `k_mtp_prep`, `rows8(mtp)`, `k_mtp_comb`, `hc_rows(mtp hca)`, `row_ag(2)`,
  `k_xh_to_x`, `qsa_kv/qsa(mtp)`, `moe(mtp part)`, `k_setpos`, `mtp_core`, `k_copy_row`, heads finales).
- `trunk_batch` completo (paths solapado y no solapado, incluido hop_in/hop_out PP y bloque MTP).
- `trunk_batch_1r` completo (incluidos `cp_wait/cp_snap/cp_push`).
- `mtp_core` y `pf_swap` completos (alcance desde ambos trunks).
- Launches de helpers lejanos (interiores de `qsa`/`moe`/`gdn`/`hc_read`/`row_ag`/`xchg_send`/`cp_*`):
  cubiertos post-call en el sitio del trunk (el error queda latcheado hasta el siguiente check) + `KCHK`
  gateado ya existente; si el micro-ventanal dispara un post-call de helper, la segunda pasada con
  `FLASH_KCHK=1` (`tp0/tp3/tpt` y KCHK por launch) pincha el kernel exacto.

KCHK restaurado (verbatim). El árbol heredado sin commitear llevaba 3 regresiones revertidas:

1. `#define KCHK` borrado con ~50 sitios vivos → no compilaba.
2. `k_agq_unpack(..., o0-off, o1-o0)`: el contrato (`flash_pfq.cuh:180`) salta `[lo,hi)` = filas propias
   relativas `[o0-off, o1-off)`; `o1-o0` saltaba el rango equivocado con `off > 0` (unpack duplicado/pérdida).
3. `head_sample_b(nend, otok_, hsl_h_)`: `rs` viaja a kernels (`h4_cand`, `ban_apply`,
   `sample_rows_slots`) y necesita el puntero de dispositivo `hsl_d_` (`hsl_h_` es pinned host NO mapeado).

## 2. Tabla estática: todo cálculo de smem dinámico / grid / block que escala con ngpu (ruta de prefill)

Build TP6 = QFN (`H=2560, NQ=24, NKV=2, HD=256, TOPK=10, IDX_TOPB=512, PFM=512, kMaxTp=kCommMaxRanks=6`).
Límites sm_86 (3090): grid ≤ (2^31−1, 65535, 65535); block ≤ 1024; smem estático ≤ 48 KB; smem dinámico
sin opt-in 48 KB, con opt-in 99 KiB = 101 376 B.

| cantidad (lanzador) | expresión | ngpu=4 | ngpu=5 | ngpu=6 | límite | estado |
|---|---|---|---|---|---|---|
| `k_qxlocal16/k_qxsend16_ll/k_qxsend16/k_qxsend` grid.x | `ngpu−1` | 3 | 4 | 5 | 2^31−1 | OK |
| idem grid.y | `xs_blocks(mr)` (≤16, no ngpu) | ≤16 | ≤16 | ≤16 | 65535 | OK |
| `k_idx_send16` grid / `k_idx_send` grid.x | `ngpu−1`, `min(isb,·)` | 3 | 4 | 5 | 2^31−1 | OK |
| `k_xsend16/k_xsend_ll/k_xsend` grid | `(ngpu−1, ≤16)` | 3 | 4 | 5 | 2^31−1 | OK |
| `k_xpull` grid | `(ngpu−1, ≤8)` | 3 | 4 | 5 | 2^31−1 | OK |
| `k_row_ag_mix/_pull/_fin` grid (auditados) | `(ngpu−1, 16)`, 256 thr | 3×16 | 4×16 | 5×16 | 2^31−1 | OK |
| smem dinámico de todos ellos | 0 B | 0 | 0 | 0 | — | OK |
| smem estático `keys[kMaxTp*IDX_TOPB]` (`k_idx_score*`, `k_idx_local*`; `flash_kernels.cuh:3107/:3278`) | `6×512×4` (kMaxTp, no ngpu-run) | 12 288 B | idem | 12 288 B | 48 KB estático | OK (ptxas valida el build sm_86) |
| bucles internos `for g < ngpu` (kernels AR/exchange) | variable de bucle | — | — | — | — | sin límite de launch |
| offsets/bytes por peer en CE/host staging (`xchg_send`, `xpull`, memcpyAsync) | slot `[2][ngpu][XROWS]`, bytes `mr·rowb` | crece | crece | crece | asignación usa el mismo `p_` | OK; todas las copias con `CUDA_CHECK` |
| `q_capacity(ngpu)` (dimensión de rangos q por rango) | `⌈24/ngpu⌉` | 6 | 5 | 4 | divisibilidad validada en `plan.cu`/static asserts | OK |
| structs de exchange (`Xchg.recv/flags[kMaxTp]`, `QllSend/PllSend.xd[kMaxTp]`; `flash_kernels.cuh:1993`) | 6 punteros/rank | 4 usados | 5 | 6 | kMaxTp=6 | OK — sin arrays por rango dejados en 4/5 |

Setattr `cudaFuncSetAttribute` de la ruta (qsa `smem`/`smem1`, `smem_idx`, `qpf_smem`, attn tc): todos con
`CUDA_CHECK` y argumento no-ngpu (depende de `lbmax`/`lbc_`); el fallo de setattr habría saltado en su
propio check, no en 12224. Copias CE/staging por peer: todas con `CUDA_CHECK`.

Constantes de smem dinámico de la ruta (independientes de ngpu — el valor es idéntico para 4/5/6):

| constante | valor | opt-in aplicado en | vs 99 KiB (101 376 B) |
|---|---|---|---|
| `RQ_SMEM` (`k_rows_q`, router) | 101 376 B = 99.00 KiB | `cudaFuncSetAttribute` (flash.cu:3503+) | **exacto al techo, no lo pasa** |
| `RM_SMEM` (`k_rows_qm`) | 100 656 B | setattr (567) | OK (static_assert ≤99K) |
| `TA_SMEM` / `TB_SMEM` (`k_qsa_attn_tc*`) | 67 712 / 50 688 B | setattr (1318-1322) | OK |
| `IS_SMEM` / `IT_SMEM` (`k_idx_score*`) | 66 048 / 34 816 B | setattr (3678-3681) | OK |
| `QD_SMEM` / `QD_SMEM1` (`k_qsa_dec/rowt/rowp`) | 68 096 / 34 304 B | setattr (3671-3677) | OK |
| `hcu3_smem<2,2>` (`k_hcu_pf3`, launch sin opt-in) | 41 984 B | none (static_assert ≤48K) | OK |
| `idx_seg_smem()` / `qpf_smem(lbmax)` / `(⌈lbmax/32⌉·4)` | función de `lbc_`/`lbmax` (bloques KV), no ngpu | setattr condicional | OK |
| `32·(HCD_ROWS/16)` (`k_hcd_pf1`) | 672 B | none | OK |

**Veredicto causa raíz (estática): la hipótesis "smem/dims × ngpu pasa de límite con 6" queda DESCARTADA
con números**: ningún grid escala de más (máx `ngpu−1`×16 blocks), ningún blockDim escala con ngpu, y
ningún smem dinámico de la ruta depende de ngpu; el mayor (`RQ_SMEM`) roza el techo de 99 KiB pero es
idéntico en TP3/TP4/TP6 y ya sirve hoy en producción. El `cudaErrorInvalidValue` latcheado proviene por
tanto de un launch cuyo fallo NO es de dimensión escalada (p. ej. parámetro/pointer inválido en un
kernel con arrays por rango, o un launch sin comprobar en el hueco que la instrumentación ahora cierra).
La identificación exacta exige el primerazo en GPU: la micro-ventana con esta imagen instrumentada deja
el sitio (`[prefill-cuda] flash.cu:LINE ngpu=6 after EXPR`) en el primer boot.

## 3. Verificación CPU en el rig

Build target test con contexto LF (`git -c core.autocrlf=false archive --format=tar HEAD | ssh cristian@192.168.1.133 docker build --target test -f Dockerfile -`) desde `0b55672`:

- compilación sm_86/sm_89/sm_120 del `flash.cu` instrumentado: **OK** (build completo ~15 min, sin errores nuevos)
- ctest: **100% tests passed, 0 failed out of 30** — sin regresiones (el arbol heredado sin commitear no compilaria: KCHK borrado; el commit lo restaura)
- python: **19 de 19 passed**

Sin GPU, sin tocar :8000 (el rig muestra los 6 GPUs ocupados por TP3 antes y despues; cero ejecucion CUDA mia).

## 4. Fix / imagen / repin

La causa no se cerró en estático (tabla arriba), así que NO hay fix mínimo que commitear todavía, ni
centinela nuevo, ni repin del lanzador (sigue en `abeeb2b`: `qengine:qfn-int8-tp6-cc22a6b-lf`). La
entrega es la imagen instrumentada para la micro-ventana, construida y verificada en el rig:

- tag `qengine:qfn-int8-tp6-0b55672-lf`
- ID `sha256:df9a6b04624766a1017391112ec0e7ac489c72f90cd3e365b18c1c171a9cef94`
- LABEL revision `0b556727c28e1072551ab007f14fae5aed449d67` (target runtime por defecto, contexto LF)

## 5. Receta de la micro-ventana (un solo comando, todo dentro; siempre restaura TP3)

Requisitos: imagen `qengine:qfn-int8-tp6-0b55672-lf` construida en el rig (target runtime, REVISION
`0b55672…`) y `~/bin/qfn-tp6-arm.sh` de la ventana del 17-dic (fija la imagen por ID `3d2dded9…`; el
comando la sustituye por la nueva sobre una copia, sin tocar el original).

```bash
ssh cristian@192.168.1.133 'bash -s' <<'MICRO'
set -uo pipefail
new_id=$(docker image inspect --format '{{.Id}}' qengine:qfn-int8-tp6-0b55672-lf) || { echo "NO-GO: falta la imagen 0b55672"; exit 1; }
W=~/qfn-window-micro-0b55672; mkdir -p "$W"; echo "$W" > ~/qfn-window-latest; cd "$W"
sed -e "s|3d2dded9d6533a5969c1c9228f5b43ea2e6e8c75c85ca9829e8dfa1e6ad02ecf|${new_id#sha256:}|" \
    -e 's|qengine:qfn-int8-tp6-cc22a6b-lf|qengine:qfn-int8-tp6-0b55672-lf|' \
    ~/bin/qfn-tp6-arm.sh > /tmp/qfn-tp6-arm-0b55672.sh
echo "== [1/4] parar TP3 (nica parada; el [4/4] relanza)"
docker stop -t 60 qengine-qfn-int8-pp2tp3-vision || { ~/bin/qwen-int8-working.sh start; exit 1; }
sleep 8
echo "== [2/4] TP6 instrumentado (imagen 0b55672, env del lanzador; GRAPH=0 + LAUNCH_BLOCKING para lectura directa)"
bash /tmp/qfn-tp6-arm-0b55672.sh instr 1.27,1.27,1.27,1,1,1 -e FLASH_GRAPH=0 -e CUDA_LAUNCH_BLOCKING=1 > tp6-run.txt 2>&1
rc=$?; [[ $rc -ne 0 ]] && { ~/bin/qwen-int8-working.sh start; echo "MICRO-RESULT: arm-fallo rc=$rc (TP3 restaurado)"; exit 1; }
echo "== [3/4] vigilar el primer check ([prefill-cuda]) hasta 25 min"
res=TIMEOUT
for i in $(seq 1 500); do
  docker logs qengine-qfn-int8-tp6-instr > tp6-boot.log 2>&1
  grep -q "prefill-cuda" tp6-boot.log && { res=CHECK-FIRE; break; }
  curl -fsS -m 3 localhost:8000/health >/dev/null 2>&1 && { res=TP6-UP-SIN-CHECK; break; }
  [[ "$(docker inspect -f '{{.State.Status}}' qengine-qfn-int8-tp6-instr 2>/dev/null || echo ausente)" != running ]] && { res=OTRO-CRASH; break; }
  sleep 3
done
grep -m2 -B1 -A2 "prefill-cuda\|CUDA error" tp6-boot.log > "$W/prefill-cuda.txt" 2>/dev/null
echo "== [4/4] parar diag y restaurar TP3 (regla de oro)"
docker stop -t 30 qengine-qfn-int8-tp6-instr >/dev/null 2>&1
~/bin/qwen-int8-working.sh start
curl -sf -m 60 localhost:8000/health && echo " TP3-HEALTH-OK"
echo "MICRO-RESULT: $res"; cat "$W/prefill-cuda.txt" 2>/dev/null; echo "logs: $W"
MICRO
```

Con `FLASH_GRAPH=0` el warmup (0,96) corre eager y el abort del `PCHK` imprime en `tp6-boot.log`
`[prefill-cuda] /src/src/flash/flash.cu:LINE ngpu=6 after EXPR: invalid argument` — con ese LINE/EXPR el
fix se diseña sin más ventanas. Si sale `TP6-UP-SIN-CHECK`, decidir en el chat principal si se deja TP6
sirviendo (esta imagen solo añade checks; semántica intacta) o se restaura TP3 — el comando deja TP3
arriba por defecto. `OTRO-CRASH` = murió en otro punto: mirar el tail de `tp6-boot.log` (all van los
CUDA_CHECK existentes).
