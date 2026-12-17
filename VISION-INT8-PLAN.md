# VISION-INT8-PLAN — give the INT8 Flash-Next stack vision

Branch `feat/vision-int8` @ `574b59d` · v2 (2026-11-19): merged with an independent subagent audit; every citation re-verified against code and rig (read-only). First-turn deliverable: audit + milestones, **no code changed**.
Target deployment (corrected): **PP3TP2 on 6× RTX 3090** (3 pipeline stages × TP2, `FLASH_PP_MAP=0,1|2,3|4,5`), rig `cristian@192.168.1.133`.
Model dir on the rig is `Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2` (the brief's "…INT8-V2" is missing the `QE` segment).

Runtime note (2026-12-17): Flash-Next INT8 loads PLE key and value into W8 only. Both `ple` and `ple_b` must select the loaded projections by `ple_key8.q`, not by the `QE_Q35` build flag.

---

## (a) Does INT8-QE-V2 contain a usable vision tower in the layout the engine expects? — YES, with two loader gaps

### Checkpoint contents (verified read-only on the rig)

- `/Proyectos/QEngine/models/Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2/`: 7 body shards (`model-000NN-of-00007.safetensors`, symmetric INT8 g128 experts + BF16 mix), `model_mtp.safetensors`, `ngram_int8.safetensors` (51.8 GB), `qfn-int8-manifest.json`, `config.json`. Safetensors `__metadata__.qengine`: "regen_v1_to_v2.py: pure tensor-byte copy of the qfn-int8-v1 body … no requantiz…".
- `qfn-int8-manifest.json`: schema `qfn-int8-v2`, `runtime_supported: true` — "executed by the flash INT8 W8 runtime on branches split/int8-runtime+; upstream release pending". `tensors.preserved.body` maps **333 `model.visual.*` names → `model-00007-of-00007.safetensors`**.
- Shard-7 header parse (read-only): 333 visual tensors, **all BF16**: `blocks.{0..26}.{attn.qkv,attn.proj,mlp.linear_fc1,mlp.linear_fc2,norm1,norm2}` (12/block × 27) + `patch_embed.proj.{w,b} [1152,3,2,16,16]`, `pos_embed.weight [2304,1152]`, `merger.{linear_fc1,linear_fc2,norm}.{w,b}` (`fc1 [4608,4608]`). Complete Qwen ViT, nothing quantized.
- `config.json`: `model_type=qwen4_exp`, `vision_config {depth 27, hidden_size 1152, out_hidden_size 2560, patch_size 16, spatial_merge_size 2, temporal_patch_size 2, num_position_embeddings 2304}`, `image_token_id 248056`, `vision_start/end 248053/248054`.

### What the INT8 engine actually consumes

The engine never reads the ViT from the checkpoint and never stores an embedding table in it:

- The C loader deliberately **preserves but never loads** the visual tower: `src/flash/checkpoint.h:405-409` ("Names the text engine never reads (the preserved visual tower …)"). Manifest inventory validation tolerates them.
- At runtime the engine takes an **on-the-fly bf16 image table**: `qe_start_mm(..., img, img_rows, rope3, delta)` — `server/qe_capi.h:132-134` (TIER 9); contract comment "[img_rows][2560] bf16" `src/flash/flash_capi.cpp:4689-4691`; `H = 2560` `src/flash/flash.h:45`.
- Device side: ids ≥ `kImgToken = 1<<30` (`src/common.h:51`) select rows of `g_img` in `emb_row` instead of the token embedding — `src/flash/flash_kernels.cuh:55-58`; M-RoPE via `MmPos` `src/flash/flash_kernels.cuh:59-68`. The image path is therefore **weight-format-agnostic**: in the INT8 checkpoint even the token embedding is preserved **BF16 and pinned as-is** (`src/flash/flash_capi.cpp:2963-2969`, "expected BF16 [248320,2560]"); INT8 applies to the expert bodies and the n-gram PLE table (`ngram_q8` `src/flash/checkpoint.h:328-332`), where image rows already appear as `IMAGE_PAD` via `dev_tok` (`src/flash/flash.h:79-80`).
- The MTP draft input embeds through the same `emb_row` (`src/flash/flash_kernels.cuh:142`, comment 53-54 "for the trunk and the MTP input"), so drafts after image rows read `g_img` too — no separate MTP gap to investigate.
- The producer of the table is the server's PyTorch tower `server/vision.py` (ViT in plain torch, output `x.to(torch.bfloat16)` `[tokens, out_hidden]` `server/vision.py:224`); `out_hidden_size 2560 == H` → **layout matches end to end**.

### Loader gaps that break `VisionEncoder` against this checkpoint dir

1. **No `model.safetensors.index.json`** (`src/flash/checkpoint.h` uses the manifest instead). `server/vision.py:70-75`: index present → use it; else fall back to **single-file `model.safetensors`** — which INT8-QE-V2 does not have → `FileNotFoundError` at construction. Fix: resolve `model.visual.*` names through `qfn-int8-manifest.json` `tensors.preserved.body` (or enumerate `model-*.safetensors` shards).
2. **No `processor_config.json`** in the INT8-V2 dir (verified: only `preprocessor_config.json`, flat keys `size/image_mean/image_std/patch_size/…`). `server/vision.py:53` opens `processor_config.json` and indexes `["image_processor"]` → `FileNotFoundError` → hard crash before anything vision runs. The BF16 sibling `Qwen3.8-Flash-Next-QE-1.3.4.1` **does** have it (that's what `tools/quant_int8.py:820,983,1281` copies at conversion; V2 was made by `regen_v1_to_v2.py`, not in this repo, which skipped the sidecars). `tests/test_vision_ref.py:29` (`AutoProcessor.from_pretrained`) hits the same missing sidecar independently. Fix: fall back to `preprocessor_config.json` (same values, un-nested), and/or copy the sidecar into the checkpoint dir (operator decision — it's under `/Proyectos`, mutating the model dir is a rig change).

**Verdict (a): the vision tower is present, complete and BF16; the embedding-table contract (bf16 [rows, 2560] host-mapped) is exactly what the INT8 engine expects. Two small `server/vision.py` loader adaptations gate everything else.**

---

## (b) Does `qe_start_mm` work TODAY on the INT8 engine in TP2/TP3? — Code path: yes, unproven on INT8 in practice; PP3TP2: no, doubly disabled

### Engine side (TP): complete and format-agnostic

- Capability = symbol presence: `server/engine.py:86,138` (`vision = qe_start_mm + qe_start_begin`, caps derived at `:170`). The **deployed INT8 `/app/build/libqflash.so` exports `qe_start_mm`, `qe_start_begin`, `qe_par_info`** — probed live via `ctypes.CDLL` inside the running `qengine-soak` container (read-only).
- TP plumbing is all-rank by construction: pinned `cudaHostAlloc(cudaHostAllocMapped|cudaHostAllocPortable)` table `src/flash/flash_capi.cpp:4181-4189`, per-rank `set_image_table` job over every worker, device symbol install `src/flash/flash.cu:7640-7643`; per-slot M-RoPE `set_rope_slot/set_rope_chunk` jobs `src/flash/flash_capi.cpp:4201-4203`. Row check `img_cnt == img_rows` `src/flash/flash_capi.cpp:3952-3956`; ids ≥ `kImgToken` accepted by `check_ids` `src/flash/flash_capi.cpp:3901-3905`. None of this is gated on `WeightFormat` (`src/flash/flash.h:388,1266` selects int4/int8 only for expert bodies; embedding is BF16 in both, (a)).
- CUDA-graph interaction is safe by design but **untested**: `g_img`/`g_mm` are device symbols holding pointers (`src/flash/flash_kernels.cuh:55,68`); cached graphs read them at replay; `set_image_table` stream-syncs before the symbol write (`src/flash/flash.cu:7640-7643`) and all symbol/rope updates run outside capture in the start path. No capture bug found — M2 adds the byte-stability proof anyway.
- TP width: `kMaxTp = kCommMaxRanks = 5` (`src/flash/flash.h:156-157`, `src/kernels/comm.cuh:15`) → TP2/TP3 legal. `FLASH_KV=ram` is fine in TP mode (the KV-ram refusals `src/flash/flash_capi.cpp:2800-2816` target pp/pptp only: AUTO refuses >4 cards, PP/pptp refuses >3, ≤3 falls back to TP).
- Server side: `--vision 1` `server/app.py:3699-3707`; flash family is vision-capable in the profile (`server/model_profile.py:45` `vision=True`); encoder loads before the engine on purpose so KV planning sees its memory (`server/app.py:1015-1023`); refusal print if the engine lacks the tier `server/app.py:1037-1040`.

### Shape of the mm serving path: image prompts always run solo

- Batched prefill `qe_prefill_multi` is text-only: "Text prompts only (image rows / a RoPE shift, constrained requests: their own batches)" `src/flash/flash_capi.cpp:4411`; per-prompt exclusion of `img_n`/rope-shifted/constrained `src/flash/flash_capi.cpp:4491`; mode B keeps image prompts out of the pipeline part `src/flash/flash_capi.cpp:2529`. The server scheduler mirrors this (`server/app.py:829-833` eligibility + starvation guard; solo fallback).
- Consequence: any "batching" acceptance on images exercises the **solo image path only**; the interesting concurrency is *two image prompts in flight sharing one growable table* (`src/flash/flash_capi.cpp:4174-4176`, base = max(`img0+img_n`) over prefills).
- Entry-point note: `engine.py:300-320` uses `qe_start_mm` synchronously; the chunked `start_begin` path raises unless the chunked tier is present (`server/engine.py:333-343`) — a build without chunked changes which entry images use, worth one line in M2 notes.

### Where it is NOT wired: PP×TP — exactly the production config

- Engine: image prompts refused when the pipeline's stage count ≠ rank count: `src/flash/flash_capi.cpp:3948-3951` ("image prompts are not supported with FLASH_PAR=pptp"). Plain PP (mode B, `nstage() == ng`) accepts them in code, but note `:2529` still forces them solo — and there is **zero runtime evidence for images under mode B anywhere** (soak runs pptp, int4 vision runs were TP).
- Server mirror: `server/engine.py:206-208` sets `caps["vision"] = False` when `qe_par_info` reports `pptp`. Side effect: caps clobbering makes the boot log print `optional C API not provided (fallbacks in use): vision` (`server/app.py:1032-1034`) — that line flipping is the real server-side "vision armed" signal to watch in logs.
- Live deployment is PP3TP2: `qengine-soak` runs `QE_DEVICES=3,2,5,4,0,1 FLASH_PAR=pptp FLASH_PP_MAP=0,1|2,3|4,5 FLASH_KV=ram FLASH_KV_PP=1 --vision 0` (`docker inspect`, read-only; `/health` ok). Its `--vision` would be refused by both guards even if flipped to 1.

### Build lineage of the running stack (audited — v1 of this plan cited the wrong artifact)

- The deployed image is git revision **`2d2fca176cc8e68fd95345740b18527f87ee5939`** (`org.opencontainers.image.revision` label of `qengine-soak`; `/app/VERSION` = 1.3.6). That commit is **not in this clone** (`git cat-file` fails).
- `/Proyectos/QEngine/.flash-next-int8-runtime/` is **not** the deployed source: zero `FLASH_KV_PP` hits, zero hits for the pptp image guard — older than both this worktree's guard and the deployed build.
- Real deploy evidence: `/home/cristian/qe-int8-split/tp2pp3-deploy-20261119T195026Z/` (startup logs with the exact env + engine banners). The deployed boot logic also **differs** from this tree (KV-in-RAM under pipeline stages is opt-in via `FLASH_KV_PP=1`; this tree refuses PP+`FLASH_KV=ram` >3 cards outright, `src/flash/flash_capi.cpp:2800-2816`).

### Empirical status

- Flash-Next vision over bf16/int4 checkpoints is a shipped, documented path (`docs/advanced.md:208-232`; `--vision` help cites Flash-Next ~0.6 GB streamed `server/app.py:3701-3704`; `QE_VISION_STREAM` defaults on for `qwen4_exp` `server/vision.py:63-68`; e2e suite `tests/test_vision_server.py` incl. its deterministic-env assumption `:1-5`).
- **No record of `--vision 1` ever running on an INT8 body** (`grep "vision encoder on"` across `/home/cristian/qe-int8-split/*/cache/logs/*.log`: zero matches). `tests/mock_engine.c` has no `qe_start_mm` (only a comment at `:211`) → **zero CPU coverage of the mm C path**; server mock tests can never reach the mm branches.

**Verdict (b): on a worktree build, INT8 + `FLASH_PAR=tp` on 2-3 cards should run `qe_start_mm` once the two loader gaps in (a) are fixed — the path is format-agnostic, all-rank wired, solo-prefill by design — but it is unproven; that proof is M2. PP3TP2 as deployed today is text-only vision-wise and needs M3 (new M3.0 first).**

---

## (c) Milestones

### M1 — image embeddings correct from the INT8 checkpoint (CPU, no GPU held)

**Status 2026-11-19: loader fixes implemented in this worktree (`server/vision.py`); verified on the rig (all runs inside `docker run --rm ghcr.io/bpx03/qengine:1.3.6-vision`, models mounted read-only): loader unit test 4/4 PASS; `visual_weight_map` resolves the three real checkpoint layouts (INT8-V2 sharded / INT8-V1 single-file / 1.3.4.1 indexed, 333 visual each); full `VisionEncoder(INT8-V2, cpu)` built (333/333 tensors from shard 7, 41 s) and encoded `tests/data/test_screen.png` → 1008×2560 bf16, all finite; and the 333 visual tensors are **bit-identical to the BF16 1.3.4.1 originals** (0 divergent — gate (iii) closed). Gate (ii) executed and closed 2026-11-19 (the reference venv was built on the rig; see the closure note below).**

**M1 CERRADO 2026-11-19** — gate numérico vs HF ejecutado en el rig host con `/home/cristian/.venv-ref` (python 3.12.3; pins exactos de `requirements-ref.txt`: torch 2.14.1+cpu, transformers 5.18.0, etc.; imagen 1.3.6-vision NO trae transformers — Plan A descartado). Run reducido a 1024×576 (full-res CPU >40 min, killado a los 25; stdout en `/tmp/m1gate_r.png.log` del rig): grid HF==mine (1,36,64); preprocess max|diff| 0.0; cobertura 333/333 sin missing/unexpected; encoder vs oro fp32: cos min 0.99840 / mean 0.999985 / rel err 0.0052 — y el HF-bf16 propio solo alcanza 0.997256 vs su propio oro fp32, o sea el 0.9973 "encoder vs HF-bf16" es el suelo de ruido bf16, no divergencia. Única línea FAIL: "weights bit-identical: False, max|diff| 3e-08" — CRITERIO ERRÓNEO, no defecto: el guardador de pesos castiga bf16→fp16 a PROPÓSITO (`server/vision.py:61-66`, `dt_def="fp16"` para `qwen4_exp`: vs oro fp32 fp16 logra 0.998/0.99998 frente a 0.88/0.9992 del bf16; residual fp32 por `QE_VISION_RES32`; override `QE_VISION_DTYPE=bf16`). En storage los 333 tensores SÍ son bit-identicos INT8-V2 vs 1.3.4.1 (comparación raw safetensors ya documentada arriba). Criterio correcto de gate: bit-identical en storage + fp16-cast con |diff| <= 6e-8 en |w|<6e-5 (cuantización denormal, pesos muertos) + cos-vs-oro >= 0.999 → TODO CUMPLE. Nota: el run del gate reprodujo EXACTAMENTE la firma de calidad que el comentario de `vision.py` cita para pesos BF16 (0.998/0.99998), con pesos leídos del checkpoint INT8 por el fix — el fix preserva la firma.

Work:
1. `server/vision.py`: new `visual_weight_map(model_dir)` — index json when present; otherwise **scan the `model*.safetensors` headers** (stdlib `struct`, cheap) to map `name → shard file`. (Design change from v1 of this plan: `qfn-int8-manifest.json` alone doesn't work — V2's `tensors.preserved.body` is a name→file dict but **V1's is a name-only list**, verified on both rig dirs; headers are layout-truth for both, and the single-file layout falls out for free. Rig verification: INT8-V2 → 333 visual tensors in shard 7 (BF16, 27 blocks, all names present in header); INT8-V1 → single-file `model.safetensors`, 333; BF16 1.3.4.1 → index branch, unchanged.)
2. `server/vision.py` (`processor_config.json` read): flat `preprocessor_config.json` fallback when the nested sidecar is absent. Values proven identical: V2's flat file == 1.3.4.1's nested `image_processor` (`image_mean/std`, `size.shortest/longest_edge` byte-equal).
3. `tests/test_vision_ckpt.py` (new, CPU): `visual_weight_map` over synthetic sharded / single-file / indexed layouts + the empty-dir refusal.

Verification:
- `QE_VISION_DEV=cpu .venv-ref/bin/python tests/test_vision_ref.py tests/data/test_screen.png <INT8-V2 dir> <1.3.4.1 dir>`. Pre-check: the REF dir must carry an index with `model.visual.*` names (1.3.4.1 verified: 333 entries); the test's `AutoProcessor` (`tests/test_vision_ref.py:29`) needs the sidecar fallback from M1.2 in place first.
- Gate (all observable, none assumed):
  (i) loader returns the 333 tensors with the shard-7 header shapes;
  (ii) preprocess max|diff| ≈ 0 vs HF, encoder cos mean ≥ 0.999 vs the 1.3.4.1 reference;
  (iii) weights bit-identical vs 1.3.4.1 — **an expectation the test verifies** (the byte-copy guarantee in `__metadata__` is V1→V2 only; visual preservation through `quant_int8.py` is very likely untouched but unproven against this source);
  (iv) id-contract asserts: content ids are `IMG_TOKEN | ((base + j) & (IMG_TOKEN - 1))` with `base = digest[:4]` (`server/vision.py:278-280`) → test the two-image **base-window collision** (overlapping windows ⇒ identical row ids ⇒ silent wrong prefix reuse) and the ≥ `1<<30` tokenizer hazard;
  (v) the existing BF16-dir path (index branch) still passes unchanged.

### M2 — GPU smoke: `--vision 1` on INT8 in TP2/TP3

**Prerequisite: a rig window.** `qengine-soak` holds all 6 cards today; there is no free-card subset. Agree the window with the maintainer (fallback: run in rig-free hours), launch a *new* container, never touch soak.

Work: build `libqflash.so` from this worktree; start `server/app.py --model …INT8-QE-V2 --vision 1` with `FLASH_PAR=tp FLASH_KV=ram` on 2-3 cards (+ `FLASH_DETERMINISTIC=1 FLASH_MOE_DN_1W=1 FLASH_ROUTE=4` per `tests/test_vision_server.py:1-5`).

Verification (`tests/test_vision_server.py PORT` + four additions targeting the real gaps):
1. the suite as is (screenshot, second image, two-image turn, batching, prefix-cache reuse); its step 5 (`:97-113`) is a determinism check of text vs batched image prefill/decode — it is **not** a shared-prefix check;
2. **shared prefix across image/text turns**: second turn of an image conversation reuses the image rows (`qe_last_reused` > 0 on the turn-2 start);
3. **two concurrent image prefills** (solo-path table growth, `src/flash/flash_capi.cpp:4174-4176`);
4. **`FLASH_GRAPH=1` vs `0` byte-identical** greedy output on an image prompt (graph replay × `g_img` stability);
5. **`response_format` + image** in one request (grammar and image both leave the shared batch; `TokenLookup` substitutes `image_pad` `server/app.py:990-992,2298` — plausible, never tested);
6. **multi-turn after idle (archive)** with images resent: restore copies KV and never re-embeds; any re-prefill re-reads `e->img`, which exists only because the server re-encodes every image every turn (`server/app.py:1263-1277`).
Gate: all PASS; no `[qflash] start: … image rows` refusals; boot log has no `fallbacks in use: vision`; KV planner log shows the encoder budget; watch host pinned-RAM headroom during runs (image tables are pinned-mapped, ~20 MB per 4-MPix image, growth doubles capacity `src/flash/flash_capi.cpp:4180-4184`).

### M3.0 — land the deployed pipeline/KV-ram code in this branch (new, blocks M3)

Today this worktree cannot express the target config at all: no `FLASH_KV_PP`, hard refusal of PP+`FLASH_KV=ram` on >3 cards (`src/flash/flash_capi.cpp:2800-2816`), while the rig runs exactly that on 1.3.6. Before any PP3TP2 vision work:
- locate the source of deployed revision `2d2fca17…` (rig deploy lineage under `/home/cristian/qe-int8-split/`, branch family `int8-r3-*`/deploy — **do not mutate those branches**; merge/cherry-pick into a local branch off this one, or port the patch);
- acceptance: worktree build boots the exact soak env (`FLASH_PAR=pptp FLASH_KV=ram FLASH_KV_PP=1 FLASH_PP_MAP=0,1|2,3|4,5 QE_DEVICES=3,2,5,4,0,1 FLASH_KV_ARCHIVE_GB=12` — archive stays at 12 per the maintainer) with `--vision 0` and passes the text e2e at parity with soak.

### M3 — PP3TP2 on 6 cards with vision (after M3.0)

- **M3a (open pptp for images), staged:** first experiment = flip both guards (`src/flash/flash_capi.cpp:3948-3951`, `server/engine.py:206-208`) behind an env (`QE_PPTP_IMG=1`) and validate the **solo image-prefill path** under pptp — `:2529` keeps image prompts out of the pipelined part anyway, so the minimum viable change needs only the per-rank table/rope jobs, which already cover every rank of every stage (`src/flash/flash_capi.cpp:3457`); MTP reads the same table (`src/flash/flash_kernels.cuh:142`). Pipelined image rows (table swap vs in-flight stage micro-batches, `ppb_quiesce` `src/flash/flash_capi.cpp:4178-4182`) is the second step, only if solo-path TPS demands it.
- **M3b (scope cut):** PP3TP2 stays text-only (guards stay, message already explains the remedy); vision is served on a TP pair/trio. Zero engine risk.

Verification (either path): soak-config replica container (same env, new name), `--vision 1`, full `tests/test_vision_server.py` + M2's additions 2-6 + concurrent text load.
Gate: images coherent; text TPS within noise of the `--vision 0` baseline; zero refusals; log line `fallbacks in use: vision` absent.

**M3a CERRADO (ventana viva) 2026-11-20** — visión servida bajo FLASH_PAR=pptp. El candado era una guarda sin levantar (flash_capi.cpp qe_start_begin `img_cnt && ppb && nstage!=ng`, histórico a9ab0bc; hoy la puerta es `flash_capi.cpp:3966-3968`), no un hueco arquitectónico: el transporte mode B ya llevaba las filas de imagen (SrvJob.dev/r3, set_rope_chunk por worker en srv_run, tabla de imágenes pinned compartida, fan-out a todos los rangos por FE::run); auditoría de carreras/dimensionado (tabla/quiesce, mmtab CHECK, M-RoPE slot-keyed, prefijo/archivo mueve KV no embeddings, concurrencia modo B) dio los cinco frentes SEGURO-por-lectura (brief completo local://pptp-img-brief.md). Implementación: rama qe-pptp-img @ 2a80db2 = fork/int8-r3-pr4-kvpp e83929c + fix loader (cherry 5f831a9 → fe76e48) + switch QE_PPTP_IMG en las DOS capas a la vez (predicado puro `flash_pp::pptp_image_refused` en `pp_plan.h:707`; puerta env `server/engine.py:206-210`; default = comportamiento anterior bit a bit; tabla de verdad en `tests/qfn_pp_plan_unit.cpp:244-264`; ctest 11/11 en build rig CPU). Despliegue en la ventana PP3xTP2 (lanzador QEngine-PP3TP2-VISION.sh modo QE6_CAND monta .so+engine.py candidatos + QE_PPTP_IMG=1 + --vision-device cuda:2; montajes bajo /home/cristian/qe-int8-split/pptp-img/, rollback una línea en FLIP.md). Evidencia post-flip (probes-20261120T084141Z): banner 2a80db2, vision encoder on cuda:2, cero --vision ignored, imagen real codificada (prompt_tokens 1463 ≈ 1390 de visión vs 70 pre-flip), golden determinista describiendo la captura, 3 concurrentes sin watchdog/waited, RSS +51 MB, prefijo cached 1448/1463, MTP 3.15. Caída total 9.5 min en 3 intentos (el 1º rollback: faltaba montar el engine.py candidato — la imagen lleva el suyo incondicional). PENDIENTE: QE_PPTP_IMG sigue opt-in; PR de la puerta sobre la rama kvpp del mantenedor cuando #27/#29/#30/#5 se fusionen (main aún no arranca FLASH_KV_PP); oro numérico pptp-vs-tp (mismos vectores que TP/PP) queda como gate de calidad pendiente — probes miden coherencia, no cos-vs-oro.

---

## (d) Risks

1. **ViT VRAM placement is wrong-by-default for PP3TP2.** `server/app.py:1018`: `dev = args.vision_device or f"cuda:{len(args.devices.split(',')) - 1}"` — a torch *ordinal* computed from the **argv `--devices` list** (soak: `0,1,2,3,4,5`), while the engine's actual order comes from `QE_DEVICES=3,2,5,4,0,1`; under PCI-order enumeration the default lands deterministically on the **highest physical GPU**, i.e. stage 3 under `FLASH_PP_MAP=0,1|2,3|4,5` — which also carries lm_head/MTP. It loads **before the engine exists** (`server/app.py:1015-1016`, deliberate for KV planning) and **before the capability check** (`server/app.py:1037-1040`): under pptp refusal the encoder + its init warmup peak (one max-pixels `encode()` at construction, `server/vision.py:96-99`) stay reserved in torch's pool → wasted ~0.6 GB weights + activation pool on the worst stage → smaller expert-cache/KV plan. Mitigations: `QE_VISION_STREAM=1` (default for `qwen4_exp`, `server/vision.py:63-68`), explicit `--vision-device` (`server/app.py:3707`), skip the load when `FLASH_PAR=pptp` says it'll be refused, lower `--max-image-pixels` (4 MPix default; 1 token / 32×32 px).
2. **Host-RAM, not only VRAM, is the M3 squeeze.** Rig has **125.6 GiB total (maintainer: 128 GB)** and the soak's boot-time host plan (`/api/stats host_memory` on the metrics port) spends it on purpose: ngram pin 51.8 + experts 19.9 + KV-RAM 14.2 (1,048,576 tokens) + server base 6.0 + buffers 1.3 = **85.9 pinned at start**, plus archive ≤12 and prefix 8, leaving an explicit `reserve_gb` 10.8 — today's `MemAvailable` 12.4 GB is that reserve, by design, not drift. Vision adds pinned host memory: encoder streamed blocks ~0.6 GB (`server/vision.py:96-101`), the CPU embedding cache capped at `QE_VISION_CACHE_MB` = 2 GB default, and per-image table rows ~20 MB per 4-MPix image with growth doubling the allocation (`src/flash/flash_capi.cpp:4180-4184`) — order 3-4 GB, inside the reserve; the `QE_HOST_BASE_GB` = 6 already counts "Python, vision encoder, CUDA" (`docs/advanced.md:534`). Archive stays **12 GB (maintainer decision 2026-11-19, no increase)**; if pressure ever appears, `qe_mem_guard` (TIER 5, wired `server/engine.py:531-534`) returns archive below MemAvailable − margin, and the cheap fallbacks are `QE_VISION_CACHE_MB` down, `FLASH_KV_RAM_TOKENS`/`FLASH_PREFIX_GB` down. Check pinned headroom in M2/M3 (the new container's own `host_memory` block), not just nvidia-smi.
3. **pptp vision-disable is in two layers** (engine `src/flash/flash_capi.cpp:3948-3951`, server `server/engine.py:206-208`). Flipping one without the other gives a silent server-side refusal or an engine `BAD_INPUT` mid-traffic. M3a flips both in one change and extends `tests/test_vision_server.py` to the pptp mode.
4. **Build/branch divergence** (b): deployed = `2d2fca17…` (1.3.6, KV_PP semantics differ from this tree); worktree = refuses the target config at boot. Results measured on the deployed binary do not transfer to the tree being changed until **M3.0** lands.
5. **Checkpoint sidecar gap** (`processor_config.json`, `model.safetensors.index.json`): vision crashes at `VisionEncoder.__init__` and at `AutoProcessor` before any useful error. Loader fix in-tree (M1.1/M1.2) is the durable answer; do not hand-write into `/Proyectos/QEngine/models/…` without maintainer sign-off.
6. **Prefix reuse keyed on content-derived ids has a silent collision mode.** ids are `IMG_TOKEN | ((digest[:4]_le + j) & (IMG_TOKEN-1))` (`server/vision.py:278-280`); the engine and archive treat them as content truth. Two images whose digest-derived windows overlap produce identical row ids → **wrong KV blocks reused, no error**. Also a tokenizer with ids ≥ `1<<30`, or a client pre-substituting `248056`, breaks the separation silently (`src/flash/flash.h:79-80`). Assert both in M1.
7. **Multimodal archive/multi-turn contract is unstated.** Restore copies KV and never re-embeds; every re-prefill (disk fallback, partial reuse past the match point) re-reads `e->img`, which exists only because the server **re-encodes every image on every turn** (`server/app.py:1263-1277`). A client that drops image parts in later turns leaves plain `248056` text ids (valid, < VOCAB) where history had image rows → silent quality loss, not a refusal. M2 addition 6 pins this behaviour down.
8. **Image prompts never join shared prefills** (`src/flash/flash_capi.cpp:2529,4411,4491`, scheduler mirror `server/app.py:829-833`): M2/M3 "batching" only ever exercises the solo path; concurrency proof = two solo image prefills in flight sharing the growable table. The pipelined-image question is deferred scope of M3a step 2.
9. **Graph replay × image table untested**: safe by construction (pointer symbols, updates outside capture, `src/flash/flash.cu:7640-7643`) but nothing proves byte-stability of a graph-cached image prefill/decode — M2 addition 4 (`FLASH_GRAPH=0/1` byte-equal).
10. **Grammar × vision never combined**: constrained and image prompts both leave the shared batch; `TokenLookup` substitutes `IMAGE_PAD` (`server/app.py:990-992,2298`). Plausible, unproven — M2 addition 5.
11. **Zero CPU coverage of the mm C path** (`tests/mock_engine.c` lacks `qe_start_mm`): server-side mm branches are unreachable in mock tests, so M1 cannot catch C-side regressions; keep M2 as the first real gate.
12. **Rig discipline:** never stop/restart running containers (soak holds all 6 cards — M2 needs an agreed window, not a card subset), never touch `/home/cristian/Escritorio` scripts, never mutate `int8-r3-*`/`exp/*` branches (M3.0 branches *off* this one); no push, no PR until told.

---

## Evidence log (v2)

- Rig reads (ssh, read-only): model dir listing; safetensors headers via python `struct`; manifest walk; `docker inspect qengine-soak` (env, Cmd, labels incl. revision `2d2fca176cc8e68fd95345740b18527f87ee5939`); `docker exec` `CDLL` symbol probe of `/app/build/libqflash.so` (all three symbols exported) and `grep` of container `/app/server/engine.py` (pptp caps 206-208); `/home/cristian/qe-int8-split/tp2pp3-deploy-20261119T195026Z/` deploy logs; log sweep for `vision encoder on` (0 hits on INT8); `/health` 200.
- Worktree reads: as v1 plus `src/flash/flash_capi.cpp:2529,2963-2969,3457,4409-4424,4489-4493`, `src/flash/flash_kernels.cuh:142`, `server/app.py:829-833,990-992,1032-1034,1263-1277,2298`, `docs/advanced.md:208-232,534`, `tests/test_vision_ref.py:29`, `tests/test_vision_server.py:97-113`, `tests/mock_engine.c`.
- Audit: independent subagent pass re-verifying all v1 citations (verdicts: 2 corrections — token-embedding dtype wording, FLASH_KV_PP evidence chain — 1 refinement (worst-stage placement), plus the M3.0/acceptance-criteria rework adopted here). `git cat-file` of the deployed revision: absent from this clone.
