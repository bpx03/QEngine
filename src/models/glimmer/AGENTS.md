# Muse Glimmer 1.5 engine (glimmer): agent notes

Meta Muse Glimmer 1.5 (30B dense VLM text decoder, `fractional_q4` g256 QAT checkpoint `meta-models/Muse-Glimmer-1.5-30B-INT4`)
on 1-2 x NVIDIA GPUs (sm_86+), tensor parallel over Q/KV/gate/o/MLP/lm_head.

- Architecture: 52 dense layers (`[SWA-2048 w/ RoPE theta=500K, SWA, SWA, Global w/ NoPE] x 13`), `H = 6656`,
  `I = 19968`, `32 Q / 2 KV` heads (`head_dim = 128`, GQA 16:1 → `16 Q / 1 KV` per GPU on TP2), weightless FP32
  QK-RMSNorm + `qk_scale_factor = 3.87`, elementwise sigmoid attention output gate (`gate_proj`), 4 sandwich RMSNorms
  with `+1` weight offset (`rms_norm_eps = 1e-5`, `post_norm_eps = 1e-8`), scaleless embed RMSNorm,
  `output_multiplier` + `final_logit_softcapping = 20.0`.
- Linear kernels: custom coalesced `fractional_q4` g256 decode GEMV (`m <= 8`, fused SwiGLU for MLP), on-the-fly
  `FQ4 -> BF16` dequant + cuBLAS Tensor Core GEMM for prefill (`m > 8`).
- KV cache: BF16 (`39` fixed 2048-row circular SWA rings + `13` Global linear caches; ~6.66 KB/tok/GPU on TP2).

## Layout

| File | Holds |
|---|---|
| `config.h` | `Config` parsed from `config.json` / `generation_config.json` |
| `kernels.cuh` | `FQ4` pack/dequant/GEMV/GLU, scaleless embed norm, sandwich post-norm + add, `D=128` attn prep/decode/prefill + sigmoid gate, softcap + argmax/top-K |
| `engine.h`, `engine.cu` | `Engine`: multi-shard safetensors loader, TP1/TP2 NVLink P2P (with pinned host fallback), chunked prefill, safe SWA prefix reuse, greedy + top-k/top-p/min-p sampling |
| `capi.cpp` | QEngine C API (`server/qe_capi.h` Tiers 0, 1, 2) for `libqglimmer.so` |
| `main.cpp` | `glimmer_run` standalone CLI (`--dump-dir`, `--bench-pf`, `--gen`, `--temp`) |

## Build

```bash
PATH="/usr/local/cuda-13.5/bin:$PATH" cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=86
PATH="/usr/local/cuda-13.5/bin:$PATH" cmake --build build --target qglimmer glimmer_run
```

Outputs: `build/libqglimmer.so`, `build/glimmer_run`.

## Verification

- PyTorch oracle: `tools/glimmer_ref.py`
- Layer-by-layer comparison: `tools/glimmer_verify.py`
- Server format: `server/formats/muse_glimmer.py` (Muse Spark Open format: `to=self`, `to=commentary`, `to=user`, `<atem:function_calls>`)
