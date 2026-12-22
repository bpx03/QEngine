# Mistral 5 Flash engine (`NemoChonk-Flash-422B-A24B-Preview`, 1–12 GPUs TP + host RAM MoE)

Tensor-parallel engine over arbitrary `1..12` NVIDIA GPUs (including odd counts such as `TP=3` and heterogeneous splits
via `M5_TP_GROUPS`), loading Mistral's official SafeTensors checkpoint directly without conversion:
- **Architecture:** 92 layers (53 fused blocks: 40 recurrent GDP with 40 heads + 3 Householder writes, 13 sparse DSA MQA
  with 32 Q heads / 1 KV head / 8 indexer heads selecting top-2,048 rows; 37 MoE layers with 512 routed MXFP4 experts
  top-10 + shared expert, 15 dense FFNs, 1-layer MoE MTP drafter; 3 wide residual streams; 1,048,576 native context).
- **Precision:** Native MXFP4 routed experts (`206.4 GiB`, unpacked directly to BF16 Tensor Cores on GPU; lossless 15-bit
  INT16 `vpmaddwd` activations on the CPU lane, `M5_CPU_FP32=1` for FP32 reference); load-time W8A16 INT8 group-128 trunk
  (`M5_INT8=1` default, `M5_INT8=0` pure BF16); native BF16 KV cache, indexer keys, routers, norms, and 30L Pixtral vision.
- **Namespace:** `m5` (C API symbols `m5c_*`). Isolated from Mistral 5 Nano (`src/models/mistral5/`).

## Layout

| File | Role |
|---|---|
| `engine.h` | Model constants (`D=5632`, `NE=512`, `TOPK=10`, `VOCAB=262144`), `Config`, public `m5::` API, kernel decls |
| `engine.cu` | Checkpoint loader (`../../common/load_safetensors.h`), dynamic CUDA VMM expert pool (zero `-lcuda`), P2P probe + rollback, TP collectives, forward/prefill/decode, `vram_lend`, RAM + NVMe `.m5k` archive |
| `attention.h`, `attention.cu` | Unified 1M BF16 KV cache + tiered lazy line cache + DSA tensor-core indexer + 4-split prefill MQA + windowed MTP attention (`M5_MTP_WIN=1`) |
| `kernels.cu` | Wide residual streams, serial + chunkwise-32 TF32/FP32 GDP scan (`M5_GDP_CHUNK=1`), rollback, RMSNorm/LayerNorm, GPU logit stats/candidates, all-reduce |
| `moe.h`, `moe.cu` | MXFP4 tensor-core MoE decode/prefill, column-major `W2_COL` relayout & coalesced dequant, GPU PCIe UVA fallback (`--no-cpu-lane`) |
| `format_w8.h`, `format_w8.cu` | Load-time W8A16 INT8 group-128 quantization, dequant, MMA/GEMV kernels |
| `tier_lane.h`, `tier_lane.cpp` | Portable baseline x86-64 CPU expert lane (`-mtune=generic`, per-function AVX2/FMA/F16C + CPUID dispatch + scalar fallback), column-major zero-skipping `W2_COL` (`M5_W2_COL=1`) with software prefetch, topology-aware core pinning (cgroup, SMT dedup, L3/CCD striping, Intel P+E separation, shared-core spin auto-disable) |
| `drafter.cpp` | MTP speculative decoding, adaptive `M5_DF_OPT=1` marginal-cost pruning, host-side 4-gram prompt lookup (`M5_LOOKUP=1`), zero-copy GPU-candidate `top_k`/`top_p`/`min_p` speculative sampling |
| `kv_disk.h` | TP-independent persistent `.m5k` NVMe KV + GDP conversation cache with 4-lane checksums |
| `capi.cpp` | C API (`libqm5flash.so`) consumed by `server/m5flash_engine.py` |
| `main.cpp` | Standalone CLI runner (`m5flash_run`) with greedy/speculative sweep, verify, and restore tests |
| `CMakeLists.txt`, `build.sh` | Build recipes producing `build_mistral5_flash/libqm5flash.so` and `build_mistral5_flash/m5flash_run` |

## Build & Verification

```bash
# Build portable multi-arch library + CLI (default: host GPU + sm_86; override with CUDA_ARCH="80;86;89;90")
bash src/models/mistral5_flash/build.sh
# Or via CMake:
cmake -B build -G Ninja && cmake --build build --target m5flash_run qm5flash

# Offline CPU / ISA / Disk / Server tests (no GPU or model needed):
ctest --test-dir build -R 'mistral5_flash' --output-on-failure
M5_CPU_ISA=scalar ./build/mistral5_flash_topo_unit
python3 tests/test_mistral5_flash_profile.py

# Live GPU parity & speed sweep (on NemoChonk-Flash-422B-A24B-Preview):
M5_DF_OPT=1 M5_CLI_SPEC="0,1,3" build_mistral5_flash/m5flash_run /path/to/NemoChonk-Flash-422B-A24B-Preview --ctx 65536 --chunk 8192 --gen 150 --tokens "1,3,..."
```

## Key Env Knobs

- **Trunk, prefill & decode:** `M5_INT8=1|0`, `M5_W2_COL=1|0`, `M5_GDP_CHUNK=1|0`, `M5_MTP_WIN=1|0`, `M5_LOOKUP=1|0` (`M5_LK_MIN`, `M5_LK_HI`, `M5_LK_MAX`), `M5_SPEC=0..3`, `M5_SPEC_TAU`, `M5_DF_OPT=1|0`
- **CPU lane & ISA:** `M5_CPU_LANE=auto|0|1`, `M5_CPU_ISA=auto|avx2|scalar`, `M5_CPU_FP32=0|1`, `M5_CPU_THREADS`, `M5_OS_CPUS`, `M5_CPU_SMT=0|1`, `M5_CPU_ECORES=0|1`, `M5_CPU_SPIN_US`
- **Multi-GPU & memory:** `M5_TP_GROUPS`, `M5_NOP2P=0|1`, `M5_KV_RAM=auto|ram|vram`, `M5_NUMA_INTERLEAVE=1|0`, `M5_RAM_FLOOR_GIB`
- **Archives & checks:** `M5_ARCHIVE_GIB`, `M5_DISK_CACHE`, `M5_DISK_CACHE_GB`, `M5_DISK_EAGER`, `M5_CHECK_POOL=0|1|2`, `M5_CPU_VERIFY=0|1`
