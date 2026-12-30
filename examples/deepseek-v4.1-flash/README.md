# DeepSeek-V4.1-Flash with Docker Compose

QEngine DeepSeek-V4.1-Flash on `ghcr.io/bpx03/qengine:2.7.2`. One service, one model, the model mounted read-only from the host.

## Requirements

Three 24 GB cards (compute capability 8.6 or 8.9) plus about 170 GB of host RAM. Download about 343.7 GB, on an NVMe drive (the Engram shards stay on disk and are read while a prompt is processed). Needs QEngine 2.5.0 or later; images and two cards need 2.7.1. The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download bpx03/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-QEngine --local-dir models/DeepSeek-V4.1-Flash-1214-QEngine
```

Keep `UD-IQ2_XXS/` and `dspark/` side by side inside the downloaded folder; `QE_MODEL` points at `UD-IQ2_XXS`. From a source checkout you can verify the set before starting with `python3 tools/dsv4/gguf_set.py check models/DeepSeek-V4.1-Flash-1214-QEngine`. This example is text only. Images need the vision weights fetched on the host plus the `vision` image and `--vision 1`; see the DeepSeek-V4.1-Flash model page.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-deepseek-v4.1-flash-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
