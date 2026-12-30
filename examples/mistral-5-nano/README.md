# Mistral 5 Nano with Docker Compose

QEngine Mistral 5 Nano on `ghcr.io/bpx03/qengine:2.7.2-vision`. One service, one model, the model mounted read-only from the host.

## Requirements

Three 24 GB cards (one, two or four cards also work, with their own builds). Download about 59 GB. The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 \
  --local-dir models/Mistral-5-Nano
```

Mistral's own checkpoint, read as published, with no conversion. This example uses the `vision` image and `--vision 1` for image input; drop both to use the plain `2.7.2` image for text only. The server picks the engine build for the number of cards it gets, so `QE_GPUS=0`, `0,1` or `0,1,2,3` all work.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-mistral-5-nano-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
