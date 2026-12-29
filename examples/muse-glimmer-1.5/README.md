# Muse Glimmer 1.5 with Docker Compose

QEngine Muse Glimmer 1.5 on `ghcr.io/bpx03/qengine:2.7.2`. One service, one model, the model mounted read-only from the host.

## Requirements

One 24 GB card, or two or three with 16 GB or more. Download about 17.8 GB in total (the model plus its assistant). The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf \
  --local-dir models/Muse-Glimmer-1.5-30B-INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 \
  --local-dir models/Muse-Glimmer-1.5-30B-INT4-assistant
```

The weights come from Meta (its own INT4 checkpoint, read as published), not from bpx03. Keep the two folders side by side: the server looks for the assistant in the model's folder name plus `-assistant`. Without it the model still works, but writes one token per step. The plain `2.7.2` image already handles images and videos for this model, so no `vision` image is needed. Requests use the model name `muse-glimmer-1.5-30b-qengine`.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-muse-glimmer-1.5-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
