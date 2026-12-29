# Qwen4-35B-A3B with Docker Compose

QEngine Qwen4-35B-A3B on `ghcr.io/bpx03/qengine:2.7.2-vision`. One service, one model, the model mounted read-only from the host.

## Requirements

1 x 24 GB card, or 2 cards (the default on two cards is tensor parallel decode). Download about 46 GB. Host RAM: 32 GB, 64 GB recommended. The host also needs an NVIDIA driver with CUDA 13.1 support and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

## 1. Download the model first

The image does not include any weights. Install the Hugging Face CLI once:

```bash
pip install -U "huggingface_hub[cli]"
```

Then download the checkpoint into a `models/` folder next to this README:

```bash
hf download bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine --exclude "qengine-assets/*" \
  --local-dir models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine
```

The example uses the recommended A-KF checkpoint. The `--exclude` skips the `qengine-assets/` folder, which is only needed for converting your own models. This example uses the `vision` image and `--vision 1` for image input; drop both to use the plain `2.7.2` image for text only. With three cards of 22 GB or more, the server instead runs a two-card engine plus a one-card replica behind one port; set `QE_GPUS=0,1,2` for that, or `QE_GPUS=0,1` to keep the two-card setup.

## 2. Start

```bash
cp .env.example .env   # optional: the defaults in docker-compose.yml work as they are
docker compose up -d
docker compose logs -f
```

The first start takes longer (GEMM tuning is cached in the `qengine-qwen4-35b-a3b-cache` volume after that). The API listens on http://127.0.0.1:8080 by default, the monitoring dashboard on http://127.0.0.1:9393.

```bash
curl http://127.0.0.1:8080/v1/models
```

To stop: `docker compose down`. The cache volume and the downloaded model are kept.
