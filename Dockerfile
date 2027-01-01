# syntax=docker/dockerfile:1
# Multi-stage images for hybrid-classifier (hc).
#
#   CPU image (any host, cloud CPU VM):
#     docker build --target cpu -t hc:cpu .
#   CUDA image (NVIDIA GPU host or cloud GPU VM on AWS, GCP, or Azure):
#     docker build --target cuda -t hc:cuda .
#
# Each container writes its own run bundles; copy them out and merge them with
# hc collate (see README "Docker images").

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

ARG HC_EXTRAS=""

WORKDIR /app

# install the package from the source tree; HC_EXTRAS selects optional extras,
# for example --build-arg HC_EXTRAS=sentence-transformers
COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY src ./src
COPY examples ./examples
RUN python -m pip install --no-cache-dir ".${HC_EXTRAS:+[${HC_EXTRAS}]}"

# run as an unprivileged user; /work is the mounted working directory
RUN useradd --create-home --uid 10001 hc \
    && mkdir -p /work \
    && chown hc:hc /work
USER hc
WORKDIR /work

EXPOSE 8765

ENTRYPOINT ["hc"]
CMD ["--help"]


# CPU target: slim Python image, no GPU libraries.
FROM base AS cpu


# CUDA target: NVIDIA CUDA runtime for GPU embedding and training.
# The NVIDIA container toolkit (--gpus all) exposes the GPU inside the container.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS cuda

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

ARG HC_EXTRAS=""

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY src ./src
COPY examples ./examples
RUN python3 -m pip install --no-cache-dir ".${HC_EXTRAS:+[${HC_EXTRAS}]}"

RUN useradd --create-home --uid 10001 hc \
    && mkdir -p /work \
    && chown hc:hc /work
USER hc
WORKDIR /work

EXPOSE 8765

ENTRYPOINT ["hc"]
CMD ["--help"]

# Slim offline-pubkey artifactd target: installs only standalone hc-runtime
# (zero hybrid-classifier training stack, no PyTorch, no TensorRT).
# Mount /etc/hc/keyring.json and /var/lib/hc/bundle read-only at runtime.
FROM python:3.12-slim AS artifactd

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

ARG HC_RUNTIME_EXTRAS="signing"

WORKDIR /app

COPY src/hybrid_classifier/bundles ./src/hybrid_classifier/bundles
COPY runtime_pkg ./runtime_pkg
COPY tools/build_runtime_pkg.py ./tools/build_runtime_pkg.py
COPY tools/hc_gate.sh /usr/local/bin/hc_gate.sh
RUN python3 tools/build_runtime_pkg.py \
    && python -m pip install --no-cache-dir "./runtime_pkg${HC_RUNTIME_EXTRAS:+[${HC_RUNTIME_EXTRAS}]}" \
    && chmod +x /usr/local/bin/hc_gate.sh \
    && rm -rf /app/src /app/runtime_pkg /app/tools

RUN useradd --create-home --uid 10001 hc \
    && mkdir -p /etc/hc /var/lib/hc \
    && chown hc:hc /etc/hc /var/lib/hc
USER hc
WORKDIR /var/lib/hc

EXPOSE 8765

ENTRYPOINT ["hc-artifactd"]
CMD ["--bundle", "/var/lib/hc/bundle", "--keyring", "/etc/hc/keyring.json", "--host", "127.0.0.1", "--port", "8765"]
