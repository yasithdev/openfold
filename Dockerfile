FROM nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04

# metainformation
LABEL org.opencontainers.image.version = "2.2.0"
LABEL org.opencontainers.image.authors = "OpenFold Team"
LABEL org.opencontainers.image.source = "https://github.com/aqlaboratory/openfold"
LABEL org.opencontainers.image.licenses = "Apache License 2.0"
LABEL org.opencontainers.image.base.name="docker.io/nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04"

RUN apt-get update && apt-get install -y curl git libxml2 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://pixi.sh/install.sh | bash
ENV PATH=/root/.pixi/bin:$PATH

WORKDIR /opt/openfold
COPY pixi.toml pixi.lock setup.py ./
COPY openfold ./openfold
COPY scripts ./scripts
COPY run_pretrained_openfold.py train_openfold.py ./

# CUTLASS is required to build the DeepSpeed Evoformer attention kernel
RUN git clone --branch v3.6.0 --depth 1 https://github.com/NVIDIA/cutlass /opt/cutlass
ENV CUTLASS_PATH=/opt/cutlass

RUN pixi install -e cuda && pixi run -e cuda resources
