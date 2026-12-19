# Training controllers in simulation (ml/impedance, ml/lego): the same environment on any
# Linux PC or WSL, with or without an NVIDIA GPU. The repository is not copied in: it is
# mounted at /obot, so the image only changes when these packages do.
#
#   docker/learn/run.sh                      # a shell in the container
#   docker/learn/run.sh python train.py --space joint --out /data/impedance/joint1
#
# The PyTorch wheel carries its own CUDA; the host needs only the NVIDIA driver and the
# NVIDIA Container Toolkit (docker run --gpus all). Blackwell cards (RTX 50xx) need a
# wheel built for CUDA 12.8 or later, which the default PyPI wheel has been since 2.7.
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libglib2.0-0 openssh-client rsync git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir \
        "numpy>=2.2" "mujoco>=3.3" "torch>=2.7" "onnx>=1.17" "onnxruntime>=1.20" \
        manifold3d pillow pytest tensorboard
# GPU simulation of the same MJCF model (MuJoCo Warp), for when the CPU simulation is too slow.
RUN pip install --no-cache-dir mujoco-warp || echo "mujoco-warp not installed"

ENV MUJOCO_GL=egl PYTHONUNBUFFERED=1
WORKDIR /obot/ml/impedance
