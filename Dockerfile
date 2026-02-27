# =============================================================================
# AnyPlace Inference - Jetson AGX Thor (JetPack 7.0 / L4T R38.2.2 / CUDA 13.0)
# =============================================================================
# Base: NVIDIA PyTorch container with PyTorch 2.8.0 + CUDA 13.0 pre-installed
FROM nvcr.io/nvidia/pytorch:25.08-py3

LABEL maintainer="inha-united-athome"
LABEL description="AnyPlace real-time object placement inference on Jetson Thor"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ---- System dependencies ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libusb-1.0-0 \
    libusb-1.0-0-dev \
    udev \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# ---- RealSense SDK (for pyrealsense2) ----
# Install librealsense2 from NVIDIA's apt or build from source
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && mkdir -p /etc/apt/keyrings \
    && curl -sSf https://librealsense.intel.com/Debian/librealsense.pgp \
       | tee /etc/apt/keyrings/librealsense.pgp > /dev/null \
    && echo "deb [signed-by=/etc/apt/keyrings/librealsense.pgp] \
       https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main" \
       | tee /etc/apt/sources.list.d/librealsense.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       librealsense2-dev \
       librealsense2-utils \
    || echo "RealSense apt repo not available for this arch, will build pyrealsense2 from pip" \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---- Python dependencies (install before copying source for layer caching) ----
COPY base_requirements.txt requirements.txt ./

# Install base + project requirements
# Pin numpy<2 to match PyTorch's compiled numpy version
RUN pip install --no-cache-dir \
    cython \
    "numpy<2" \
    scipy \
    pybullet \
    wandb

RUN pip install --no-cache-dir \
    cffi \
    meshcat \
    urdfpy \
    healpy \
    trimesh \
    rtree \
    networkx \
    yacs \
    tensorboard \
    easydict \
    ninja \
    future \
    pillow \
    PyYAML \
    pandas \
    configargparse \
    ipython \
    tqdm \
    opencv-python-headless

# open3d - aarch64 wheel
RUN pip install --no-cache-dir open3d || \
    pip install --no-cache-dir open3d-cpu || \
    echo "Warning: open3d not available for aarch64, some features may be limited"

# SAM (Segment Anything Model)
RUN pip install --no-cache-dir git+https://github.com/facebookresearch/segment-anything.git

# Transformers + bitsandbytes for Molmo VLM (4-bit quantized)
# Pin transformers<5 for cyan2k/molmo-7B-D-bnb-4bit compatibility
RUN pip install --no-cache-dir \
    "transformers>=4.45,<5" \
    accelerate \
    bitsandbytes \
    einops \
    sentencepiece \
    protobuf

# tensorflow for Molmo VLM (aarch64: use 'tensorflow', not 'tensorflow-cpu')
RUN pip install --no-cache-dir tensorflow || \
    echo "Warning: tensorflow install failed, Molmo VLM may not work"

# pyrealsense2 - mount from host at runtime (aarch64 pip package not available)
# Host mount: -v /usr/local/lib/python3.12/dist-packages/pyrealsense2:/usr/local/lib/python3.12/dist-packages/pyrealsense2:ro
# Host mount: -v /usr/local/lib/librealsense2.so.2.56:/usr/local/lib/librealsense2.so.2.56:ro

# Force numpy<2 to match PyTorch's compiled version (other deps may have upgraded it)
RUN pip install --no-cache-dir --force-reinstall "numpy<2"

# ---- Copy project source ----
COPY . /app/

# Skip setup.py (designed for full AnyPlace repo with Cython extensions)
# anyplace_inference is a standalone package, just add to PYTHONPATH
ENV PYTHONPATH="/app"

# ---- Environment variables ----
ENV ANYPLACE_SOURCE_DIR=/app/anyplace
ENV ANYPLACE_DATA_DIR=/app/data

# ---- SAM weights directory ----
RUN mkdir -p /app/sam_weights /app/data

# ---- Default entrypoint ----
# Use bash so users can run interactively or specify a command
ENTRYPOINT ["/bin/bash"]
