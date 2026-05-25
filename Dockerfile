# 1. Base Image: NVIDIA's official CUDA 12.8 environment (with nvcc built-in)
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

# 2. Prevent interactive prompts during apt installations
ENV DEBIAN_FRONTEND=noninteractive

# 3. Install core system dependencies and C++ headers
# (libsparsehash-dev perfectly replaces the Conda sparsehash package)
RUN apt-get update && apt-get install -y \
    git \
    wget \
    build-essential \
    python3-dev \
    python3-pip \
    python3-venv \
    ninja-build \
    libsparsehash-dev \
    && rm -rf /var/lib/apt/lists/*

# 4. Create and activate a clean Python virtual environment
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# 5. Lock in the absolute compiler and GPU paths for the RTX 5090
ENV CUDA_HOME=/usr/local/cuda
ENV MAX_JOBS=16
ENV NVCC_THREADS=4
ENV FORCE_CUDA=1
# ENV USE_NINJA=0
# Force compile for Hopper (9.0) and Blackwell (12.0)
# ENV TORCH_CUDA_ARCH_LIST="9.0;12.0"
ENV TORCH_CUDA_ARCH_LIST="12.0"
ENV FLASH_ATTENTION_FORCE_BUILD="TRUE"

# 6. Upgrade Pip and install the PyTorch 12.8 Nightly
RUN pip install --upgrade pip setuptools wheel && \
    pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# 7. Compile PyG Native Extensions
RUN pip install torch-scatter torch-sparse torch-cluster \
    --no-binary torch-scatter,torch-sparse,torch-cluster \
    --no-build-isolation

# ENV MAX_JOBS=2
ENV MAX_JOBS=4
ENV NVCC_THREADS=2

# 8. Compile Flash-Attention natively
RUN git clone https://github.com/Dao-AILab/flash-attention.git /tmp/flash-attention && \
    cd /tmp/flash-attention && \
    git checkout 0409f9adcbdebff6cc19eb95f370d40e896980bc && \
    pip install . --no-build-isolation && \
    rm -rf /tmp/flash-attention

# 9. Install the remaining pip packages
RUN pip install \
    transformers==4.50.1 \
    torch-geometric \
    spconv-cu124 \
    "git+https://github.com/openai/CLIP.git" \
    numba==0.61.2 \
    h5py \
    pyyaml \
    tensorboard \
    tensorboardx \
    wandb \
    yapf \
    addict \
    einops==0.8.1 \
    scipy==1.15.2 \
    plyfile==1.1 \
    termcolor \
    timm \
    ftfy \
    regex \
    tqdm \
    matplotlib==3.10.3 \
    black \
    open3d==0.19.0 \
    sharedarray==3.2.4

# 10. Set the default working directory
WORKDIR /workspace