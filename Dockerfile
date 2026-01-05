# Build stage — install dependencies & cache model
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace

# Install system dependencies (minimal set)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

# Copy and install Python dependencies
COPY requirements.txt /workspace/

# Install torch with CUDA support first (largest packages)
RUN uv pip install --system --no-cache \
    torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
RUN uv pip install --system --no-cache -r requirements.txt
    
# Clean up leftover unneeded files
RUN find /usr/local/lib/python3.10/dist-packages -type d -name "tests" -exec rm -rf {} + \
    && find /usr/local/lib/python3.10/dist-packages -name "*.pyc" -delete \
    && find /usr/local/lib/python3.10/dist-packages -name "__pycache__" -type d -exec rm -rf {} +

# Runtime stage — minimal image for inference
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Install only runtime dependencies (minimal set, no dev packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

RUN ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /workspace

# Copy installed Python packages from builder
COPY --from=builder /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages

# Copy your model weights & application code
COPY main.py /workspace/
COPY publaynet_best.pt /workspace/publaynet_best.pt
COPY models/doclayout_yolo_runner.py /workspace/models/
COPY utils/preprocessor.py /workspace/utils/
COPY utils/evaluator.py /workspace/utils/
COPY utils/saver.py /workspace/utils/

RUN mkdir -p /workspace/models /workspace/utils /workspace/input /workspace/output \
    && touch /workspace/models/__init__.py \
    && touch /workspace/utils/__init__.py \
    && chmod -R 755 /workspace

ENV INPUT_DIR=/input \
    OUTPUT_DIR=/output

ENTRYPOINT ["python", "main.py"]
CMD ["-d", "/workspace/input", "--doclayoutmodel", "/workspace/publaynet_best.pt", "--output_dir", "/workspace/output"]
