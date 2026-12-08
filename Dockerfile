# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Build stage: resolve and install the Python dependencies into /app/.venv.
# Build tools, git and the uv download cache stay in this stage; only the
# finished virtualenv is copied into the runtime image.
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS builder

#   git         nemo-toolkit is installed from a pinned git commit
#   gcc         some dependencies build native extensions
#   curl, ca-certificates  downloads
RUN apt-get update && \
	apt-get install -y --no-install-recommends \
		ca-certificates \
		curl \
		gcc \
		git && \
	rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
	UV_LINK_MODE=copy \
	UV_NO_DEV=1 \
	UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Copy dependency files first for better caching. torch brings its own CUDA
# libraries. The cache mount keeps uv's wheel cache out of the image layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
	uv sync --frozen --no-install-project

# ---------------------------------------------------------------------------
# Runtime stage
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm

# Runtime dependencies:
#   ffmpeg      audio/video processing
#   gcc         Triton compiles NeMo's attention layer at the first diarization
#   libc6-dev   C headers and crt*.o that gcc needs (a recommendation of gcc,
#               so --no-install-recommends leaves it out)
#   libsndfile1 audio I/O for NeMo
#   ca-certificates  TLS to the backend and Hugging Face
# The Python headers (Python.h, needed together with gcc) are already part of
# the official python image. On a plain Debian/Ubuntu base add python3.12-dev.
# git and curl are only needed to build, so they are not installed here.
RUN apt-get update && \
	apt-get install -y --no-install-recommends \
		ca-certificates \
		ffmpeg \
		gcc \
		libc6-dev \
		libsndfile1 && \
	rm -rf /var/lib/apt/lists/*

# Unprivileged user. /data holds everything that should survive a restart:
# the Hugging Face and torch.hub (Silero VAD) model caches and the Triton
# kernel cache.
RUN useradd --create-home --uid 1000 worker && \
	mkdir -p /app /data && \
	chown worker:worker /app /data

USER worker
WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
	PYTHONUNBUFFERED=1 \
	HF_HOME=/data/huggingface \
	TORCH_HOME=/data/torch \
	TRITON_CACHE_DIR=/data/triton

# The venv has the same path as in the build stage, so its scripts and
# interpreter symlink keep working (same base image, same Python).
COPY --from=builder --chown=worker:worker /app/.venv /app/.venv

# Copy application files
COPY --chown=worker:worker main.py .
COPY --chown=worker:worker utils/ utils/

VOLUME /data

# Download the models once with:
#   docker run --rm --env-file .env -v scribe-data:/data scribe-worker python main.py --download
# The venv is on PATH, so nothing is re-synced when the container starts.
CMD ["python", "main.py", "--foreground"]
