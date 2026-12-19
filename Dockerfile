# syntax=docker/dockerfile:1

ARG RUNTIME_IMAGE=ubuntu:24.04
ARG ORT_VERSION=1.31.1
ARG ORT_FLAVOR=cpu

# -----------------------------------------------------------------------------
# Stage 1: Build pure-Rust `vieneu` binary + stage matching ONNX Runtime libs
# -----------------------------------------------------------------------------
FROM ubuntu:24.04 AS builder

ARG TARGETARCH
ARG ORT_VERSION=1.31.1
ARG ORT_FLAVOR=cpu

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup \
    PATH="/root/.cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gcc \
      libc6-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
       | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY assets ./assets

RUN cargo build --release --bin vieneu

# Pre-stage matching ONNX Runtime shared libraries (preserving .so symlinks)
RUN set -eu; \
    ARCH="${TARGETARCH:-$(uname -m)}"; \
    case "$ARCH" in \
      amd64|x86_64) ORT_ARCH="x64" ;; \
      arm64|aarch64) ORT_ARCH="aarch64" ;; \
      *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;; \
    esac; \
    case "${ORT_FLAVOR}" in \
      cpu|auto) ORT_ASSET="onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz" ;; \
      cuda12) \
        if [ "$ORT_ARCH" != "x64" ]; then echo "Prebuilt ORT CUDA requires amd64" >&2; exit 1; fi; \
        ORT_ASSET="onnxruntime-linux-x64-gpu_cuda12-${ORT_VERSION}.tgz" ;; \
      cuda13) \
        if [ "$ORT_ARCH" != "x64" ]; then echo "Prebuilt ORT CUDA requires amd64" >&2; exit 1; fi; \
        ORT_ASSET="onnxruntime-linux-x64-gpu_cuda13-${ORT_VERSION}.tgz" ;; \
      *) echo "Unsupported ORT_FLAVOR: ${ORT_FLAVOR} (use cpu|cuda12|cuda13)" >&2; exit 1 ;; \
    esac; \
    mkdir -p /tmp/ort /stage/runtime; \
    curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_ASSET}" -o /tmp/ort.tgz; \
    tar -xzf /tmp/ort.tgz -C /tmp/ort; \
    find /tmp/ort ! -path "*.dSYM*" ! -path "*/testdata/*" \( -type f -o -type l \) -name "*onnxruntime*.so*" -exec cp -P {} /stage/runtime/ \;; \
    rm -rf /tmp/ort /tmp/ort.tgz

# -----------------------------------------------------------------------------
# Stage 2: Minimal Ubuntu 24.04 (or NVIDIA CUDA/cuDNN) headless runtime image
# -----------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    VIENEU_HOME=/app \
    VIENEU_IDLE_TIMEOUT=20

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      ffmpeg \
      libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/assets /app/runtime /app/models /app/voices

COPY --from=builder /build/target/release/vieneu /usr/local/bin/vieneu
COPY --from=builder /build/assets/voices_v3_turbo.json /app/assets/voices_v3_turbo.json
COPY --from=builder /stage/runtime/ /app/runtime/

WORKDIR /app
EXPOSE 8080

# GET /health does NOT wake an idle-unloaded model (keeps idle RSS ~42 MB).
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["vieneu"]
CMD ["serve", "--auto-download", "--host", "0.0.0.0", "--port", "8080"]
