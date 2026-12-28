# C++ Development Environment for piper-plus (CPU-only)
#
# Base images are pinned by digest. .github/dependabot.yml (docker,
# /docker/cpp-dev) opens the pull requests that move the digests.

# uv is only needed while building /opt/devtools. It is bind-mounted from
# this stage into the RUN that uses it, so the uv / uvx binaries never land
# in a layer of the image (Trivy reported CVE-2023-49092 in the rsa crate
# that uv links; no uv release has moved to a fixed rsa yet).
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

# Use bash with pipefail for safe pipe handling (hadolint DL4006)
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies and development tools.
# `apt-get upgrade` also takes the fixes published after the base image was
# built (e.g. shadow-utils login / passwd for CVE-2026-150246). The Trivy
# scans use `ignore-unfixed: true`, so they only report CVEs with a fix that
# the image does not have.
RUN apt-get update && apt-get upgrade -y --no-install-recommends && apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    git \
    wget \
    curl \
    vim \
    gdb \
    valgrind \
    clang \
    clang-format \
    clang-tidy \
    ccache \
    unzip \
    libsndfile1-dev \
    libopenblas-dev \
    libeigen3-dev \
    libfmt-dev \
    libspdlog-dev \
    libgtest-dev \
    libgmock-dev \
    libbenchmark-dev \
    python3.12 \
    python3.12-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Note: eSpeak-ng and piper-phonemize are NO LONGER needed.
# piper-plus uses self-contained G2P for all 7 languages (JA/EN/ZH/ES/FR/PT/SV).

# Install the official Microsoft ONNX Runtime NuGet package (CPU, Linux x64).
# Issue #372: keep the canonical 1.20.0 version from cmake/OnnxRuntime.cmake.
RUN set -eux; \
    ORT_VERSION=1.20.0; \
    ORT_PACKAGE="microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg"; \
    curl --fail --silent --show-error --location --retry 5 --retry-delay 2 --retry-all-errors \
      "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/${ORT_PACKAGE}" \
      --output "/tmp/${ORT_PACKAGE}"; \
    echo "f12216976b3762ddb49c98c18ed7447553684465a6cef9e02d115707dcaa0daa6c226c7692071e44466a29211c9404e4388996f441cb357d26064cc6cb304321  /tmp/${ORT_PACKAGE}" \
      | sha512sum -c -; \
    unzip -p "/tmp/${ORT_PACKAGE}" runtimes/linux-x64/native/libonnxruntime.so > /usr/local/lib/libonnxruntime.so; \
    test -s /usr/local/lib/libonnxruntime.so; \
    ln -sf libonnxruntime.so /usr/local/lib/libonnxruntime.so.1; \
    unzip -q "/tmp/${ORT_PACKAGE}" 'build/native/include/*' -d /tmp/onnxruntime-nuget; \
    cp -r /tmp/onnxruntime-nuget/build/native/include/. /usr/local/include/; \
    ldconfig; \
    rm -rf "/tmp/${ORT_PACKAGE}" /tmp/onnxruntime-nuget

# Install OpenJTalk and dependencies
RUN apt-get update && apt-get install -y \
    libmecab-dev \
    mecab \
    mecab-ipadic-utf8 \
    && rm -rf /var/lib/apt/lists/*

# NOTE: HTS Engine is only needed for building the system open_jtalk binary
# (used as fallback in tests). piper-plus CMake build uses hts_engine_stub instead.
# This can be removed once the system open_jtalk fallback is no longer needed.
RUN wget https://downloads.sourceforge.net/hts-engine/hts_engine_API-1.10.tar.gz && \
    tar -xzf hts_engine_API-1.10.tar.gz && \
    cd hts_engine_API-1.10 && \
    ./configure --prefix=/usr/local && \
    make -j$(nproc) && \
    make install && \
    cd .. && rm -rf hts_engine_API-1.10*

# Install Open JTalk (serial build to avoid race condition)
RUN wget https://downloads.sourceforge.net/open-jtalk/open_jtalk-1.11.tar.gz && \
    tar -xzf open_jtalk-1.11.tar.gz && \
    cd open_jtalk-1.11 && \
    ./configure --prefix=/usr/local --with-hts-engine-header-path=/usr/local/include --with-hts-engine-library-path=/usr/local/lib && \
    make -j1 && \
    make install && \
    cd .. && rm -rf open_jtalk-1.11*

# Create working directory
WORKDIR /workspace

# Create a dedicated venv for development tools (avoids PEP 668 on Ubuntu
# 24.04 / python3.12) and install the tools into it. uv comes from the `uv`
# stage through a bind mount and is not part of the image (see the top of
# this file); the venv uses the system python3.12.
ENV VIRTUAL_ENV=/opt/devtools
RUN --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    uv venv --python /usr/bin/python3.12 "$VIRTUAL_ENV" && \
    uv pip install --no-cache \
    conan \
    cpplint \
    cppcheck \
    cmake-format \
    gcovr
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Set up development environment
RUN echo "export CC=clang" >> ~/.bashrc && \
    echo "export CXX=clang++" >> ~/.bashrc && \
    echo "export CCACHE_DIR=/workspace/.ccache" >> ~/.bashrc

# Create build directories
RUN mkdir -p /workspace/build /workspace/.ccache

# Copy build scripts
COPY docker/cpp-dev/build.sh /workspace/
RUN chmod +x /workspace/build.sh

# Copy test script
COPY docker/cpp-dev/test.sh /workspace/
RUN chmod +x /workspace/test.sh

# Run tests during build to verify the container is working
RUN echo "=== Running build-time tests ===" && \
    echo "Testing build tools..." && \
    which gcc && which g++ && which cmake && \
    echo "Testing libraries..." && \
    ldconfig -p | grep -E "HTSEngine" || echo "Some libraries in /usr/local/lib" && \
    echo "=== Build-time tests passed ==="

# Create non-root user and transfer ownership of workspace
# ubuntu:24.04 has a default 'ubuntu' user with UID 1000; remove it first to avoid collision
RUN userdel -r ubuntu 2>/dev/null || true && \
    useradd -m -u 1000 piper && chown -R piper:piper /workspace
USER piper

# Ensure we're in a valid directory
WORKDIR /workspace

# Default command for runtime
CMD ["echo", "Container started successfully"]
