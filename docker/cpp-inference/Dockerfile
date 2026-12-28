# Multi-stage build for C++ Inference Environment
#
# Base images are pinned by digest. .github/dependabot.yml (docker,
# /docker/cpp-inference) opens the pull requests that move the digests.

# Stage 1: Builder
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS builder

ENV DEBIAN_FRONTEND=noninteractive

# Install build dependencies
# C++ libraries (fmt, spdlog, OpenJTalk)
# are built automatically via CMake ExternalProject
# `apt-get upgrade` also takes the fixes published after the base image was
# built (e.g. shadow-utils login / passwd for CVE-2026-150246). The weekly
# Trivy scan of this stage (trivy-container-scan.yml scan-heavy) uses
# `ignore-unfixed: true`, so it only reports CVEs with a fix the image lacks.
RUN apt-get update && apt-get upgrade -y --no-install-recommends && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    wget \
    ninja-build \
    pkg-config \
    ca-certificates \
    autoconf automake libtool \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Copy build files and source code
COPY CMakeLists.txt VERSION LICENSE.md ./
COPY cmake/ cmake/
COPY src/cpp/ src/cpp/
# Phonemizer dictionaries (CMU English, Chinese pinyin) live with the
# Rust G2P crate so both Rust's include_bytes! and CMake's install rules
# read from a single source. cpp-inference doesn't compile the Rust crate,
# but cmake/Install.cmake still installs these JSONs to share/piper-plus/dicts/.
COPY src/rust/piper-plus-g2p/data/ src/rust/piper-plus-g2p/data/
COPY src/rust/piper-plus-g2p/THIRD_PARTY_LICENSES.md src/rust/piper-plus-g2p/THIRD_PARTY_LICENSES.md

# Build piper-plus (all C++ deps resolved via CMake ExternalProject)
RUN mkdir -p build && cd build && \
    cmake .. \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/install \
        -DBUILD_TESTS=OFF && \
    ninja -j$(nproc) && \
    ninja install

# Ensure OpenJTalk dictionary is present for Japanese TTS support.
# The CMake install may have already copied it from the build output.
# If not, download it explicitly so the runtime image is self-contained.
# The fallback takes the dictionary from the same pinned pyopenjtalk-plus
# post9 sdist as cmake/ExternalDeps.cmake (URL and SHA-256), the dictionary
# the Python runtime and the C++ auto-download use (#1075).
RUN if [ ! -s /install/share/open_jtalk/dic/sys.dic ]; then \
      echo "OpenJTalk dictionary not found in install prefix, downloading..." && \
      wget -q --tries=3 --waitretry=5 --timeout=60 -O /tmp/pyopenjtalk_plus.tar.gz \
        "https://files.pythonhosted.org/packages/1a/e7/03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/pyopenjtalk_plus-0.4.1.post9.tar.gz" && \
      printf '%s  %s\n' cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99 /tmp/pyopenjtalk_plus.tar.gz > /tmp/pyopenjtalk_plus.sha256 && \
      sha256sum -c /tmp/pyopenjtalk_plus.sha256 && \
      mkdir -p /install/share/open_jtalk/dic && \
      tar -xzf /tmp/pyopenjtalk_plus.tar.gz --strip-components 3 -C /install/share/open_jtalk/dic \
        pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary && \
      test -s /install/share/open_jtalk/dic/sys.dic && \
      rm -f /tmp/pyopenjtalk_plus.tar.gz && \
      echo "OpenJTalk dictionary installed successfully"; \
    else \
      echo "OpenJTalk dictionary already present at /install/share/open_jtalk/dic"; \
    fi

# Stage 2: Runtime (CPU only)
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

ENV DEBIAN_FRONTEND=noninteractive
ENV LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH

# Install minimal runtime dependencies (with `apt-get upgrade`, as in the
# builder stage: this is the stage that is published).
RUN apt-get update && apt-get upgrade -y --no-install-recommends && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy build artifacts from builder (includes CPU ONNX Runtime built via ExternalProject)
COPY --from=builder /install/ /usr/local/
RUN ldconfig

# Create directories
RUN mkdir -p /app/models /app/output /app/config

WORKDIR /app

# Copy entrypoint and test scripts
COPY docker/cpp-inference/entrypoint.sh /entrypoint.sh
COPY docker/cpp-inference/test.sh /test.sh
RUN chmod +x /entrypoint.sh /test.sh

# Verify installation
RUN piper-plus --version || echo "Piper not found, will be mounted at runtime"

# Verify OpenJTalk dictionary is available for Japanese TTS
RUN test -d /usr/local/share/open_jtalk/dic && \
    echo "OpenJTalk dictionary verified at /usr/local/share/open_jtalk/dic" || \
    echo "WARNING: OpenJTalk dictionary not found, Japanese TTS may not work"

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD piper-plus --version || exit 1

# Run as non-root user for security
# ubuntu:24.04 has a default 'ubuntu' user with UID 1000; remove it first to avoid collision
RUN userdel -r ubuntu 2>/dev/null || true && \
    useradd -m -u 1000 piper && \
    chown -R piper:piper /app
USER piper

ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]
