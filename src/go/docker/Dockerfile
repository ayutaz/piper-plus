# ============================================================
# Stage 1: Build OpenJTalk static library + Go binary
# Uses Debian-based golang image for glibc compatibility with
# ONNX Runtime. OpenJTalk is built from pyopenjtalk-plus source
# to enable Japanese G2P via CGO bindings.
# ============================================================
FROM golang:1.26 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ cmake make wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Build OpenJTalk as a static library and copy the MeCab dictionary, from
# the pyopenjtalk-plus sdist. The same script builds the library for the
# `openjtalk` job of .github/workflows/go-ci.yml, which runs the
# openjtalk-tagged tests.
COPY src/go/scripts/build-openjtalk.sh /usr/local/bin/build-openjtalk.sh
RUN bash /usr/local/bin/build-openjtalk.sh /openjtalk-src /openjtalk-install /openjtalk-dic \
    && rm -rf /openjtalk-src

# Build Go binary with OpenJTalk CGO bindings
WORKDIR /src
COPY src/go/ ./src/go/

WORKDIR /src/src/go
RUN CGO_ENABLED=1 \
    CGO_CFLAGS="-I/openjtalk-install/include/openjtalk" \
    CGO_LDFLAGS="-L/openjtalk-install/lib -lopenjtalk -lstdc++ -lm" \
    go build -tags openjtalk -o /piper-plus ./cmd/piper-plus

# ============================================================
# Stage 2: Runtime
# Minimal Debian image with ONNX Runtime, the compiled Go
# binary, and OpenJTalk dictionary for Japanese G2P.
# ============================================================
FROM debian:trixie-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libstdc++6 wget unzip \
    && rm -rf /var/lib/apt/lists/*

# Download the official Microsoft ONNX Runtime NuGet package and extract its
# native shared library. Select the correct RID based on docker buildx's
# TARGETARCH so multi-arch builds (linux/amd64, linux/arm64) work transparently.
ARG TARGETARCH
ARG ORT_VERSION=1.24.4
ARG ORT_SHA512=f5dd415dfcafcb3a7461f10a08f0337ea22c1ba8f8af81316daabf7496075add181aecb0de3cabebebdb9f5da3afbe507480aaf34b76e1189409088ccc5c2eac
RUN set -eux \
    && case "${TARGETARCH:-amd64}" in \
         amd64) ORT_RID=linux-x64 ;; \
         arm64) ORT_RID=linux-arm64 ;; \
         *) echo "Unsupported TARGETARCH: ${TARGETARCH}"; exit 1 ;; \
       esac \
    && ORT_PACKAGE="microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg" \
    && wget -q --tries=3 --waitretry=5 --timeout=60 "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/${ORT_PACKAGE}" -O "/tmp/${ORT_PACKAGE}" \
    && echo "${ORT_SHA512}  /tmp/${ORT_PACKAGE}" > /tmp/ort.sha512 \
    && sha512sum -c /tmp/ort.sha512 \
    && unzip -p "/tmp/${ORT_PACKAGE}" "runtimes/${ORT_RID}/native/libonnxruntime.so" > /usr/lib/libonnxruntime.so \
    && test -s /usr/lib/libonnxruntime.so \
    && ln -sf libonnxruntime.so /usr/lib/libonnxruntime.so.1 \
    && rm -f "/tmp/${ORT_PACKAGE}" /tmp/ort.sha512 \
    && ldconfig

# Copy the Go binary and OpenJTalk dictionary from the build stage
COPY --from=builder /piper-plus /usr/local/bin/piper-plus
COPY --from=builder /openjtalk-dic /usr/local/share/open_jtalk/dic

# Environment configuration
ENV ONNX_RUNTIME_SHARED_LIBRARY_PATH=/usr/lib/libonnxruntime.so
ENV OPENJTALK_DICTIONARY_PATH=/usr/local/share/open_jtalk/dic
ENV PIPER_PLUS_MODEL_DIR=/models

RUN mkdir -p /models

# Run as non-root user for security
RUN useradd -r -m -d /app piper \
    && chown piper:piper /models
USER piper

WORKDIR /app
ENTRYPOINT ["piper-plus"]
