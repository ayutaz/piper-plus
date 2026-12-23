# Building from Source

If pre-built binaries (see [README](../../../README_EN.md)) don't fit your platform or you need to modify piper-plus, build from source. This guide covers C++, C#, and Rust runtimes.

## Development environment setup (one-time)

After cloning the repository, install the `pre-commit` hook once so that ruff
(check + format) and PUA consistency are auto-applied on every local commit:

```bash
pip install pre-commit   # or: uvx pre-commit
pre-commit install       # generates .git/hooks/pre-commit
```

This catches lint / format drift before pushing (mirrors `.github/workflows/pre-commit.yml`).
Run `pre-commit run --all-files` for a one-shot full sweep.

> **v1.12.0 notes:** Python runtime now uses FastAPI (not Flask) for the HTTP server,
> and the HTS-voice dependency has been removed from the Python runtime
> (C++/Go/Rust/WASM use the OpenJTalk dictionary only; the C++ build links an
> HTS Engine stub and loads no HTS voice). HiFi-GAN decoder ckpts
> are no longer supported. The retained root `piper-plus-base/model.ckpt` is the
> legacy MB-iSTFT fine-tuning source; the public v2 Zero-Shot + fine-tuning bundle is
> the pinned `piper-plus-base/releases/zs-v1` base documented in the
> [pre-trained models guide](pretrained-models.md). See `docs/migration/v1.11-to-v1.12.md`.

## Building C++ CLI

```bash
git clone https://github.com/ayutaz/piper-plus.git
cd piper-plus
mkdir build && cd build
cmake ..
cmake --build . --config Release
```

Prerequisites: C++17 compiler, CMake 3.15+

- **Linux**: Dependencies (ONNX Runtime, OpenJTalk, etc.) are downloaded automatically by CMake
- **Windows**: See [Windows Setup Guide](../../getting-started/windows-setup.md)
- **macOS**: Dependencies are downloaded automatically

## Building C# CLI (PiperPlus)

```bash
# C# CLI build
# Run from the repository root.
dotnet build src/csharp/PiperPlus.sln -c Release
# Test
dotnet test src/csharp/PiperPlus.Core.Tests/
```

Prerequisites: .NET 10 SDK or later

### C# CLI Usage Examples

```bash
# Inference with model name (auto-download). A source build includes the
# `base` / `zero-shot-base-zs-v1` aliases; released NuGet PiperPlus.Cli 0.5.1 does not
piper-plus --model tsukuyomi --text "こんにちは" --language ja

# English
piper-plus --model model.onnx --text "Hello world" --language en

# Multilingual (automatic language detection)
piper-plus --model model.onnx --text "こんにちはHello你好" --language ja-en-zh

# Inline phoneme notation
piper-plus --model model.onnx --text "Hello [[ h ə l o ʊ ]] world" --language en

# Streaming (progressive PCM output per sentence)
piper-plus --model model.onnx --text "First sentence. Second sentence." --language en --streaming | aplay -r 22050 -f S16_LE

# Custom dictionary (JSON v1/v2 or TSV)
piper-plus --model model.onnx --text "AI technology" --language en --custom-dict my_dict.json

# Model management
piper-plus --download-model tsukuyomi
piper-plus --list-models ja

# Test mode (verify phoneme IDs without ONNX inference)
piper-plus --model model.onnx --test-mode --text "hello" --language en
```

### Rust CLI Usage Examples

```bash
# Inference with model name (auto-download supported)
piper-plus-cli --model tsukuyomi --text "こんにちは" --language ja

# English
piper-plus-cli --model model.onnx --text "Hello world" --language en

# Model management
piper-plus-cli --download-model tsukuyomi
piper-plus-cli --list-models ja

# Streaming (sentence-by-sentence synthesis, raw PCM int16 LE mono on stdout)
piper-plus-cli --model model.onnx --text "First sentence. Second sentence." --streaming > speech.raw

# Custom dictionary
piper-plus-cli --model model.onnx --text "AI technology" --custom-dict my_dict.json

# GPU inference (requires the CUDA feature; without it the runtime falls back to CPU)
piper-plus-cli --model model.onnx --text "Hello" --device cuda

# Test mode / quiet mode
piper-plus-cli --model model.onnx --test-mode --text "hello" --language en
piper-plus-cli --model model.onnx --text "hello" --language en --quiet

# Raw PCM output (no WAV header)
piper-plus-cli --model model.onnx --text "hello" --language en --output-raw | aplay -r 22050 -f S16_LE
```

> **Note:** Install C# CLI with `dotnet tool install -g PiperPlus.Cli` and Rust CLI with `cargo install piper-plus-cli`. Their runtime/G2P surfaces support 8 languages, custom dictionaries, and streaming where enabled. The public `releases/zs-v1` model bundle is a separate 6-language experimental model and does not gain the runtime's full 8-language inventory.

## Building Rust CLI

```bash
# From the repository root, enter the Rust workspace.
cd src/rust
# Rust CLI build
cargo build --release -p piper-plus-cli
# Test
cargo test -p piper-plus
```

For a CUDA-enabled build, use the following **instead of the default build**
from `src/rust`. The feature belongs to the `piper-plus` dependency. A compatible
ONNX Runtime CUDA provider and its CUDA libraries must also be available.

```bash
cargo build --release -p piper-plus-cli --features piper-plus/cuda
```

Prerequisites: Rust 1.92+, cargo. The standalone `piper-plus-g2p` crate
retains the workspace MSRV of Rust 1.88; the `piper-plus`, `piper-plus-cli`,
`piper-plus-python`, and WASM crates use Rust 1.92 because the core ONNX
Runtime dependency requires it.

CI keeps general Rust lanes on rolling `stable` for current-compiler coverage.
The existing `g2p-rust-ci.yml` matrix checks the standalone G2P crate on
stable and Rust 1.88 across three OSes; `rust-tests.yml` adds one Ubuntu check
for the ORT crates on Rust 1.92. Fuzz and Miri jobs intentionally use rolling
nightly as informational checks; the public-API rustdoc job pins its dated
nightly separately.

---

→ Back to [README](../../../README_EN.md)
