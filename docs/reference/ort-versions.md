# ONNX Runtime Version Matrix

All runtimes in piper-plus use ONNX Runtime for inference.
This document records the concrete versions used by each implementation
so that version drift can be detected early.

> **Note:** The `ort` Rust crate uses its own versioning scheme that
> does not map 1:1 to upstream ONNX Runtime releases.  The "ORT
> version" column below refers to the upstream Microsoft ONNX Runtime
> version that the package wraps or depends on.

## Policy (Issue #372 Option C)

The C++ pipeline (`cmake/OnnxRuntime.cmake`) is the **canonical
version**. Other ecosystems are free to use *any version >= canonical*.
This trades bit-exact inference parity for ecosystem-native package
choices (e.g. C# / Go can stay on their latest stable instead of being
forced to downgrade).

Three enforcement modes are used by `scripts/check_ort_versions.py`:

| Group | Files | Rule |
|-------|-------|------|
| Exact-match | C++ pipeline (cmake + 9 workflows) + `docker/cpp-dev/Dockerfile` + `scripts/build_ort_armv7.sh` | Must equal canonical exactly; every file must yield at least one version |
| Floor-check | Each ecosystem's dependency manifest | Pin must satisfy `>= canonical` |
| Go shared library | The 5 sites that download the ORT shared library for the Go runtime | Must equal `env.ORT_VERSION` of `go-ci.yml`, which must be `>= canonical` and have a `linux-x64` SHA-512 in `scripts/install_onnxruntime_nuget.sh` |

The exact-match group reads every shape the C++ pipeline uses to pin ORT:
`set(ONNXRUNTIME_VERSION ...)`, `ONNXRUNTIME_VERSION:` env, the GitHub
release URL and archive names, the iOS pod-archive, the Maven AAR, cache
keys, and the NuGet package (`install_onnxruntime_nuget.sh X.Y.Z`,
`microsoft.ml.onnxruntime[./]X.Y.Z`, `ORT_VERSION=X.Y.Z`,
`libonnxruntime.so.X.Y.Z`). A file in the group that yields no version fails
the gate (Issue #1048): `_build-test-cpp.yml` and `docker/cpp-dev/Dockerfile`
had moved to the NuGet package, matched nothing, and passed while unchecked.
`.github/actions/build-cli/action.yml` builds the C++ CLI that
`multi-runtime-rtf.yml`, `public-base-runtime.yml` and `cli-help-extract.yml`
run, and pins its ORT with a literal `version:` passed to
`./.github/actions/ort-cache`; it is in the exact-match group.
`multi-runtime-rtf.yml` keeps only its Go pin, which belongs to the Go
shared-library group. A workflow or composite action that uses
`./.github/actions/ort-cache` must be in the exact-match group or the Go
shared-library group, or the gate fails.

The Go shared-library group (Issue #1133) covers the ORT the Go runtime
actually loads. `go.mod` pins only the `onnxruntime_go` binding (floor
group); the shared library comes from the official NuGet package, and its
version is written out in five places:

| Site | Shape |
|------|-------|
| `.github/workflows/go-ci.yml` (source of truth) | `env.ORT_VERSION` |
| `.github/workflows/runtime-parity-deep.yml` | `env.ORT_VERSION` |
| `.github/workflows/public-base-runtime.yml` | `env.ORT_VERSION` |
| `.github/workflows/multi-runtime-rtf.yml` (`Download ONNX Runtime for Go` step only) | `./.github/actions/ort-cache` `version: 'X.Y.Z'` |
| `src/go/docker/Dockerfile` | `ARG ORT_VERSION=X.Y.Z` |

Each site must yield exactly the `go-ci.yml` version; a site that yields
none fails. The version must be `>= canonical`, and
`scripts/install_onnxruntime_nuget.sh` must have its `X.Y.Z:linux-x64`
SHA-512 — without it the gate would pass and the CI download would fail.

Out of scope:

* `src/rust/piper-core/Cargo.toml` (`ort = "2.0.0-rc.X"`) — `ort`'s
  versioning scheme does not map 1:1 to upstream, and a stable `ort`
  release is not yet available on crates.io (as of 2026-10). Tracked
  separately so the gate is not coupled to upstream `ort` cadence.
* `docs/` (history-bearing; reviewed by humans, not by the gate).

`scripts/check_ort_version_drift.py` (the `model-quality-gate` steps of
`lint-gates.yml`; the former `Model Quality Gate` workflow) keeps
the `## Current versions` table below honest by comparing each row against
the real pin, per row. It covers only the rows this file does **not**
exempt: the `Rust` row is out of scope per the bullet above, and the C++ /
iOS / Android / Kotlin G2P rows belong to `check_ort_versions.py`'s
exact-match group.

## Current versions

| Runtime  | ORT Version  | Floor (Issue #372) | Package / Source |
|----------|-------------|--------------------|------------------|
| Python (training) | `>=1.26.0` (gpu extra: `onnxruntime-gpu>=1.20.1,<1.26`) | `>=1.20.0` ✓ | `src/python/pyproject.toml` extras (train / inference / inference-gpu) |
| Python (runtime) | `>=1.26.0` (gpu: `onnxruntime-gpu>=1.20.1,<1.26`) | `>=1.20.0` ✓ | `src/python_run/pyproject.toml` (CPU extra) + `requirements_gpu.txt` |
| Rust     | 2.0.0-rc.15 (`ort` crate, wraps ORT 1.31.0) | exempt (no stable upstream) | `ort` (crates.io; `piper-core/Cargo.toml` pins `=2.0.0-rc.15`) |
| C#       | 1.24.3      | `>=1.20.0` ✓ | `Microsoft.ML.OnnxRuntime{,.Managed}` (NuGet) — 5 csproj files |
| Go       | 1.27.0      | `>=1.20.0` ✓ | `github.com/yalue/onnxruntime_go` |
| Go (ORT shared library) | 1.24.4 | `>=1.20.0` ✓ | NuGet package loaded by `onnxruntime_go`; `go-ci.yml` `env.ORT_VERSION` + 4 sites (Go shared-library group) |
| C++ (canonical) | **1.20.0** | — | `cmake/OnnxRuntime.cmake` (source of truth) |
| C++ (Linux/macOS source build) | 1.20.0 | exact ✓ | `build-piper.yml`, `_build-test-cpp.yml` (NuGet package) |
| C++ (C ABI check / CLI for RTF bench, public base, CLI help) | 1.20.0 | exact ✓ | `cpp-abi-check.yml`, `.github/actions/build-cli/action.yml` (NuGet package) |
| C++ (Linux armv7) | 1.20.0 | exact ✓ | `scripts/build_ort_armv7.sh` (source build from the canonical; recovery path NuGet headers) |
| C++ (Windows pre-built) | 1.20.0 | exact ✓ | `cmake/find_onnxruntime_windows.cmake` |
| C++ (CPU dev image) | 1.20.0 | exact ✓ | `docker/cpp-dev/Dockerfile` (Issue #372) |
| iOS      | 1.20.0      | exact ✓ | xcframework (official Microsoft.ML.OnnxRuntime NuGet package, nested iOS xcframework payload, SHA-256 verified) |
| Android (release) | 1.20.0 | exact ✓ | AAR (Maven Central) |
| Android (PR CI)   | 1.20.0 | exact ✓ | AAR (Maven Central) |
| Kotlin G2P (release/CI) | 1.20.0 | exact ✓ | `release-kotlin-g2p.yml`, `kotlin-g2p-ci.yml` |
| JS/WASM  | `>=1.22.0` (browser validation: `1.31.1`) | `>=1.20.0` ✓ | `onnxruntime-web` (npm, peerDependency; input metadata required) |

The workspace root `pyproject.toml` (uv workspace) declares its own
`onnxruntime>=1.28.0`. It is not a row above and neither gate checks it.

## CI Workflow References

| Workflow | Variable | Used By |
|----------|----------|---------|
| `release-shared-lib.yml` | `env.ONNXRUNTIME_VERSION` (top-level) | iOS + Android release builds |
| `android-build.yml` | `env.ONNXRUNTIME_VERSION` (job-level) | Android PR CI builds |
| `release-kotlin-g2p.yml` | `env.ONNXRUNTIME_VERSION` (top-level) | Kotlin G2P AAR release |
| `kotlin-g2p-ci.yml` | `env.ONNXRUNTIME_VERSION` (top-level) | Kotlin G2P PR CI |
| `bundle-size-gate.yml` | `env.ONNXRUNTIME_VERSION` (top-level) | Android shared lib build for AAR size measurement |
| `lint-gates.yml` | (gate; its ort-version-sync step runs `scripts/check_ort_versions.py`) | All exact-match, floor-check and Go shared-library files |

## Updating

When bumping the C++ canonical ORT version (e.g. 1.20.0 → 1.22.0):

1. Update `set(ONNXRUNTIME_VERSION ...)` in `cmake/OnnxRuntime.cmake`.
2. Update `cmake/find_onnxruntime_windows.cmake` to match.
3. Update `env.ONNXRUNTIME_VERSION` in all 5 workflow files
   (release-shared-lib / android-build / release-kotlin-g2p /
   kotlin-g2p-ci / bundle-size-gate).
4. Update the NuGet versions in `build-piper.yml`, `_build-test-cpp.yml`
   (Linux/macOS/Windows), `cpp-abi-check.yml` and
   `.github/actions/build-cli/action.yml`, and add the new package's SHA-512 to
   `scripts/install_onnxruntime_nuget.sh`.
5. Update `ORT_VERSION` in `docker/cpp-dev/Dockerfile` and the recovery
   path NuGet pin of `scripts/build_ort_armv7.sh`.
6. Re-verify the iOS pod-archive sha256 (the CDN zip changes per
   release; see `release-shared-lib.yml` `ORT_IOS_SHA256` env).
7. If the new canonical is *higher* than any ecosystem's pin, raise
   that pin too:
   * Python: `src/python/pyproject.toml` (3 extras) +
     `src/python_run/pyproject.toml` + `src/python_run/requirements_gpu.txt`.
     (`src/python_run/setup.py` has declared no dependencies since
     Issue #418, so it is not a pin site.)
   * C#: 5 csproj files (`PiperPlus.{Core,Cli,Cli.Tests,Core.Tests,Bench}`).
   * Go: `src/go/go.mod`, and the ORT shared library of the Go
     shared-library group (the 5 sites above; add the new package's SHA-512
     to `scripts/install_onnxruntime_nuget.sh` and update `ORT_SHA512` of
     `src/go/docker/Dockerfile`).
   * WASM: `src/wasm/openjtalk-web/package.json` peerDependencies.
8. Update this table.
9. Run `python scripts/check_ort_versions.py --verbose` locally to
   confirm. The CI gate (`lint-gates.yml`) runs the same check
   on PR / push.

## Rust `ort` exemption (Issue #372 follow-up)

The Rust ecosystem uses the `ort` crate at `2.0.0-rc.15` (RC), pinned
exactly (`=2.0.0-rc.15`) in `piper-core/Cargo.toml`. Every `ort` RC has
broken the API (rc.14: `Session::builder(&env)`, static
`ExecutionProvider::is_available()`), and a caret range lets a fresh
`cargo install piper-plus-cli` resolve a newer RC that does not compile —
published `piper-plus` 0.5.2 declared `^2.0.0-rc.12` and stopped building
for new installs when rc.14 shipped (2026-10-12). Bumping the pin is a
code change reviewed in its own PR, not a lockfile refresh.
Reasons it is exempt from the floor check:

* `ort`'s 2.x line redesigns the API and has not shipped a stable
  release as of 2026-10. The pre-release (`2.0.0-rc.15`) wraps ORT
  1.31.0 internally (`ort-sys` の `build/download/dist.tsv`), but
  exposing this in the gate would couple CI to upstream `ort` cadence.
* `ort 1.x` stable exists but uses a different API; downgrading would
  require rewriting `piper-core` / `piper-cli` / `piper-python` /
  `piper-wasm` for negligible compatibility gain.

Because Rust is exempt, the bundled ORT (1.31.0) is intentionally
allowed to run ahead of the C++ canonical (1.20.0). This is a
divergence the gate does not police — it is a documented consequence
of the exemption, not a drift to be "fixed" by bumping C++.

### EP feature gating (`ort` >= 2.0.0-rc.13)

From `2.0.0-rc.13` the EP structs (`ort::ep::{CUDA, CoreML, DirectML,
TensorRT}`) are gated behind `ort`'s own Cargo features; until
`rc.12` they were unconditionally `pub use`d. `piper-core` therefore
forwards its EP features to `ort` using weak-dependency syntax:

```toml
cuda     = ["ort?/cuda"]
coreml   = ["ort?/coreml"]
directml = ["ort?/directml"]
tensorrt = ["ort?/tensorrt"]
```

The `ort?/` form keeps these a no-op when the `onnx` feature is off
(i.e. when `ort` is not in the dependency graph at all).

Two consequences worth knowing:

* **CUDA 13 only.** `ort-sys` (`rc.13` and later) ships prebuilt distributions
  tagged `cuda13` — there is no `cuda12` entry. Consumers enabling the
  `cuda` feature need a CUDA 13 runtime.
* **`--all-features` does not link.** No prebuilt distribution carries
  `cuda` + `coreml` + `directml` + `tensorrt` at once, so a local
  `cargo build --all-features` fails in `ort-sys` at link time. CI's
  `cargo check` / `cargo clippy --all-features` are unaffected because
  neither links. Build with a single EP (e.g. `--features onnx,cuda`).

### One environment per process (`ort` >= 2.0.0-rc.14)

From `rc.14` every session is built with `Session::builder(&env)`, and
`ort::init().build()` succeeds only once per process — a second call fails
with "only one environment is allowed per process" even after the first
environment is dropped. `piper-core` therefore keeps a single environment
in `piper_plus::ort_env` and builds every session (voice model, speaker
encoder, `WasmVoice`) from it. An application that creates its own
environment must hand it over with `piper_plus::ort_env::set_environment`
before loading the first model. `tests/test_ort_environment.rs` loads
several models in one process to keep this from regressing.

`piper_plus::ort_env::session_builder()` also sets
`AutoDevicePolicy::PreferCPU`. `ort`'s `SessionBuilder` defaults to
`MaxEfficiency`, which on macOS registers the CoreML EP even when the CPU EP
is registered explicitly; with ONNX Runtime 1.31 CoreML compiles nodes and
saving the optimized model fails ("Unable to serialize model as it contains
compiled nodes"), so every cached load failed on the macOS CI. `piper-core`
picks its EPs explicitly from `--device`, so automatic selection stays off.

Action items tracked separately:

* Migrate to `ort 2.x stable` as soon as it lands on crates.io.
* Until then, document the wrapped ORT version in this table and
  re-evaluate at each `ort` release.
