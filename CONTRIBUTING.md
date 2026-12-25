# Contributing to piper-plus

## Requirements

- Python 3.13 (推奨), 3.12, または 3.11

## Development Setup

### Python Development

This project uses [Ruff](https://github.com/astral-sh/ruff) for Python linting and formatting.

#### Installing Development Dependencies

Dependencies are managed by the [uv](https://docs.astral.sh/uv/) workspace. Run from the repository root; the root project is workspace metadata, not the installable PyPI package:

```bash
# Development tools (linting, formatting, type checking)
uv sync --extra dev

# Test dependencies only
uv sync --extra test

# Runtime metadata: src/python_run/pyproject.toml
# uv sync installs the local workspace members.
```

#### Running Ruff

```bash
# Check for linting issues
ruff check

# Auto-fix issues
ruff check --fix

# Check formatting
ruff format --check

# Auto-format code
ruff format
```

#### Pre-commit Hook (Optional, recommended)

A `.pre-commit-config.yaml` is checked in at the repo root. Install the
runner once and the hooks will run on every `git commit`:

```bash
uv pip install pre-commit
pre-commit install
```

The hooks include:

- **Ruff** (`ruff` + `ruff format`) on every Python file change.
- **PUA cross-runtime consistency** when any configured runtime PUA table
  or `pua.json` change. Mirrors the CI gate that prevents the
  multi-codepoint regression class (see `docs/spec/pua-contract.toml`).
- **Test fixture drift** when `pua.json` or
  `tests/fixtures/g2p/phoneme_test_cases.json` change. Catches the bug
  class behind PR #389 (the bumped `pua_map_count` not matching the
  `pua_map` dict).

To run the hooks manually on the current tree:

```bash
pre-commit run --all-files
```

## Code Style

### Python

- Formatter: `ruff format`
- Linter: `ruff check`
- No Black, no isort (Ruff handles both)
- Line length: 88 characters
- Use type hints where possible
- Write docstrings for all public functions and classes
- Keep functions focused and modular

### Rust

- `cargo fmt` and `cargo clippy`

### C\#

- Follow `.editorconfig` and the existing C# style; validate with `dotnet format`.

### Go

- `gofmt` and `go vet`

## Running Tests

Run tests before submitting PRs. Each platform has its own test suite:

### Python

```bash
# piper_train tests
uv run pytest src/python/tests/ -v

# G2P tests
uv run pytest src/python/g2p/tests/ -v

# piper runtime tests
cd src/python_run && uv run python -m pytest
```

#### Relaxing a test threshold

Before weakening a numeric threshold in a Python test, compare the measured
value against a reference implementation or a first-principles bound. This
covers a smaller `>` floor or a larger `<` ceiling (also in `assertLess` /
`assertGreater`), wider keyword or function-specific positional tolerances in
`pytest.approx`, `assert_allclose`, `assert_close`, `allclose`, or `isclose`,
`threshold=` / `limit=`, fewer `places=` / `decimal=`, and threshold-like
variables/constants such as `max_err`, `TOLERANCE_MS`, `ATOL` or
`MIN_SNR_DB`. Nested Python helpers below `tests/` are included. Bare
`*_THRESHOLD` direction is inferred only when the new file has one unique
comparison direction using an AST `Compare` with an exact variable name;
attributes, comments, strings, compound expressions and two-way usage stay
conservative. A generic `threshold=` or `limit=` passed to an unknown helper is
also left for manual review because its floor/ceiling meaning is unknowable.
Then put the
evidence on the changed line, or on one of the two lines above it (for a
keyword inside a multi-line call, on the keyword's line):

```python
# threshold-relaxed: the reference implementation also measures 32 dB for 16 taps
assert snr_db > 30
```

`scripts/check_test_threshold_relaxation.py` fails a commit (pre-commit hook
`test-threshold-relaxation`) and a pull request (`lint-gates.yml`)
that relaxes a threshold without this comment. It also warns, without
failing, when a change removes assertions and adds fewer back. In PR #320 a filter bank's
acceptance criterion was relaxed from -90 dB to > 5 dB to match a buggy
measurement, and the bug shipped in every MB-iSTFT model for 15 months.

An assertion-removal warning is a review signal, not automatic proof of a
regression. For a file that remains, the reviewer must classify the removal:
an assertion moved or consolidated elsewhere needs a replacement test or
contract; a retired feature needs the production/docs change that explains
the retirement; and a removal that leaves behavior untested is a real test
loss and must be restored or explicitly justified with equivalent evidence.
Whole-file deletion still needs the same replacement/retirement review, even
though the current warning scan excludes it. The first-parent audit recorded
20 warning commits in 969 commits on 2026-12-11; after whole-file deletions,
15 commits remained, producing 27 warning records across 22 unique
commit/path pairs and 19 unique file paths. Of those commits, 13 had
migration/consolidation/retirement evidence and 2 removed real coverage. This historical result does not grant
future deletions an exemption. The two historical losses were the old model
synthesis/performance path in `c215c37` and the old prosody tuple assertion in
`303baf96`. Current dev has a tracked multilingual ONNX benchmark for the first
path, now executable through the runtime's `wave.Wave_write` API, and current
prosody/phoneme tests cover the migrated list-and-feature contract for the
second path. The historical assertions are not restored verbatim.

### Rust

```bash
# piper-plus-python (PyO3) and piper-plus-wasm are tested with maturin / wasm-pack
cd src/rust && cargo test --workspace --exclude piper-plus-python --exclude piper-plus-wasm
```

### C\#

```bash
dotnet test src/csharp/PiperPlus.Core.Tests/
```

### C++ (requires build)

```bash
mkdir build && cd build && cmake .. && cmake --build .
ctest --output-on-failure
```

### Go

```bash
cd src/go && go test ./...
```

### WASM/npm

```bash
cd src/wasm/openjtalk-web && node --test test/js/
```

## License Policy

piper-plus is MIT licensed. **All contributions must be compatible with the MIT license.**

### Allowed Licenses

When adding a new dependency, verify that it uses one of the following (or similarly permissive) licenses:

- MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, CC0-1.0

### Prohibited Licenses

The following licenses are **not allowed**:

- GPL, LGPL, AGPL (any version)
- SSPL, BSL, Commons Clause

### Exception: Training-Only Dependencies

The prohibition above governs everything piper-plus **distributes**. The published
runtime wheel (built from `src/python_run`, dependencies declared in
`src/python_run/requirements.txt`) and every other shipped artifact must stay free
of copyleft dependencies — no exceptions.

The `train` extra is never packaged or uploaded; it is installed from source by
people who train their own models. A copyleft package that is unavoidable *there*
may therefore be accepted as an explicitly documented exception:

| Package | License | Why it is accepted |
|---------|---------|--------------------|
| `soxr` | LGPL-2.1-or-later | Mandatory dependency of `librosa` 0.11, and `train` extra only. Absent from `src/python_run/requirements.txt`, so piper-plus never redistributes it and no LGPL obligation attaches. |

Adding a row requires PR review plus a matching `allow-dependencies-licenses`
entry in both `.github/workflows/lint-gates.yml` (dependency-review step) and
`.github/workflows/security-audit.yml`. Packages carved out in those workflows to
work around scanner parser bugs (a permissive license misreported as a composite
SPDX expression, e.g. `typing-extensions`, `llvmlite`) are **not** exceptions to
this policy and must not be listed here.

### espeak-ng Policy

piper-plus does **NOT** depend on espeak-ng. This is a deliberate design decision to avoid GPL contamination. **Do not introduce espeak-ng as a dependency in any form** (direct, transitive, or optional).

### Rationale

piper-plus is designed for commercial and embedded use. GPL dependencies would impose copyleft obligations ("GPL contamination") on downstream users, which is incompatible with the project's goals.

### Checking Dependencies

CI enforces the espeak-ng Policy on what ships.
`scripts/check_no_espeak_artifacts.py` fails the native C++ release packages
built by `build-piper.yml` (Linux, macOS, Windows), `build-linux-armv7.yml`
and the root `Dockerfile` (Linux ARM64, `/build/install`) when they contain a file named after eSpeak NG or `piper_phonemize`.
`scripts/check_wasm_no_espeak.py` fails the GitHub Pages build when a file
named after eSpeak or a text file that loads eSpeak NG reaches the bundle, and
`src/wasm/openjtalk-web/test/js/test-npm-package.js` applies the same rules to
the `npm pack` file list.
On the Python side, `scripts/check_no_legacy_piper_imports.py` (pre-commit
`no-legacy-piper-imports`) fails when a `.py` file imports the retired
`piper_phonemize`, which bundles eSpeak NG, and
`tests/scripts/test_piper_phonemize_retirement.py` fails when `piper-phonemize`
returns to the root `pyproject.toml` or `uv.lock` (Issue #996).

Python English inference uses a private, pinned copy of the Apache-2.0
`g2p-en` backend with the original MIT number-normalizer notice. Do not restore
the upstream PyPI dependency: its metadata pulls in GPL `Distance` even though
inference does not use it. Verify source/data hashes with
`python scripts/check_bundled_english.py` and audit installed runtime extras
with `scripts/check_python_licenses.py`. The cross-platform wheel consumer CI
builds wheels from sdists and checks their installed dependency closure.

When vendoring a permissively licensed implementation, keep the upstream
copyright and license text beside the copied code, record the source revision
and file hashes, and restrict the bundle to the files that are actually used.
Do not expose the private vendor namespace as a supported API. Update the
corresponding third-party notice and provenance check in the same change.

Package-specific scanner corrections for `audioop-lts` (PSF-2.0), `protobuf`
(BSD-3-Clause) and `regex` (Apache-2.0 AND CNRI-Python) are documented in the
[archive review](docs/design/python-g2p-license-2026-10-16.md). They do not
authorize GPL dependencies. NLTK's Apache-2.0 code and downloaded corpus data
have separate notices; the English backend does not bundle NLTK data.

Before adding a new dependency, verify its license:

```bash
# Python
pip-licenses --from=mixed --with-system | grep <package>

# Rust
cargo license -d | grep <crate>

# npm
npx license-checker --summary
```

If you are unsure whether a license is compatible, ask in the PR or open an issue.

## Adding New Language Support

piper-plus supports multiple languages via rule-based G2P (grapheme-to-phoneme) modules. If you want to add support for a new language, follow these guidelines.

### Preferred Approach

- **Rule-based G2P with no external dependencies** is strongly preferred. Languages like Spanish, French, Portuguese, and Swedish use purely rule-based phonemizers with zero runtime dependencies.
- If an external library is necessary, its license **must** be MIT / Apache-2.0 / BSD compatible (see License Policy above).

### Implementation Checklist

At minimum, provide a **Python** implementation. Ideally, implement across all listed runtimes:

| Platform | Location | Notes |
|----------|----------|-------|
| Python | `src/python/g2p/piper_plus_g2p/<lang>.py` | Required |
| Rust (G2P) | `src/rust/piper-plus-g2p/src/<lang>.rs` | Recommended |
| Rust (Engine) | `src/rust/piper-core/src/phonemize/<lang>.rs` | Recommended (inference engine side) |
| C# | `src/csharp/PiperPlus.Core/Phonemize/<Lang>Phonemizer.cs` | Recommended |
| Go | `src/go/phonemize/<lang>.go` | Recommended |
| WASM (JS) | `src/wasm/g2p/src/<lang>/` | Optional |

Each implementation should:

1. Implement the phonemizer interface / abstract base class for the platform.
2. Register the language code in the language registry.
3. Include unit tests with reasonable coverage.
4. Produce consistent phoneme output across platforms (use the cross-platform CI as a reference).

### Reference

See existing implementations (e.g., `spanish.py`, `french.py`) for examples of rule-based phonemizers with no external dependencies.

## Contributing Models

If you want to contribute a **trained model** (rather than code), see [CONTRIBUTING_MODELS.md](CONTRIBUTING_MODELS.md) for the full guide on model submission, quality requirements, and licensing.

## Your First Pull Request

1. Fork the repository and create a branch from `dev`. Give it a name other than `dev` or `main`:
   the required `required-gate/all-workflows` status is not published for a pull request from a branch
   with either name, so it cannot be merged
2. Make your changes in the appropriate `src/<language>/` directory
3. Add or update tests
4. Run the relevant test suite (see [Running Tests](#running-tests))
5. Ensure `ruff check` and `ruff format --check` pass for Python changes
6. Create a PR against the `dev` branch
7. Ensure all CI checks pass

### Good First Issues

Look for issues labeled [`good first issue`](https://github.com/ayutaz/piper-plus/labels/good%20first%20issue) for beginner-friendly tasks.

## Pull Requests

1. Create a feature branch from `dev`
2. Make your changes
3. Run linting and tests
4. Submit a PR to the `dev` branch
5. Ensure all CI checks pass

## Package Versioning Policy

piper-plus ships as several packages. `VERSION` tracks the Python/native release line (2.1.0); Rust, npm, NuGet and Kotlin use independent versions. The canonical current version families and manifest paths are in [release-versions.toml](docs/spec/release-versions.toml). See the [Python release checklist](docs/guides/development/python-release-2.0.2.md) for Python 2.0.2 / G2P 0.3.1.

| Package | Registry | Source | Tag prefix | Versioning |
|---|---|---|---|---|
| `piper-plus` (Python TTS) | PyPI | `src/python_run/` | `v<X.Y.Z>` | SemVer |
| `piper-plus-g2p` (Python G2P) | PyPI | `src/python/g2p/` | `python-g2p-v<X.Y.Z>` | SemVer |
| `piper-plus-cli` / `piper-plus` / `piper-plus-g2p` (Rust crate) | crates.io | `src/rust/` | `rust-v<X.Y.Z>` (one workspace version) | SemVer |
| `PiperPlus.Core` / `PiperPlus.Cli` (NuGet) | NuGet | `src/csharp/` | `csharp-v<X.Y.Z>` | SemVer |
| `piper-plus` (npm) | npm | `src/wasm/openjtalk-web/` | `npm-v<X.Y.Z>` | SemVer |
| `@piper-plus/g2p` (npm) | npm | `src/wasm/g2p/` | `wasm-g2p-v<X.Y.Z>` | SemVer |
| `github.com/ayutaz/piper-plus/src/go` | Go module | `src/go/` | `src/go/v<X.Y.Z>` (module tag pushed by hand) | Go module versioning |
| `github.com/ayutaz/piper-plus/src/go/phonemize` (Go G2P) | Go module | `src/go/phonemize/` | `go-g2p-v<X.Y.Z>` (`g2p-go-publish.yml` then pushes the module tag `src/go/phonemize/v<X.Y.Z>`) | Go module versioning |
| C API shared library (`libpiper_plus`) | GitHub Releases | `src/cpp/` | `v<X.Y.Z>` (`release-shared-lib.yml`) | SemVer |
| `PiperPlus` / `PiperPlusG2P` (Swift Package) | SwiftPM | `Package.swift`, `Sources/` | `v<X.Y.Z>` (same tag as the C API; `let version` / `let g2pVersion`) | SemVer |
| Docker images (`ghcr.io/ayutaz/piper-plus/*`) | ghcr.io | `docker/` | `docker-v<X.Y.Z>` (`docker-build.yml`) | Same version as `VERSION` |
| `io.github.ayutaz:piper-plus-g2p-android` (Kotlin G2P) | Maven Central | `android/piper-plus-g2p/` | `kotlin-g2p-v<X.Y.Z>` | SemVer |

### Why independent versioning

- A bug fix in the Rust runtime should not force a Python/PyPI release.
- A breaking change in the npm package (e.g. removing HTS voice support, npm 0.3.0) should not bump the entire project to a new major.
- Per-language ecosystems have different stability expectations (e.g. crates.io is stricter about breaking changes than internal Python releases).

### Ground rules

1. Each package keeps its own `CHANGELOG.md` (root `CHANGELOG.md` mirrors the **Python** package + project-wide highlights). A pull request does **not** edit the root `CHANGELOG.md`: it adds one fragment `changelog.d/<PR number or short name>.<category>.md` (category `breaking` / `added` / `changed` / `deprecated` / `removed` / `fixed` / `security`; body = the bullets of one entry). Every PR appending to the same `[Unreleased]` section conflicted on each merge of dev, because GitHub does not apply `merge=union`. `scripts/check_changelog_fragments.py` validates the fragments and fails a PR that adds bullets to `[Unreleased]`. See [changelog.d/README.md](changelog.d/README.md). The package changelogs are still edited directly.
2. Each release has a tag matching the prefix scheme above; do not reuse a generic `v<X.Y.Z>` tag for packages outside the Python/native release line (only the Python runtime, the C API and the Swift Package share it).
3. Cross-package compatibility is documented in the relevant package README (e.g. npm `piper-plus` declares its required `@piper-plus/g2p` range in `package.json`).
4. When making a change that affects multiple packages (e.g. adding a new language), bump each affected package's version individually and document the relationship in the root CHANGELOG.

### Release order (dependency-aware)

Some packages depend on others published to the **same registry**. Publishing them in the wrong order breaks fresh installs.

| Registry | Required publish order | Reason |
|---|---|---|
| npm | `@piper-plus/g2p` → `piper-plus` | `piper-plus/package.json` lists `@piper-plus/g2p` as a runtime dependency, so the g2p version must already exist on npm. |
| crates.io | `piper-plus-g2p` → `piper-plus` (core) → `piper-plus-cli` | Publish through the independent Rust workflows; root Manual Release verifies the existing packages without republishing. |
| PyPI | Python runtime and G2P are independent | Runtime bundles its own English backend. G2P uses `g2p-python-ci.yml`; runtime uses Manual Release. There is no stub publication job. |
| NuGet | `PiperPlus.Core` → `PiperPlus.Cli` | CLI references Core. |
| Maven Central | `io.github.ayutaz:piper-plus-g2p-android` (standalone) | No internal dependents — publish via `kotlin-g2p-v<X.Y.Z>` tag triggers `release-kotlin-g2p.yml`. |
| Go modules | `src/go/phonemize` → `src/go` | `src/go/go.mod` requires a published phonemize version and has no `replace` (`go install ...@version` refuses one; local development uses `src/go/go.work`). Push `go-g2p-v<X.Y.Z>` first, then raise the requirement in `src/go/go.mod` to `v<X.Y.Z>` (`cd src/go && GOWORK=off go get github.com/ayutaz/piper-plus/src/go/phonemize@v<X.Y.Z> && GOWORK=off go mod tidy`), confirm `GOWORK=off go test ./...`, merge, and push the `src/go/v<X.Y.Z>` tag by hand. |

**Manual operation needed for npm:** the GitHub Actions Manual Release workflow publishes the Python runtime and verifies existing NuGet/crates.io packages. **npm publishes use separate tag triggers**: `g2p-wasm-ci.yml` listens on `wasm-g2p-v*` tags (publishes `@piper-plus/g2p`), and `npm-publish.yml` listens on `npm-v*` tags (publishes `piper-plus`). To publish a coordinated npm release:

```bash
# 1. Publish @piper-plus/g2p first (triggered by g2p-wasm-ci.yml)
git tag wasm-g2p-v<NEW_G2P_VERSION> <COMMIT>
git push origin wasm-g2p-v<NEW_G2P_VERSION>

# 2. Wait for g2p-wasm-ci to finish publishing to npm
# 3. Then publish piper-plus (triggered by npm-publish.yml)
git tag npm-v<NEW_SYNTHESIS_VERSION> <COMMIT>
git push origin npm-v<NEW_SYNTHESIS_VERSION>
```

Replace the placeholders with new, unpublished versions and the intended commit. If synthesis depends on a G2P version that is not yet published, a fresh npm install fails with `notarget`; wait for G2P publication to finish first.

### `v<X.Y.Z>` tag push の注意点 (Swift checksum / Docker / GitHub Release)

Python runtimeのPyPI公開は、準備済みタグを選択した `dev-create-release.yml` の **workflow_dispatch** (version入力) が担当します。NuGet / crates.io は独立したタグで公開し、このworkflowでは既存パッケージを検証します。**root と Docker の公開タグは別**です。以下を順守します:

1. **`v<X.Y.Z>` は `release-shared-lib.yml`、`docker-v<X.Y.Z>` は `docker-build.yml` をトリガする。** 同じ検証済みコミットを使い、Docker は独立タグで一度だけビルド・署名・公開する。root タグだけでは Docker は公開されない。Docker 公開後は `<X.Y.Z>` + `latest` が新しいイメージを指す。

2. **Swift checksum は tag の「前」に更新する (最頻出 footgun)。** `Package.swift` の `let checksum` (synthesis) / `let g2pChecksum` (PiperPlusG2P) は **tag commit に存在必須** (SwiftPM は tag の git ref の manifest を解決)。placeholder (全ゼロ) や不一致のまま tag を push すると `release-shared-lib.yml` の release job が hard-fail し、**post-tag の後追い PR では救済不能**。手順:

   ```bash
   # tag push の直前に:
   gh workflow run release-shared-lib.yml --ref dev          # tag 無しで artifact 生成
   gh run download <run-id> --name libpiper_plus-ios-xcframework
   swift package compute-checksum libpiper_plus-ios.xcframework.zip
   # → Package.swift の `let checksum` を更新 → dev に commit → その commit に v<X.Y.Z> tag
   ```

   **g2pChecksum の特例:** PiperPlusG2P xcframework は自身の `g2pVersion` tag で debut する。`g2pVersion != tag 版` のとき (例: synthesis `v1.13.0` に対し g2p は `1.14.0` 先行設定)、`release-shared-lib.yml` は g2p checksum 検証を**自動 skip** する (Issue #387)。この場合 `g2pChecksum` は placeholder のままで良い。現在の `Package.swift` は `version` と `g2pVersion` がどちらも `2.0.2` なので、`v2.0.2` 系のタグでは両方の checksum が検証される。

3. **CHANGELOG はタグの前に確定する。** `python scripts/build_changelog.py collect` で `changelog.d/` の断片を `[Unreleased]` に畳み込み (断片は削除される)、 `python scripts/promote_changelog.py --version X.Y.Z` で `[Unreleased]` を `[X.Y.Z] - YYYY-MM-DD` にする。 両方を同じ release PR に入れる。 `promote_changelog.py` は断片が残っていると止まる。

4. **GitHub Release は 2 workflow から作られる。** `dev-create-release.yml` が `--draft` + 自動 note を、`release-shared-lib.yml` が同 tag に `generate_release_notes: true` で asset を添付する。**どちらも CHANGELOG `[X.Y.Z]` 本文を使わない**ため、draft の本文を CHANGELOG `[X.Y.Z]` で手動置換してから publish する。

推奨順序: タグなしでnative/Apple成果物を生成・検証 → Package.swiftの版番号・URL・checksumをPRで更新 → PR mergeとCI確認 → 必要な独立パッケージを公開 → 同じ検証済みコミットに `docker-v<X.Y.Z>` をpushしてDocker公開・署名・consumer検証 → 同じコミットに `v<X.Y.Z>` tagをpush → 同じタグから `dev-create-release.yml` をdispatch。既公開の `wasm-g2p-v*` / `kotlin-g2p-v*` は再tag不要です。

## マージ条件とタグの保護 (rulesets)

dev へのマージ条件とタグの保護は、 リポジトリ設定の ruleset で決まります。 その正本は `.github/rulesets/*.json` です (1 ファイル = 1 ruleset、 `name` で照合)。

- `piper-dev` (`refs/heads/dev*`): squash のみ、 削除と force push を禁止、 必須チェックは `ci-required` と `required-gate/all-workflows`、 未解決のレビュースレッドがあるとマージ不可、 strict (base の最新化を必須にする設定) は off、 例外の人は置かない。
- `release-tags` (`refs/tags/v*`、 `refs/tags/*-v*`、 `refs/tags/src/go/**`、 `refs/tags/archive/**`): タグの削除と付け直し (移動) を禁止、 例外の人は置かない。 `archive/<branch>` は削除したブランチの先端を残すタグなので、 リリースのタグと同じく守る。 意図して動かす `openjtalk-binaries-latest` と `dev-20250610` はどの pattern にも当たらない。

変更の手順: JSON を PR で変える → PR では `lint-gates.yml` の `rulesets:` step がファイルの条件 (`scripts/check_rulesets.py --validate`) を検査する → マージ後、 admin が `python scripts/check_rulesets.py --apply` で差分を表示して適用し、 読み戻して一致を確かめる。 dev への push・毎日の schedule では `--check` が live の設定とファイルを比べ、 設定画面で直接変えると赤になります。
