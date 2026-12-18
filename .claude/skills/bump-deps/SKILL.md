---
name: bump-deps
description: ORT / openjtalk / ruff のような cross-runtime に canonical sync が必要な依存関係を 1 コマンドで bump する read-mostly skill。 既存の `check_ort_versions.py` / `check_openjtalk_version_sync.py` / `check_ruff_version_sync.py` が drift 検出後に「どこを何バージョンに上げる」を提示する逆方向 helper。
argument-hint: "<ort|openjtalk|ruff|all> --target <version> [--apply]"
disable-model-invocation: true
allowed-tools: Bash(uv run *) Bash(grep *) Bash(rg *) Bash(curl -s *) Bash(jq *) Bash(awk *) Bash(git diff *) Bash(git status *) Read Edit Grep
---

# Cross-Runtime Dependency Bump Skill

ORT / openjtalk / ruff のような「複数ファイル散在 / canonical source あり」 系の依存関係を、 canonical を更新したら mirror 箇所も同時に提案する skill。

既存の sync gate (`check_*_sync.py`) は drift を検出するだけ、 本 skill は drift を **解消する diff** を提示する。

デフォルトは dry-run で、 markdown diff を示すだけにする。 ファイルを書き換えるのは `--apply` を付けたときだけ。

## 対象依存

| 名前 | Canonical | Mirror 数 | 既存 gate |
|------|-----------|---------|----------|
| ONNX Runtime | `cmake/OnnxRuntime.cmake` (ONNXRUNTIME_VERSION) | 6+ ファイル | check_ort_versions.py / check_ort_version_drift.py |
| openjtalk | `cmake/ExternalDeps.cmake` (URL 内の version) | 3+ ファイル | check_openjtalk_version_sync.py |
| ruff | `pyproject.toml` (dev group の最初の出現) | checker が検出する全 pin site | check_ruff_version_sync.py |
| (将来) | `cmake/...` (新 dep) | TBD | (新 gate) |

## 引数

- `$1` (必須): `ort` / `openjtalk` / `ruff` / `all`
- `--target X.Y.Z` (必須): 新 version
- `--apply`: dry-run の確認後 Edit を実行 (default は dry-run)

## 現在の状態

- ブランチ: !`git rev-parse --abbrev-ref HEAD`
- 引数: $ARGUMENTS

## フェーズ 1: 現状 + drift 確認

```bash
uv run python scripts/check_ort_versions.py --verbose 2>&1 | head -30
uv run python scripts/check_openjtalk_version_sync.py 2>&1 | head -20
uv run python scripts/check_ruff_version_sync.py 2>&1 | head -20
```

drift があれば「先に解消」を提案、 なければ「新 target への bump 案」を作る。

## フェーズ 2: ORT bump 案 (`ort` の場合)

```bash
# 対象一覧の正本は scripts/check_ort_versions.py の TARGETS (+ TARGET_SCOPES) / FLOOR_TARGETS
CURRENT=$(rg -o 'ONNXRUNTIME_VERSION "([0-9.]+)"' -r '$1' cmake/OnnxRuntime.cmake)  # 現在値 (例 1.20.0)
TARGET="$2"       # 例 1.21.0

# 1. cmake/OnnxRuntime.cmake (canonical) + cmake/find_onnxruntime_windows.cmake
rg "set\(ONNXRUNTIME_VERSION" cmake/

# 2. .github/workflows/ の exact-match 対象 8 本
#    env 変数 `ONNXRUNTIME_VERSION:` を持つもの:
#      release-shared-lib / release-kotlin-g2p / kotlin-g2p-ci / bundle-size-gate
#    NuGet 形式 (install_onnxruntime_nuget.sh X.Y.Z / microsoft.ml.onnxruntime[./]X.Y.Z /
#    ORT_VERSION=) や cache key に version を直書きしているもの:
#      build-piper / _build-test-cpp / cpp-abi-check / multi-runtime-rtf (C++ step のみ。Go セルは対象外)
#    新しい version の NuGet SHA-512 は scripts/install_onnxruntime_nuget.sh に足す。
rg -F "$CURRENT" .github/workflows/{release-shared-lib,release-kotlin-g2p,kotlin-g2p-ci,bundle-size-gate,build-piper,_build-test-cpp,cpp-abi-check,multi-runtime-rtf}.yml

# 3. docker/cpp-dev/Dockerfile (ORT_VERSION=) + scripts/build_ort_armv7.sh (recovery path の NuGet)
rg -F "$CURRENT" docker/cpp-dev/Dockerfile scripts/build_ort_armv7.sh

# 4. Python floor pin: src/python/pyproject.toml + src/python_run/{pyproject.toml,requirements_gpu.txt}
rg "onnxruntime(-gpu)?[<>=~]" src/python/pyproject.toml src/python_run/pyproject.toml src/python_run/requirements_gpu.txt

# 5. src/csharp/*.csproj
rg "Microsoft.ML.OnnxRuntime" src/csharp/

# 6. src/go/go.mod
rg "github.com/yalue/onnxruntime_go" src/go/go.mod

# 7. src/wasm/openjtalk-web/package.json
rg "onnxruntime-web" src/wasm/openjtalk-web/
```

各 hit の前後を markdown diff 形式で出力:

```diff
- set(ONNXRUNTIME_VERSION "1.20.0")
+ set(ONNXRUNTIME_VERSION "1.21.0")
```

## フェーズ 3: openjtalk bump 案 (`openjtalk` の場合)

`cmake/ExternalDeps.cmake` の `PYOPENJTALK_PLUS_URL` (PyPI sdist、 例えば `pyopenjtalk_plus-0.4.1.post8.tar.gz`) と `URL_HASH SHA256=` (2 箇所) を更新し、 repo 内の全 `pyproject.toml` / `requirements*.txt` の `pyopenjtalk-plus==<版>` (完全固定、 #1021) を新 version に書き換える (範囲指定にすると `check_pyopenjtalk_post9_sync.py` が ERROR にする)。 先に新 version の差分を見て、 受け入れるかを決める (手順は `docs/guides/development/pyopenjtalk-plus-upgrade.md`)。 あわせて `uv.lock` 3 つ (root / `environments/webui` / `src/python/g2p`) を `uv lock --upgrade-package pyopenjtalk-plus` で新 version に揃える。 Go の `src/go/scripts/build-openjtalk.sh` の sdist URL と `sha256=` も同じ版にする。 `check_openjtalk_version_sync.py` は、 uv.lock 3 つの解決版・Go の sdist の版と cmake の版の不一致、 範囲指定を含むすべての指定の違反、 参照 0 件をすべて ERROR にする (Issue #1048)。 揃えたら、 `docs/spec/openjtalk-version-known-drift.toml` から古くなった `[[drift]]` を消す (残すと stale として ERROR になる。 ずれが無くなってもファイルは `[meta]` だけで残す)。

辞書を同じ sdist から取る場所も、 同じ URL と SHA-256 に揃える (#1075)。 `tests/scripts/test_openjtalk_post9_download_contract.py` がこれらを固定しているので、 テストの `URL` / `SHA` と一緒に直す:

- C++ `src/cpp/openjtalk_dictionary_manager.c`、 C# `src/csharp/PiperPlus.Core/Config/DictionaryManager.cs`、 Rust `src/rust/piper-core/src/dictionary_manager.rs` の自動取得 (キャッシュ名 `pyopenjtalk_plus-<version>` も)
- npm `src/wasm/g2p/src/dict-loader.js` の既定値、 Pages 用の `src/wasm/openjtalk-web/prepare-dictionary.sh`
- `.github/workflows/build-piper.yml` (Linux / Windows の 2 か所) と `docker/cpp-inference/Dockerfile{,.distroless}` の fallback
- `docs/spec/dictionary-versions.toml` の `version` / `sdist_url` / `sdist_sha256`

C++ CI (`_build-test-cpp.yml`) は cmake が展開した辞書を複写するだけなので、 直す箇所は無い。 版を変えると日本語の音素列が変わりうるので、 日本語の fixture を作り直して差分を PR に書く: `scripts/regenerate_ja_openjtalk_runtime_ids.py` (`tests/fixtures/g2p/ja_openjtalk_runtime_ids.json`)、 `tests/fixtures/g2p/phoneme_test_cases_golden.json` の ja、 日本語 golden `tests/fixtures/g2p/ja_golden.json` (`scripts/regenerate_ja_g2p_golden.py`、 #1021)。 変わった文は PR 本文に並べる (`regenerate_ja_g2p_golden.py --check` の出力)。

## フェーズ 4: ruff bump 案 (`ruff` の場合)

5 箇所同時更新 (`scripts/check_ruff_version_sync.py` の `EXPECTED_PIN_COUNT` と一致):

1. `.pre-commit-config.yaml` `rev: v<VER>` (astral-sh/ruff-pre-commit)
2. `.github/workflows/lint-gates.yml` `pip install ruff==<VER>` (python-lint step)
3. `pyproject.toml` 3 dependency group の `"ruff==<VER>"`

`.github/workflows/ci.yml` は PR #462 で ruff job を削除済みのため pin site ではない。

## フェーズ 5: 再検証

`--apply` で Edit を実行した後、 同じ check_*_sync.py を再走させて drift 0 を確認:

```bash
uv run python scripts/check_ort_versions.py
uv run python scripts/check_openjtalk_version_sync.py
uv run python scripts/check_ruff_version_sync.py
```

## フェーズ 6: 追加検証 (ORT の場合)

ORT bump は ABI 変更があり得るため、 以下の dependent check も走らせる:

```bash
# Python load test
uv run python -c "import onnxruntime; print(onnxruntime.__version__)"

# Rust load test
(cd src/rust && cargo check -p piper-plus)

# 各 runtime CI workflow が pass しているか
gh run list --workflow=ci.yml --limit 5
```

## 注意

- **bump の幅**: ORT は ABI 互換が崩れやすいため、 patch bump (`0.0.X`) のみ default、 minor / major bump は明示 `--target` 指定必須。
- **GitHub Actions の pin は対象外**: actions の SHA pin に類する操作はこの skill では行わない (action の pin は pre-commit / lint-gates の `action-pin-gate` = `scripts/check_action_pins.py` が検査する)。
- **`--apply` はファイルごとに確認**: `--apply` で Edit を実行する時は、 ファイルごとに利用者の確認を取ってから書き換える。

## 使用例

```text
# ORT を 1.21.0 に bump (dry-run)
/bump-deps ort --target 1.21.0

# ruff を 0.16.0 に bump して即適用
/bump-deps ruff --target 0.16.0 --apply

# openjtalk patch bump
/bump-deps openjtalk --target 0.4.1.post9
```

## 期待効果

- ORT / openjtalk / ruff の **bump 漏れ** を check_*_sync.py に頼らず能動的に防ぐ
- canonical source → mirror への **手作業 grep + Edit を 1 skill 化**
- Dependabot uv-workspace PR (pyproject.toml だけ bump) のような **partial bump** に対する後追い fix
- ABI 互換確認の **post-bump dependent check**
