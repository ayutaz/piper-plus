---
name: precheck
description: PR 作成前の lint + format + test 一括実行。引数で scope (python/rust/cs/go/js/cpp/all) を指定可能。未指定なら origin/dev...HEAD と未コミットの変更の和から自動判定。
argument-hint: "[python|rust|cs|go|js|cpp|all]"
disable-model-invocation: true
allowed-tools: Bash(python3 scripts/dev_change_scope.py *) Bash(uv sync *) Bash(uv run *) Bash(cargo *) Bash(dotnet *) Bash(go test *) Bash(go vet *) Bash(node *) Bash(npm *) Bash(cmake *) Bash(ctest *) Bash(git diff *) Bash(git status *) Bash(git fetch *)
---

# Pre-commit / Pre-PR チェック

`$ARGUMENTS` で指定されたスコープに対して、CI が実行するチェックと同等の検査をローカルで実行します。
手順は CLAUDE.md の「ローカルテスト実行 (特に macOS)」にそろえています。

## 変更ファイルとスコープ

範囲は `git fetch origin dev` の後の `origin/dev...HEAD` (このブランチで commit 済みの変更) と、
未コミットの変更 (staged / unstaged / untracked) の和です。未コミットの変更だけを見ると、
commit した後に範囲が空になります (Issue #1029)。

!`python3 scripts/dev_change_scope.py --fetch`

## スコープ判定

引数 `$ARGUMENTS`:

- `python` → ruff は repo 全体。pytest は上の「Python テスト」に出たディレクトリ (引数で指定したときは下の表の 4 つ全部)
- `rust` → src/rust/ (上の「Rust crate」に出た crate)
- `cs` → src/csharp/
- `go` → src/go/ と src/go/phonemize/ (別 go.mod)
- `js` → src/wasm/openjtalk-web/ と src/wasm/g2p/
- `cpp` → src/cpp/、cmake/、CMakeLists.txt
- `all` → 全ランタイム
- (空) → 上の「スコープ」をそのまま使う (複数あれば全部)

`kotlin` / `swift` が出たときは、ローカルでは回さず CI (`kotlin-g2p-ci.yml` / `swift-g2p-ci.yml`) で確かめると報告に書く
(Swift はリリース用 `Package.swift` が未リリースの xcframework を参照するため `swift test` が 404 になる。CLAUDE.md 参照)。

## 実行ステップ (該当スコープのみ)

### Python

```bash
# 初回だけ。pytest-cov などの dev 依存を入れる (bare の `uv sync` では pytest.ini の --cov が usage error になる)
uv sync --extra dev

# Lint (CI の lint-gates.yml python-lint step と同じく repo 全体。 除外は pyproject.toml の [tool.ruff])
uv run --no-sync ruff check
uv run --no-sync ruff format --check
```

Unit tests は、上の「Python テスト」に出たディレクトリごとに回す:

| ディレクトリ | 回す条件 | コマンド |
|---|---|---|
| `src/python_run/tests` | `src/python_run/` の変更 | `uv run --no-sync pytest src/python_run/tests --no-cov -q` |
| `src/python/g2p/tests` | `src/python/g2p/` の変更 | `uv run --no-sync pytest src/python/g2p/tests --no-cov -q` |
| `src/python/tests` | `src/python/piper_train/` (preprocess / export / 学習) と `src/python/tests/` の変更 | `uv run --no-sync pytest src/python/tests --no-cov -q -m "unit and not training and not benchmark"` |
| `tests/scripts` | `scripts/` と `tests/scripts/` の変更 | `uv run --no-sync pytest tests/scripts --no-cov -q -p no:cacheprovider` |

`src/python/tests` の marker は、`python-tests.yml` の Unix の unit step から `not inference` を外したもの
(inference のテストは torch を使う。`uv sync --extra dev` で入る)。

### Rust

per-crate で回す。`cargo test --workspace` は piper-plus-python (pyo3 auto-initialize) を含み、
macOS の framework Python では `@rpath` 解決に失敗して SIGABRT になる。

```bash
cd src/rust
cargo fmt --all -- --check
cargo clippy --workspace --all-features --all-targets -- -D warnings
cd ../..
```

続けて、上の「Rust crate」に出た crate ごとに `cargo test -p <crate> --no-fail-fast` を `src/rust` の中で回す。
`piper-plus-python` は maturin で別にテストする。
全 crate を回すときは `cargo test --workspace --exclude piper-plus-python --exclude piper-plus-wasm --no-fail-fast`。

### C# (.NET)

```bash
dotnet build src/csharp/PiperPlus.sln -c Release --nologo
dotnet format src/csharp/PiperPlus.sln --verify-no-changes --no-restore
dotnet test src/csharp/PiperPlus.sln -c Release --no-build --nologo --verbosity minimal
```

### Go

`src/go` と `src/go/phonemize` は別 go.mod。上の「Go module」に出た module ごとに回す
(`src/go` で `go test ./...` しても phonemize は入らない)。

```bash
(cd src/go && go vet ./... && go test -race -count=1 ./...)
(cd src/go/phonemize && go vet ./... && go test -race -count=1 ./...)
```

### JavaScript / WASM

```bash
# openjtalk-web はローカルの g2p をリンクしてから回す (registry 版は古く isSsml などの root export を欠く)。
# 生成される file: リンクの lockfile は commit しない (lockfile-size gate)。
(cd src/wasm/openjtalk-web && npm install "@piper-plus/g2p@file:../g2p" && npm run test:npm-package:all)
(cd src/wasm/g2p && npm test)
```

### C++

```bash
# ORT / OpenJTalk は cmake が自動 DL する (sudo 不要)
cmake -B build -DBUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## 報告フォーマット

各ステップ完了後、以下の形式で結果を報告:

```text
## Precheck 結果

範囲: origin/dev...HEAD + 未コミット (N ファイル)

| ステップ | 結果 | 詳細 |
|---------|------|------|
| Python ruff check | ✅ / ❌ | (失敗時はエラー要約) |
| Python ruff format | ✅ / ❌ | |
| Python pytest (src/python/tests) | ✅ / ❌ | (passed/failed/skipped カウント) |
| ... | ... | ... |
```

## 失敗時の対応

- **ruff format 失敗** → `uv run --no-sync ruff format` で自動修正
- **ruff check 失敗** → `uv run --no-sync ruff check --fix` で自動修正
- **pytest が usage error (exit 4)** → `uv sync --extra dev` が済んでいない (pytest-cov が無い)
- **pytest 失敗** → 失敗テストの最初の 3 件を要約して原因候補を提示
- **dotnet format 失敗** → `dotnet format src/csharp/PiperPlus.sln` で自動修正
- **範囲に origin/dev からの差分が入らない** → 上の出力の warning を見る (`git fetch` の失敗、`origin/dev` が無い)

## 注意

- CircleCI の比較 pilot は [`docs/ci/circleci-pilot.md`](../../../docs/ci/circleci-pilot.md)
  の manual parameter で別途起動する。precheck の green や CircleCI の不在を
  required CI の代替と解釈しない。
- pytest.ini に coverage の既定値が含まれていて pytest-cov が無い環境では、pytest の addopts を空に上書きする (CLAUDE.md memory)
- 学習ジョブや巨大ベンチマークは実行しない (unit/integration のみ)
- 1 ステップでも失敗したら以降のステップは実行せず即報告 (`set -e` 相当)
