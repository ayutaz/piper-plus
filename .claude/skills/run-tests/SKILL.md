---
name: run-tests
description: piper-plus の各言語ランタイムのテストを実行します。引数 python/rust/cs/go/js/cpp/all で対象を選択。未指定なら origin/dev...HEAD と未コミットの変更の和から自動判定。
argument-hint: "[python|rust|cs|go|js|cpp|all]"
disable-model-invocation: true
allowed-tools: Bash(python3 scripts/dev_change_scope.py *) Bash(uv sync *) Bash(uv run *) Bash(cargo test *) Bash(dotnet test *) Bash(go test *) Bash(go vet *) Bash(node --test *) Bash(npm *) Bash(cmake *) Bash(ctest *) Bash(git diff *) Bash(git fetch *)
---

# piper-plus テスト実行

各言語ランタイムのテストを CI と同じ条件でローカル実行します。
手順は CLAUDE.md の「ローカルテスト実行 (特に macOS)」にそろえています。

## 変更ファイルとスコープ

範囲は `git fetch origin dev` の後の `origin/dev...HEAD` (このブランチで commit 済みの変更) と、
未コミットの変更 (staged / unstaged / untracked) の和です (Issue #1029)。

!`python3 scripts/dev_change_scope.py --fetch`

## ターゲット選択

`$ARGUMENTS`:

- `python` → Python 全体 (下の表の 4 ディレクトリ)
- `rust` → Rust (crate ごと)
- `cs` → .NET solution
- `go` → Go の 2 module (src/go と src/go/phonemize)
- `js` → JS/WASM (openjtalk-web と g2p)
- `cpp` → C++ (cmake build + ctest)
- `all` → 上記すべて (順次、失敗しても次に進む)
- (空) → 上の「スコープ」と、そこに出た Python テスト / crate / module / package だけ

`kotlin` / `swift` が出たときは CI (`kotlin-g2p-ci.yml` / `swift-g2p-ci.yml`) で確かめると報告に書く
(Swift の `swift test` はリリース用 `Package.swift` のため 404 になる。CLAUDE.md 参照)。

## 各ターゲットの実行コマンド

### Python

```bash
# 初回だけ (pytest-cov などの dev 依存。bare の `uv sync` では pytest.ini の --cov が usage error になる)
uv sync --extra dev
```

| ディレクトリ | 回す条件 | コマンド |
|---|---|---|
| `src/python_run/tests` | `src/python_run/` の変更 | `uv run --no-sync pytest src/python_run/tests --no-cov --tb=short` |
| `src/python/g2p/tests` | `src/python/g2p/` の変更 | `uv run --no-sync pytest src/python/g2p/tests --no-cov --tb=short` |
| `src/python/tests` | `src/python/piper_train/` (preprocess / export / 学習) と `src/python/tests/` の変更 | `uv run --no-sync pytest src/python/tests --no-cov --tb=short -m "unit and not training and not benchmark"` |
| `tests/scripts` | `scripts/` と `tests/scripts/` の変更 | `uv run --no-sync pytest tests/scripts --no-cov --tb=short -p no:cacheprovider` |

**注意:**

- `--no-cov` で pytest.ini の coverage を止める (部分実行では `--cov-fail-under` を満たせない)
- 学習・ベンチマーク系テストは marker で除外する (`src/python/tests` は CI の `python-tests.yml` と同じ考え方)

### Rust

per-crate で回す (`cargo test --workspace` は macOS の framework Python で piper-plus-python が SIGABRT する)。
上の「Rust crate」に出た crate ごとに:

```bash
cd src/rust
cargo test -p piper-plus --no-fail-fast
cargo test -p piper-plus --features naist-jdic --no-fail-fast
cd ../..
```

`piper-plus-cli` / `piper-plus-g2p` / `piper-plus-wasm` も同じ形 (`cargo test -p <crate> --no-fail-fast`)。
`piper-plus-python` は maturin で別にテストする。
全 crate なら `cargo test --workspace --exclude piper-plus-python --exclude piper-plus-wasm --no-fail-fast`。

### C# (.NET)

```bash
dotnet test src/csharp/PiperPlus.sln -c Release --nologo --verbosity minimal
```

### Go

`src/go` と `src/go/phonemize` は別 go.mod。上の「Go module」に出た module ごとに回す。

```bash
(cd src/go && go vet ./... && go test -race -count=1 ./...)
(cd src/go/phonemize && go vet ./... && go test -race -count=1 ./...)
```

### JavaScript / WASM

```bash
# ローカルの g2p をリンクする。生成される file: リンクの lockfile は commit しない (lockfile-size gate)
(cd src/wasm/openjtalk-web && npm install "@piper-plus/g2p@file:../g2p" && npm run test:npm-package:all)
(cd src/wasm/g2p && npm test)
```

### C++

```bash
# Build がまだなら先に configure する (ORT / OpenJTalk は cmake が自動 DL、sudo 不要)
if [ ! -f build/CMakeCache.txt ]; then
  cmake -B build -DBUILD_TESTS=ON
fi
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## 結果報告

各ターゲット完了後、以下の形式で報告:

```text
## テスト実行結果

範囲: origin/dev...HEAD + 未コミット (N ファイル)

| ランタイム | Pass | Fail | Skip | 時間 |
|----------|------|------|------|------|
| Python (src/python/tests) | 212 | 0 | 20 | 22s |
| Rust (piper-plus) | 145 | 0 | 0 | 1m |
| ... | ... | ... | ... | ... |

### 失敗詳細
(失敗があった場合のみ、最初の 3 件まで)

- `test_xxx` (ファイル:行): エラー要約
```

## 失敗時のヒント

- **pytest が usage error (exit 4)** → `uv sync --extra dev` を実行 (pytest-cov が無い)
- **Python ImportError** → `uv sync --extra dev` で依存をインストール
- **Rust feature not found** → `cargo build` で先にビルドを通す
- **Rust が SIGABRT (`@rpath`)** → `--workspace` を使わず crate ごとに回す
- **C# build failed** → `dotnet restore src/csharp/PiperPlus.sln` を実行
- **WASM ImportError** → `cd src/wasm/openjtalk-web && npm install "@piper-plus/g2p@file:../g2p"`
- **C++ ctest failed** → `cmake --build build --verbose` でビルドエラーを再確認

## 注意

- 失敗しても他のターゲットを続行する (`all` 時)
- 単一ターゲット時は失敗即停止
- 環境依存テスト (モデルファイルや任意依存が必要なもの) はスキップされる場合あり
