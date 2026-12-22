---
name: check-runtime-parity
description: ONNX グラフの入出力 (名前・形状・dtype、 `speaker_embedding` / `prosody_features` / `lid` など) か、 それを読むランタイムの推論パスを変えたときに呼ぶ。 `scripts/cross_runtime_check.py` の `RUNTIME_PATHS` のどれか (`src/python/`、 `src/python_run/`、 `src/rust/`、 `src/go/`、 `src/csharp/`、 `src/cpp/`、 `src/wasm/`、 `android/`、 `Sources/`) の推論の入力を触ったら、 commit 前と PR 提出前に、 未コミットを含む差分で全ランタイムと 2 docker image の推論パスが追随しているかを確かめる。 PR #391 (Python のみ speaker_embedding 修正) → PR #443 (4 ランタイム + docker 2 個に同じバグ) の silent regression を防ぐ。
allowed-tools: Bash(python3 scripts/dev_change_scope.py *) Bash(uv run *) Bash(git diff *) Bash(git status *) Bash(git merge-base *) Bash(git fetch *) Bash(grep *) Bash(ls *)
---

<!-- editorconfig-checker-disable-file -->

# ランタイム推論 parity チェック

ONNX グラフの入出力を決める canonical Python
(`src/python/piper_train/export_onnx.py`、`src/python/piper_train/vits/models.py` の `VitsModel.infer`) か、
各ランタイムでその入力を組み立てる推論パスを変えた PR で、**ほかの全ランタイムと 2 docker image の
推論パスも同じ PR で追随しているか** を確認する。1 つのランタイムだけ推論の入力を直したときも使う
(同じ食い違いがほかのランタイムに残っていることが多い)。

実装の前に範囲を決める手順は `/implement-cross-runtime`。ONNX 入出力以外の振る舞い
(phonemizer / CLI flag / data 形式) は `/check-cross-runtime`。

## 何をチェックするか

PR #391 → PR #443 の事故パターン:

- PR #391 は Python ランタイムだけ `speaker_embedding` 形状を修正
- ほかのランタイム (Rust / Go / C# / C++ / WASM 推論) と docker image 2 つは古い形状のまま放置
- PR #443 で気付くまで **silent regression** 状態

ONNX の入力を組み立てる場所 (`speaker_embedding` などの入力名を文字列で持つファイル):

| ランタイム | 推論パス |
|---|---|
| canonical (export) | `src/python/piper_train/export_onnx.py`、`src/python/piper_train/vits/models.py` |
| Python runtime | `src/python_run/piper_plus/voice.py`、`src/python_run/piper_plus/api/engine.py`、`src/python_run/piper_plus/inference_config.py`、`src/python_run/piper_plus/http_server.py`、`src/python_run/piper_plus/__main__.py` |
| Rust | `src/rust/piper-core/src/engine.rs`、`src/rust/piper-core/src/input.rs` |
| Go | `src/go/piperplus/engine.go`、`src/go/piperplus/synthesize.go` |
| C# | `src/csharp/PiperPlus.Core/Inference/PiperSession.cs`、`src/csharp/PiperPlus.Core/Inference/PiperModel.cs`、`src/csharp/PiperPlus.Core/Inference/SessionFactory.cs`、`src/csharp/PiperPlus.Cli/Program.cs` |
| C++ / C API (iOS SPM `Sources/PiperPlus/` が使う) | `src/cpp/piper.cpp`、`src/cpp/main.cpp` |
| WASM | `src/wasm/openjtalk-web/src/onnx-input-contract.js`、`src/wasm/openjtalk-web/src/index.js` |
| docker | `docker/python-inference/inference.py`、`docker/webui/app.py` |

Kotlin (`android/piper-plus-g2p/`) と Swift G2P (`Sources/PiperPlusG2P/`) は G2P だけで推論しないので対象外。
表は手で書いているので、入力名を足したときは手順 2 の grep で漏れを確かめる。

## 実行手順

ブロックはどれも単独で動く。範囲は `/check-cross-runtime` と同じく、`origin/dev...HEAD` (commit 済み) と
未コミットの変更の和 (`scripts/dev_change_scope.py`)。commit 前に呼んでも未コミットの変更を見落とさない。

### 1. 推論パスが触られているか確認

```bash
CHANGED=$(python3 scripts/dev_change_scope.py --fetch --format files)
TOUCHED=$(printf '%s\n' "$CHANGED" | grep -E '^(src/python/piper_train/(export_onnx|vits/models)\.py|src/python_run/piper_plus/(voice|inference_config|http_server|__main__)\.py|src/python_run/piper_plus/api/engine\.py|src/rust/piper-core/src/(engine|input)\.rs|src/go/piperplus/(engine|synthesize)\.go|src/csharp/PiperPlus\.Core/Inference/(PiperSession|PiperModel|SessionFactory)\.cs|src/csharp/PiperPlus\.Cli/Program\.cs|src/cpp/(piper|main)\.cpp|src/wasm/openjtalk-web/src/(onnx-input-contract|index)\.js|docker/python-inference/inference\.py|docker/webui/app\.py)$' || true)
if [ -z "$TOUCHED" ]; then
  echo "推論パスは変更されていない — このチェックは skip してよい"
else
  echo "=== 推論パスの変更 ==="
  printf '%s\n' "$TOUCHED"
fi
```

### 2. 全ランタイムの推論パスの touch 状況と、入力名の出現箇所

```bash
CHANGED=$(python3 scripts/dev_change_scope.py --format files)
echo "=== 推論パスの touch 状況 ==="
for f in \
  src/python_run/piper_plus/voice.py src/python_run/piper_plus/api/engine.py \
  src/python_run/piper_plus/inference_config.py \
  src/rust/piper-core/src/engine.rs src/rust/piper-core/src/input.rs \
  src/go/piperplus/engine.go src/go/piperplus/synthesize.go \
  src/csharp/PiperPlus.Core/Inference/PiperSession.cs src/csharp/PiperPlus.Core/Inference/PiperModel.cs \
  src/cpp/piper.cpp src/cpp/main.cpp \
  src/wasm/openjtalk-web/src/onnx-input-contract.js \
  docker/python-inference/inference.py docker/webui/app.py; do
  if printf '%s\n' "$CHANGED" | grep -qx "$f"; then
    echo "  TOUCHED   $f"
  else
    echo "  UNTOUCHED $f  <- 追随が要るか確かめる"
  fi
done

# 変えた入力名がどこに出てくるか (表に無いファイルが見つかったら、それも推論パス)
NAME='speaker_embedding'   # <- 変えた入力名で置き換え
grep -rlE "[\"']${NAME}[\"']" src/python_run/piper_plus src/rust src/go src/csharp src/cpp \
  src/wasm/openjtalk-web/src docker 2>/dev/null | grep -vE '(/tests?/|_test\.go$|Tests/)' || true
```

### 3. 契約と gate を回す

`speaker_embedding` / `prosody_features` / `lid` などの入出力名・形状を追加・削除・改名した場合:

<!-- skill-shell-test: syntax-only -->
```bash
# 入力契約 (docs/spec/inference-input-contract.toml) とランタイムの既定値
uv run --no-sync python scripts/check_inference_input_contract.py
uv run --no-sync python scripts/check_voice_catalog_parity.py
# 書き出したモデルの入力グラフ (モデルのパスが要る。引数なしだと exit 2)
uv run --no-sync python scripts/check_onnx_inputs.py --strict \
  --expected input,input_lengths,scales,lid,prosody_features,speaker_embedding,speaker_embedding_mask \
  path/to/exported.onnx
```

`/check-cross-runtime` の `contract-tests --feature <機能> --run` と `gates --run` で、各ランタイムの契約テストも回す。

### 4. UNTOUCHED のランタイムを同じ PR で直す

ONNX グラフを変えたなら、手順 2 で UNTOUCHED のランタイムも **同じ PR で** 直す。
`/implement-cross-runtime` の手順 ③ で、ランタイムごとの担当を並列に起動する。
直せないランタイムは `docs/spec/feature-matrix.toml` のその機能の行で `gap` にし、理由を書く
(後回しの Issue は作らない)。PR 本文の `## Runtime Coverage` に全ランタイムの行を書く。

## 確認すべき事項

- [ ] 変更が ONNX 入出力グラフ (形状 / 名前 / dtype) に影響するかを把握した
- [ ] 影響するなら、全ランタイムと 2 docker の推論パスを同じ PR で更新した
- [ ] 直せないランタイムは `docs/spec/feature-matrix.toml` の `gap` に理由を書いた
- [ ] `scripts/check_inference_input_contract.py` と `scripts/check_voice_catalog_parity.py` が pass
- [ ] 書き出したモデルで `scripts/check_onnx_inputs.py --strict` が pass
- [ ] PR 本文の `## Runtime Coverage` に全ランタイムの行 (Status `changed` / `unaffected` / `gap` / `n/a`) を書いた

## トラブルシューティング

| 症状 | 対処 |
|------|------|
| canonical を触ったが他 runtime は触れていない | 「ONNX グラフは変えていない (内部リファクタのみ)」なら OK。グラフを変えたら他 runtime も追随必要 |
| `check_onnx_inputs.py` が exit 2 | モデルのパスを渡していない。`export_onnx` で書き出したモデルを渡す |
| `check_onnx_inputs.py --strict` が fail | 出力モデルの入出力 ports が `docs/spec/inference-input-contract.toml` と drift |
| 他 runtime を全部触るのが大きすぎる | `/implement-cross-runtime` の手順 ③ でランタイムごとの担当を並列に起動する。直せないものは台帳の `gap` に理由を書く |
| commit 前に呼んだら変更が出ない | 古い版の skill。`git diff origin/dev...HEAD` は commit 済みの差分しか見ない。`scripts/dev_change_scope.py` を使う |

## 関連ドキュメント

- [inference-input-contract.toml](../../../docs/spec/inference-input-contract.toml)
- [model-resolution.md](../../../docs/reference/model-resolution.md)
- [`/implement-cross-runtime`](../implement-cross-runtime/SKILL.md) — 実装の前に範囲を決める手順
- [`/check-cross-runtime`](../check-cross-runtime/SKILL.md) — ONNX 入出力以外の追随漏れ
- [PR #391 / #443 の経緯] — silent regression の参考事例
