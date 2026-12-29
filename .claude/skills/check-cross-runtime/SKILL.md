---
name: check-cross-runtime
description: `scripts/cross_runtime_check.py` の `RUNTIME_PATHS` のどれか (`src/python/`、 `src/python_run/`、 `src/rust/`、 `src/go/`、 `src/csharp/`、 `src/cpp/`、 `src/wasm/`、 `android/`、 `Sources/`) を変えたとき、 commit 前と PR 提出前に呼ぶ。 同じ規則を持つ他ランタイムと 2 docker image への追随漏れ (phonemizer / config schema / CLI flag / data 形式 / API 変更) を fail-fast 検出し、 機能 → ランタイム → 実装ファイルの表、 機能名で絞った契約テスト、 `scripts/check_*.py` から作る gate 一覧も出す。 既定は全ランタイムを同じ PR で直し、 直せないものは機能×ランタイムの台帳の gap に理由を書く。 PR #443 / #391 の silent regression パターンへの対策。 ONNX グラフ I/O 限定の姉妹 skill と新規アセット配布の姉妹 skill を補完する。
allowed-tools: Bash(python3 scripts/dev_change_scope.py *) Bash(uv run *) Bash(uvx pre-commit *) Bash(git diff *) Bash(git status *) Bash(git merge-base *) Bash(git fetch *) Bash(git ls-files *) Bash(grep *) Bash(ls *)
---

<!-- editorconfig-checker-disable-file -->

# ランタイム変更 → N ランタイム追随漏れチェック

canonical Python (`src/python_run/piper_plus/`、 `src/python/piper_train/`、
`src/python/g2p/piper_plus_g2p/`) か、 `scripts/cross_runtime_check.py` の `RUNTIME_PATHS` に列挙した
runtime targets (C# / Rust × 4 crate / Go / JS-WASM / C API / iOS SPM / Kotlin-Android /
Swift G2P) のどれかを変更した PR で、 残りの runtime targets と 2 docker image
(python-inference / webui) が **同じ振る舞いに追随しているか** を PR 提出前に確認する。
canonical Python ではなく 1 つのランタイムだけを直したとき (例: C# の SSML だけ直した) も、
同じバグが他ランタイムに残っていないかを見る。

実装の前に範囲を決める手順 (入口・読み手・同じ種類の処理の列挙、契約と共通 fixture、
ランタイムごとの担当) は `/implement-cross-runtime`。 本 skill はその最後の確認 (手順 ⑥) にも使う。

## なぜこの skill が必要か (既存 2 skill との関係)

| skill | スコープ | 補完範囲 |
|---|---|---|
| `/check-runtime-parity` | **ONNX グラフ I/O** (入出力名・形状・dtype) の変更 | 推論バックエンドだけ |
| `/check-new-runtime-asset` | **新規データファイル** (JSON/TOML/TSV) の 7 箇所 metadata 配布 | wheel/sdist 同梱漏れだけ |
| **`/check-cross-runtime` (本 skill)** | **それ以外の Python 変更** = phonemizer ロジック / config field / CLI flag / data file 形式変更 / API 変更 / docker recipe | 既存 2 skill の網からこぼれる広い領域 |

3 skill を組み合わせると、 Python canonical の変更が `RUNTIME_PATHS` の全 target + 2 docker
全部に伝播しているかを 1 PR ごとにチェックできる。

## 過去事故サマリ

| PR | Python 修正内容 | 追随漏れ | 検出方法 |
|---|---|---|---|
| **#391** | speaker_embedding 形状修正 | 5 ランタイム (Rust / Go / C# / C++ / WASM) が古い形状のまま | PR #443 で偶然発見 (silent regression) |
| **#443** | MB-iSTFT speaker_embedding 未対応の修正 | 4 runtime (Rust / Go / C# / WASM) + 2 docker image (python-inference / webui) で同じバグ | 手動レビューでようやく発見 |
| **#384** | ZH-EN loanword 辞書 schema 拡張 | Rust / Go / C# / WASM / C++ で旧 schema のままパース失敗 | CI gate を後付けで作成 |
| **#934** | `_sanitize_input` に C1 制御文字の除去を追加し 「Rust の `validate_input` と同じ」 と記載 | Python G2P でも ja / en / sv しか呼んでおらず、 Rust の `validate_input` は呼び出し元がゼロ。 ほかのランタイムは何も消していなかった | 翌日の調査で発見 → `docs/spec/input-sanitize-contract.toml` + 共通 fixture + gate を後付け |

共通パターン:

1. Python で 1 関数 / 1 schema を 「サクッと」 修正
2. ローカル `pytest` は green、 CI も Python 観点だけ通る
3. レビュアーも Python diff しか見ない
4. 別 PR / リリース後ユーザー報告で 「他ランタイム壊れている」 が判明

この skill は **PR 提出前** に local で同じ修正が他ランタイムにも入っているか
チェックリスト化する。

## スコープ判定 (何を見るか)

### Canonical Python の 3 source of truth

| カテゴリ | パス | 対応する他ランタイム |
|---|---|---|
| **A. ランタイム推論** | `src/python_run/piper_plus/*.py` (voice.py, http_server.py, text_splitter.py, timing.py, download.py) | C# / Rust core / Go / WASM / C API / iOS SPM |
| **B. G2P / phonemizer** | `src/python/g2p/piper_plus_g2p/*.py` (japanese.py, chinese.py, multilingual.py, ssml.py 等) | Rust piper-plus-g2p / Go phonemize / C# Phonemize / WASM g2p / C++ *_phonemize.cpp / Kotlin / Swift G2P |
| **C. モデルエクスポート / 学習** | `src/python/piper_train/*.py` (export_onnx.py / vits/models.py / infer_onnx.py) | **ONNX I/O 変更なら `/check-runtime-parity` を使う**。 それ以外の周辺ロジック (chunking / scaling / sentence split 等) が本 skill 対象 |

### スコープ外 (本 skill では skip)

- ONNX 入出力名 / 形状 / dtype の追加・改名 → `/check-runtime-parity`
- 新規 JSON/TOML データファイル追加 → `/check-new-runtime-asset`
- ruff format / type stub のみ → 何もしない
- `tests/`, `docs/`, `.github/workflows/`, `CHANGELOG.md`, `changelog.d/` のみ → 何もしない

## 影響度の 3 段階分類

| 影響度 | 例 | 推奨アクション |
|---|---|---|
| **軽微 (Low)** | 内部リファクタ・docstring・型注釈・テスト追加 | 他 runtime touch 不要、 PR description に明記して skip |
| **中 (Medium)** | 新規 phonemizer 関数追加 / 既存関数の挙動拡張 / 新規 CLI flag / 公開 API への field 追加 / 1 ランタイムのバグ修正 | **既定は同じ規則を持つ全ランタイムを同 PR で実装**。 直せないランタイムは `docs/spec/feature-matrix.toml` のその機能の行で `gap` にし、 理由を書く |
| **重大 (High)** | config schema 変更 / data file 形式変更 / model schema 変更 / 互換性破壊 | **`RUNTIME_PATHS` の全 target + 2 docker を同 PR で実装**。 揃わないなら merge しない (台帳の `gap` に理由を書き、 利用者に判断を仰ぐ) |

判定の目安:

- **「他 runtime に同じバグが潜むか?」** → Yes なら Medium 以上
- **「version field を bump したか?」** → Yes なら High
- **「ユーザーが直接触る面 (CLI / HTTP / library API) か?」** → Yes なら Medium 以上

## 実行手順

ブロックはどれも単独で動く (前のブロックの変数に頼らない)。macOS の `/bin/bash` 3.2 と zsh でも動く書き方にする
(`declare -A`、`${!arr[@]}`、`mapfile`、`for x in $VAR` の単語分割は使わない。`tests/scripts` の `test_skill_shell_portability.py` が検査する)。
範囲は `/precheck` と同じく、`origin/dev...HEAD` (commit 済み) と未コミットの変更の和 (`scripts/dev_change_scope.py`)。

### 1. canonical Python か runtime target が触られているか確認

```bash
CHANGED=$(python3 scripts/dev_change_scope.py --fetch --format files)
CANONICAL=$(printf '%s\n' "$CHANGED" | grep -E '^(src/python_run/piper_plus/|src/python/piper_train/|src/python/g2p/piper_plus_g2p/).*\.py$' || true)
RUNTIME=$(printf '%s\n' "$CHANGED" | grep -E '^(src/python/|src/python_run/|src/rust/|src/go/|src/csharp/|src/cpp/|src/wasm/|android/|Sources/)' || true)
if [ -z "$CANONICAL" ] && [ -z "$RUNTIME" ]; then
  echo "canonical Python も runtime target も変更されていない — 以降の手順は skip してよい"
else
  if [ -n "$CANONICAL" ]; then
    echo "=== Canonical Python 変更検出 ==="
    printf '%s\n' "$CANONICAL"
  fi
  echo "=== runtime target の変更 (同じ規則を持つ他ランタイムも見る) ==="
  printf '%s\n' "$RUNTIME"
fi
```

### 2. ONNX グラフ I/O 変更なら別 skill に委譲

```bash
# /check-runtime-parity が担う領域。merge-base からの diff なので未コミットの変更も入る
BASE=$(git merge-base origin/dev HEAD)
ONNX_IO_CHANGE=$(git diff "$BASE" -- \
  src/python/piper_train/export_onnx.py \
  src/python/piper_train/vits/models.py | \
  grep -E '^[+-].*(speaker_embedding|prosody_features|language_id|input_names|output_names)' || true)
if [ -n "$ONNX_IO_CHANGE" ]; then
  echo "WARNING: ONNX I/O 変更を検出。 /check-runtime-parity も併用すること"
fi
```

### 3. `RUNTIME_PATHS` の全 target + 2 docker の touch 状況を一覧表示

表は `scripts/cross_runtime_check.py` の `RUNTIME_PATHS` (Python のリスト) から出す。
ランタイムを足すときはそこに 1 行足す (`check_input_sanitize_contract.py` がこのリストを読む。後述)。

```bash
uv run --no-sync python scripts/cross_runtime_check.py touched
```

### 4. 機能 → ランタイム → 実装ファイル

ランタイムごとに実装の場所が違う機能の表。正本は台帳 `docs/spec/feature-matrix.toml` (`scripts/cross_runtime_check.py` の `FEATURES` がそれを読む。
下の要約はそのコピーで、`tests/scripts` の `test_cross_runtime_check.py` がずれを落とす)。
実装ファイルまでの表と、この変更で触ったファイル (**TOUCHED**)・無くなったファイル (MISSING) は次で出す:

```bash
uv run --no-sync python scripts/cross_runtime_check.py features
# 1 機能だけ: features --feature ssml  (key は docs/spec/feature-matrix.toml の [[feature]] の key)
```

<!-- cross-runtime-features:begin -->
| 機能 | 仕様 | 実装あり | 実装なし |
|---|---|---|---|
| 入力の制御文字除去 (Unicode Cc を音素化の前に消す) (`input_sanitize`) | `docs/spec/input-sanitize-contract.toml` | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | - |
| 文単位分割 (終止符で文に分け文ごとに処理、`[[ ]]` の中は切らない) (`text_splitter`) | `docs/spec/text-splitter-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| 短テキスト合成品質改善 (A: 無音パディング + 後トリム / B: noise scale 動的調整 / C: 短い平文の前後 300ms 無音) (`short_text`) | `docs/spec/short-text-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| SSML (`<speak>` / `<break>` / `<prosody rate>`) (`ssml`) | `docs/spec/ssml-contract.toml` | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Docker python-inference, Docker webui | Go G2P, Swift G2P, Kotlin Android |
| インライン音素 `[[ phonemes ]]` (テキスト中の音素直接指定) (`inline_phonemes`) | なし | Python runtime, C# CLI, Go runtime, Go CLI, C API, iOS SPM, Kotlin Android | Python G2P, C# Core, Rust core, Rust CLI, Rust G2P, Rust WASM, Go G2P, WASM npm (TTS), WASM npm (G2P), Swift G2P, Docker python-inference, Docker webui |
| raw phonemes 入力 (`--raw-phonemes`: stdin の 1 行 = 空白区切りの音素列 = 1 発話) (`raw_phonemes`) | `docs/spec/cli-flag-contract.toml` | C# CLI, C API | Python runtime, C# Core, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), iOS SPM, Docker python-inference, Docker webui |
| ストリーミング文単位合成 (入力全体を先に合成せず、文ごとに合成して返す API / CLI) (`streaming`) | `docs/spec/streaming-api-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, WASM npm (TTS), C API, iOS SPM, Docker python-inference | Go CLI, Docker webui |
| ストリーミングの途中取り消し (呼び出し側が最後の文の前に止め、残りの文を合成せずに終える) (`streaming_cancel`) | `docs/spec/streaming-api-contract.toml` | Python runtime, C# Core, Rust core, Go runtime, WASM npm (TTS), C API, iOS SPM | - |
| 音素ごとの時刻 (phoneme timing) の出力 (JSON / TSV / SRT) (`phoneme_timing`) | `docs/spec/phoneme-timing-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference | Docker webui |
| JSONL 入力 (1 行 1 発話で phoneme_ids / prosody_features / speaker_id 等を直接渡して合成) (`jsonl_input`) | `docs/spec/inference-input-contract.toml` | Python runtime, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API | C# Core, iOS SPM |
| 文と文の間の無音 (--sentence-silence、既定 0.2 秒) (`sentence_silence`) | `docs/spec/cli-flag-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM | Docker python-inference, Docker webui |
| 特定の音素の後の無音 (--phoneme-silence PHONEME:SECONDS) (`phoneme_silence`) | `docs/spec/cli-flag-contract.toml` | C# Core, Rust core, Rust CLI, Go runtime, Go CLI, C API | Python runtime, C# CLI, WASM npm (TTS), iOS SPM, Docker python-inference, Docker webui |
| 合成パラメータ (length_scale / noise_scale / noise_w) の指定 (`synthesis_scales`) | `docs/spec/inference-input-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| 指定しない合成パラメータを config.json の inference 節から取る (明示 > config > 0.4 / 1.0 / 0.5) (`config_scales_resolution`) | `docs/spec/inference-input-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| config.json の phoneme_type を読み込み時に検査する (無ければ multilingual、3 値以外はエラー) (`config_phoneme_type`) | `docs/spec/inference-input-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust WASM, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| config の phoneme_id_aliases (別名のキーを canonical と同じ ID にし、逆引きと --phoneme-silence では canonical を使う) (`phoneme_id_aliases`) | `docs/spec/phoneme-alias-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), C API, iOS SPM | - |
| speaker_embedding の幅をモデルの入力と config の speaker_embedding_dim から読み込み時に決める (192 / 256 を仮定しない) (`speaker_embedding_width`) | `docs/spec/inference-input-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| 出力音量の倍率 (--volume) (`volume`) | なし | Python runtime | C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui |
| speaker_embedding テンソルで声質を指定する (zero-shot) (`speaker_embedding_input`) | `docs/spec/inference-input-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM | Docker python-inference, Docker webui |
| 参照音声から speaker encoder で埋め込みを作る (voice cloning) (`voice_cloning`) | なし | C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS) | Python runtime, C API, iOS SPM, Docker python-inference, Docker webui |
| ONNX 入力をグラフの宣言どおりに渡し、出力を名前で読む (`onnx_runtime_feed`) | `docs/spec/onnx-io-signature.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| 不正な入力 (埋め込み・話者 ID・言語 ID・phoneme_ids・config) を推論の前に 1 行のエラーで止める (`invalid_input_rejection`) | `docs/spec/onnx-io-signature.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| config.json の値の型の誤り (と整数の範囲外) を読み込みで 1 行 `piper-plus: config: wrong-dtype` / `out-of-range` にする (`config_dtype_rejection`) | `docs/spec/inference-input-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust WASM, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| 話者 ID の指定 (`speaker_select`) | `docs/spec/inference-input-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, C API, iOS SPM, Docker python-inference, Docker webui | WASM npm (TTS) |
| テキストの入力 (--text / --input-file / stdin) (`text_input`) | なし | Python runtime, C# CLI, Rust CLI, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| 音声の出力先と形式 (ファイル・ディレクトリ・raw) (`audio_output`) | `docs/spec/audio-format-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, Docker python-inference | Docker webui |
| 出力ファイルの書き方 (合成後に直接書く・symlink と mode を保つ・std デバイスは fd へ・timing は WAV の後) と、書けないとき / ORT の実行時エラーの 1 行 (`output_file_writes`) | `docs/spec/output-file-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go CLI, WASM npm (TTS), C API, Docker python-inference | - |
| 合成後の自動再生 (`auto_play`) | なし | Python runtime, Rust core | C# CLI, Rust CLI, Go CLI, WASM npm (TTS), C API, Docker webui |
| CLI の --language (`cli_language`) | `docs/spec/cli-flag-contract.toml` | Python runtime, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| モデルの言語の集合と言語コード・言語 ID の判定 (全入口で同じ規則) (`language_resolution`) | `docs/spec/cli-flag-contract.toml` | Python runtime, C# CLI, Rust core, Rust CLI, Rust WASM, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| CLI 共通の操作 (help / version / debug / quiet) (`cli_common`) | `docs/spec/cli-flag-contract.toml` | Python runtime, C# CLI, Rust CLI, Go CLI, C API | WASM npm (TTS), Docker python-inference |
| 旧 piper 互換で受け取るだけのフラグ (--espeak-data / --tashkeel-model) (`legacy_noop_flags`) | `docs/spec/cli-flag-contract.toml` | C# CLI | Python runtime, Rust CLI, Go CLI, C API |
| CPU 推論最適化 (ORT セッション設定・warmup・.opt.onnx キャッシュ・intra threads) (`ort_session`) | `docs/spec/ort-session-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Docker python-inference, Docker webui | - |
| G2P の文単位並列 (Issue #383) (`g2p_parallelism`) | `docs/spec/ort-session-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Go runtime, Go CLI, C API, iOS SPM | Rust CLI, WASM npm (TTS), Docker python-inference, Docker webui |
| GPU / 実行デバイスの選択 (`gpu_device`) | `docs/spec/ort-provider-contract.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, C API, iOS SPM, Docker python-inference | Docker webui |
| バッチ合成 (--batch: テキストファイル 1 行 1 発話を出力ディレクトリへ) (`batch_mode`) | なし | Rust core, Rust CLI, Go CLI | Python runtime, C# CLI, C API |
| テストモード (--test-mode: ONNX 推論を飛ばして phoneme ID だけ出す) (`test_mode`) | なし | C# CLI | Python runtime, Rust CLI, Go CLI, C API |
| モデル名の解決 (エイリアス・自動ダウンロード・一覧・--config) (`model_resolution`) | `docs/spec/model-sha256-manifest.toml` | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, Docker webui | iOS SPM, Docker python-inference |
| モデルの保存先 (`model_dir`) | なし | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, C API, Docker webui | Docker python-inference |
| 既定のモデル / config を env で指定 (`default_model`) | なし | C# Core, C# CLI, Rust CLI, Go runtime, Go CLI, C API | Python runtime, WASM npm (TTS), Docker python-inference, Docker webui |
| モデルのライセンス注意表示とその抑止 (`model_notice`) | なし | Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Go runtime, Go CLI, WASM npm (TTS), C API, Docker python-inference, Docker webui | - |
| OpenJTalk 辞書の自動ダウンロードとオフライン (`dictionary_download`) | なし | C# Core, C# CLI, Rust core, WASM npm (G2P), C API, Kotlin Android | Go runtime, Go CLI, Go G2P |
| 辞書の場所の指定 (`dictionary_path`) | なし | C# Core, C# CLI, Go runtime, Go CLI, WASM npm (G2P), C API, iOS SPM, Kotlin Android | Rust core, Rust CLI, Rust G2P, Go G2P, WASM npm (TTS) |
| カスタム辞書 (JSON v1/v2 / TSV) (`custom_dict`) | なし | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Go runtime, Go CLI, Go G2P, C API, iOS SPM, Kotlin Android | WASM npm (TTS), WASM npm (G2P), Swift G2P, Docker python-inference, Docker webui |
| HTTP サーバー (TTS の HTTP API。Python http_server / Go serve / Docker の OpenAI 互換 API) (`http_server`) | なし | Python runtime, Go runtime, Go CLI, Docker python-inference | C# CLI, Rust CLI, WASM npm (TTS), C API |
| Gradio WebUI (合成画面。Python runtime 版は学習タブ付き) (`webui`) | なし | Python runtime, Docker python-inference, Docker webui | - |
| HTTP の音素タイミング エンドポイント (/api/phoneme-timing) (`phoneme_ids_http`) | `docs/spec/phoneme-timing-contract.toml` | Python runtime, Docker python-inference | Go runtime, Go CLI |
| 日本語 G2P (言語コード ja → 日本語 phonemizer) (`lang_ja`) | `docs/spec/japanese-n-variant-contract.toml` | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | iOS SPM |
| 英語 G2P (言語コード en → 英語 phonemizer) (`lang_en`) | なし | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | - |
| 中国語 G2P (言語コード zh → 中国語 phonemizer、tone1-5) (`lang_zh`) | `docs/spec/chinese-tone-contract.toml` | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | - |
| 韓国語 G2P (言語コード ko → 韓国語 phonemizer) (`lang_ko`) | なし | Python G2P, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference | Python runtime, C# Core |
| ZH-EN 混在ピンイン化 (中国語に隣接する英単語を pinyin で読む) (`zh_en_loanword`) | `docs/spec/loanword-mirrors.toml` | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android | Docker python-inference, Docker webui |
| スペイン語の音素化 (es) (`lang_es`) | なし | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | - |
| フランス語の音素化 (fr) (`lang_fr`) | なし | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | - |
| ブラジルポルトガル語の音素化 (pt / pt-BR) (`lang_pt`) | なし | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | - |
| ヨーロッパポルトガル語 (pt-PT) の方言切替 (`pt_dialect`) | `docs/spec/pt-dialect-contract.toml` | Python G2P, Python runtime, C# Core, Rust G2P, Go G2P, WASM npm (G2P), Swift G2P, Docker python-inference | C# CLI, Rust core, Rust CLI, Rust WASM, Go runtime, Go CLI, WASM npm (TTS), C API, iOS SPM, Kotlin Android, Docker webui |
| スウェーデン語の音素化 (sv) (`lang_sv`) | なし | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference | Docker webui |
| スウェーデン語の単語単位 言語判定 (per-word LID) (`swedish_lid`) | `docs/spec/swedish-lid-mirrors.toml` | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | - |
| 文字種による言語判定と多言語分割 (UnicodeLanguageDetector) (`language_detection`) | `docs/spec/language-segmentation-mirrors.toml` | Python G2P, Python runtime, C# Core, C# CLI, Rust core, Rust CLI, Rust G2P, Rust WASM, Go runtime, Go CLI, Go G2P, WASM npm (TTS), WASM npm (G2P), C API, iOS SPM, Swift G2P, Kotlin Android, Docker python-inference, Docker webui | - |
<!-- cross-runtime-features:end -->

ある機能をどれかのランタイムで変えたら、「実装あり」の全ランタイムを追随させる。「実装なし」に新しく入れるかは
`docs/spec/feature-matrix.toml` の台帳 (全ランタイムのセルに `implemented` / `n/a` / `gap`) で決め、 入れないなら台帳に理由を書く。

### 5. カテゴリ別 grep ヒント (詳細調査)

#### A. ランタイム推論 (`src/python_run/piper_plus/` を変更したとき)

```bash
# 変更された関数名を抽出 (未コミットの変更を含む)
BASE=$(git merge-base origin/dev HEAD)
git diff "$BASE" -- src/python_run/piper_plus/ | grep -E '^[+-][[:space:]]*def ' | sort -u

# 同名 / 類似シグネチャを他 runtime で grep
SYMBOL='synthesize'  # ← 上で見つけたシンボル名で置き換え
echo "=== Rust ==="; grep -rn "$SYMBOL" src/rust/piper-core/src/ 2>/dev/null | head
echo "=== Go ==="; grep -rn "$SYMBOL" src/go/piperplus/ 2>/dev/null | head
echo "=== C# ==="; grep -rn "$SYMBOL" src/csharp/PiperPlus.Core/ 2>/dev/null | head
echo "=== WASM ==="; grep -rn "$SYMBOL" src/wasm/openjtalk-web/src/ 2>/dev/null | head
echo "=== C++ ==="; grep -rn "$SYMBOL" src/cpp/ 2>/dev/null | head
```

#### B. G2P / phonemizer (`src/python/g2p/piper_plus_g2p/` を変更したとき)

Kotlin と Swift G2P は自前の phonemizer を持たないラッパー。Kotlin (`android/piper-plus-g2p/`) は
C API (`src/cpp/piper_plus_c_api.cpp` の `piper_plus_g2p_create` の言語マップ) を JNI で呼び、
Swift G2P (`Sources/PiperPlusG2P/`) は Rust の `src/rust/piper-plus-g2p/src/ffi.rs` を呼ぶ
(言語の enum は `Sources/PiperPlusG2P/Language.swift`)。なのでその 2 つは言語コードが通っているかを見る。

```bash
python3 scripts/dev_change_scope.py --format files | \
  grep -E '^src/python/g2p/piper_plus_g2p/[a-z_]+\.py$' | \
  while IFS= read -r file; do
    lang=$(basename "$file" .py)
    # WASM g2p は言語コードのディレクトリ (src/wasm/g2p/src/ja/ 等)、C++ の日本語は openjtalk_phonemize.cpp
    case "$lang" in
      japanese) code=ja ;; english) code=en ;; chinese) code=zh ;; korean) code=ko ;;
      spanish) code=es ;; portuguese) code=pt ;; french) code=fr ;; swedish) code=sv ;;
      *) code=$lang ;;
    esac
    cpp=$lang
    [ "$lang" = japanese ] && cpp=openjtalk
    echo "=== $lang ($code) phonemizer の追随確認 ==="
    echo "  Python:  $file  [canonical]"
    [ -e "src/rust/piper-plus-g2p/src/${lang}.rs" ] && echo "  Rust:    OK" || echo "  Rust:    MISSING"
    [ -e "src/go/phonemize/${lang}.go" ] && echo "  Go:      OK" || echo "  Go:      MISSING"
    ls src/csharp/PiperPlus.Core/Phonemize/ 2>/dev/null | grep -i "$lang" >/dev/null && echo "  C#:      OK" || echo "  C#:      要確認"
    [ -e "src/wasm/g2p/src/${code}" ] && echo "  WASM:    OK" || echo "  WASM:    MISSING"
    [ -e "src/cpp/${cpp}_phonemize.cpp" ] && echo "  C++:     OK" || echo "  C++:     MISSING"
    grep -q "\"${code}\"" src/cpp/piper_plus_c_api.cpp 2>/dev/null && echo "  Kotlin:  C API が \"$code\" を持つ" || echo "  Kotlin:  要確認 (C API の言語マップ)"
    grep -q "\"${code}\"" src/rust/piper-plus-g2p/src/ffi.rs 2>/dev/null && echo "  Swift:   ffi.rs が \"$code\" を持つ" || echo "  Swift:   要確認 (ffi.rs / Language.swift)"
  done
```

#### C. モデルエクスポート / 学習周辺 (`src/python/piper_train/` の非 ONNX-I/O 変更)

```bash
# 例: infer_onnx.py の chunking / scaling ロジックを変更したとき、
# 同じロジックが他 runtime にも存在するかを確認
BASE=$(git merge-base origin/dev HEAD)
git diff "$BASE" -- src/python/piper_train/infer_onnx.py | \
  grep -E '^\+' | grep -iE '(scale|chunk|silence|split|trim)' | head
```

### 6. 機能名で絞った契約テストを各ランタイムで回す

各ランタイムのテストから、パスに `contract` / `parity` (または機能ごとの名前) を含むものを選び、
ランタイムごとの実行コマンド (pytest / `cargo test -p <crate> --test` / `go test -run` / `dotnet test --filter` /
`node --test` / `ctest -R` / gradle / swift test) を出す。Kotlin と Swift はコマンドを出すだけで回さない (CI で確かめる)。

```bash
# 一覧とコマンドだけ (回さない)
uv run --no-sync python scripts/cross_runtime_check.py contract-tests
# 1 機能・1 ランタイムに絞る
uv run --no-sync python scripts/cross_runtime_check.py contract-tests --feature ssml --runtime go
```

回すときは `--run` を付ける (失敗が 1 つでもあれば exit 1):

<!-- skill-shell-test: syntax-only -->
```bash
uv run --no-sync python scripts/cross_runtime_check.py contract-tests --feature ssml --run
```

### 7. CLI / config / schema の version field 変更チェック

`docs/spec/*.toml` 内の `version` / `schema_version` を bump したかを確認:

```bash
BASE=$(git merge-base origin/dev HEAD)
SPEC_VERSION_CHANGE=$(git diff "$BASE" -- 'docs/spec/*.toml' | \
  grep -E '^[+-].*(version|schema_version) *=' || true)
if [ -n "$SPEC_VERSION_CHANGE" ]; then
  echo "=== Spec version 変更検出 — 影響度 High の可能性 ==="
  printf '%s\n' "$SPEC_VERSION_CHANGE"
  echo "次の手順 8 で、この変更で動く gate を全部回す"
fi
```

### 8. この変更で動く sync gate を回す (影響度 Medium 以上)

gate の一覧は手で書かず、`scripts/check_*.py` から作る。各 gate を `.pre-commit-config.yaml` の hook
(`files:`) と CI workflow (`paths:`) に結び付け、この変更のファイルで動くものに印を付ける。
PR 提出前に local で通しておく (CI で気付くと cycle of shame)。

```bash
# この変更で動く gate (--all で全 gate)
uv run --no-sync python scripts/cross_runtime_check.py gates
```

回すときは `--run`。pre-commit の hook がある gate は `uvx pre-commit run <hook> --files ...`、
CI だけで動く gate は workflow の `run:` 行で回す (CI の文脈が要るものは skip と表示する):

<!-- skill-shell-test: syntax-only -->
```bash
uv run --no-sync python scripts/cross_runtime_check.py gates --run
```

一覧から読み取りにくい規則:

| Python 変更箇所 | 走らせるべき gate と注意 |
|---|---|
| `chinese.py` (loanword 関連) | `check_loanword_consistency.py` + `check_loanword_forward_compat.py` |
| `phonemize/` の PUA テーブル | `check_pua_consistency.py` |
| 言語コード追加・変更 | `check_language_id_map_contract.py` |
| 辞書フォーマット変更 | `check_dictionary_consistency.py` + `check_dictionary_versions.py` |
| 新規 CLI flag 追加 | `check_cli_flag_parity.py` |
| SSML 機能拡張 | `check_ssml_contract.py` |
| `text_splitter.py` 変更 | `check_text_splitter_contract.py` |
| streaming API 変更 (入口の改名・削除・移動を含む) | `check_streaming_api_contract.py` (契約の `entry_points` がソースに定義として実在するか) |
| `speaker_encoder/` 変更 | `check_speaker_encoder_contract.py` |
| 短テキスト戦略変更 | `check_short_text_contract.py` |
| PT BR/EU 切替変更 | `check_pt_dialect_contract.py` |
| Swift G2P 変更 | `check_swift_g2p_contract.py` |
| `_sanitize_input` / `strip_control_chars` / 各言語の入口 / `docs/spec/input-sanitize-contract.toml` / `tests/fixtures/g2p/input_sanitize_cases.json` | `check_input_sanitize_contract.py`。 契約の全ランタイム (`[[runtime]]`) が `enforced` で、 変更が全ランタイムに入っているかを見る。 「他ランタイムと同じ」 と書く前に、 相手側の関数の呼び出し元を grep で確かめる。 ラッパー (Kotlin JNI / Swift FFI) は C 文字列や modified UTF-8 で NUL が届かないので、 下の層が消すことに頼らずラッパー側でも消す |
| `scripts/cross_runtime_check.py` の `RUNTIME_PATHS` に新しいランタイムを足す | `check_input_sanitize_contract.py`。 gate はこのリストを AST で読む (各行は `("名前", "パス/")` のリテラル)。 `docs/spec/input-sanitize-contract.toml` の `[coverage]` にそのパスの行が無いと gate が落ちる。 制御文字を消すランタイムを `[[runtime]]` に書き (関数・入口・`tests/fixtures/g2p/input_sanitize_cases.json` を読む consumer test)、 `[coverage]` にパス → ランタイム名の行を足す |

### 9. Docker image の追随確認 (PR #443 の盲点)

`src/python_run/piper_plus/` 変更時は、 ベースとなる docker image 2 個も touch されて
いるかを確認 (Python ランタイムを wheel として再 install するだけで OK な場合と、
recipe を変える必要がある場合がある):

```bash
CHANGED=$(python3 scripts/dev_change_scope.py --format files)
echo "=== Docker image の touch 状況 ==="
for d in docker/python-inference docker/webui; do
  if printf '%s\n' "$CHANGED" | grep -q "^${d}/"; then
    echo "  [TOUCHED  ] $d"
  else
    echo "  [UNTOUCHED] $d  <-- Python wheel の bump で十分か確認"
  fi
done

# requirements.txt / pyproject 内の piper-plus pin が古いか確認
grep -rn 'piper-plus' docker/python-inference/ docker/webui/ 2>/dev/null | \
  grep -E '(==|>=|~=)' | head
```

## 確認すべき事項 (チェックリスト)

PR 提出前にメンタルチェック:

- [ ] canonical Python の変更カテゴリ (A: 推論 / B: G2P / C: 学習) を分類した
- [ ] 影響度 (Low / Medium / High) を判定した
- [ ] Low 以外なら他 runtime の touch 状況を手順 3 (`cross_runtime_check.py touched`) で確認した
- [ ] Medium 以上なら、 同じ規則を持つ全ランタイムを同 PR で更新した (直せないものは `docs/spec/feature-matrix.toml` の `gap` に理由)
- [ ] High なら `RUNTIME_PATHS` の全 target + 2 docker を同 PR で更新した (揃わないなら merge しない)
- [ ] 手順 6 の契約テストと、手順 8 でこの変更で動く `scripts/check_*.py` gate を local で pass
- [ ] `docs/spec/*.toml` の version bump が必要か検討した
- [ ] PR description に 「Python canonical + N 他ランタイム追随」 を明記
- [ ] PR 本文の `## Runtime Coverage` に全ランタイムの行 (Status `changed` / `unaffected` / `gap` / `n/a` と Test / Reason) を書き、 手順 3 の `touched` の出力と食い違っていない
- [ ] ONNX I/O 変更なら `/check-runtime-parity` も併用した
- [ ] 新規データファイル追加なら `/check-new-runtime-asset` も併用した
- [ ] `scripts/cross_runtime_check.py` の `RUNTIME_PATHS` にランタイムを足したなら、 `docs/spec/input-sanitize-contract.toml` に `[[runtime]]` と `[coverage]` の行を足し、 共通 fixture (`tests/fixtures/g2p/input_sanitize_cases.json`) を読むテストを書いた

## 影響度別 quick action

### Low (内部リファクタ・テスト追加・docstring)

```text
PR description に以下を明記:
  > Python のみ変更。 他 runtime への追随不要 (内部リファクタ)。
  > /check-cross-runtime: skip (Low)
```

### Medium (新機能・CLI flag・API field 追加・1 ランタイムのバグ修正)

1. 同じ規則を持つ **全ランタイムを同 PR で実装** (手順は `/implement-cross-runtime`)
2. 直せないランタイムは `docs/spec/feature-matrix.toml` の `gap` に理由を書き、 PR 本文の `## Runtime Coverage` で `gap` にする
3. follow-up issue に後回しにしない

### High (config schema / data 形式 / 互換性破壊)

1. **`RUNTIME_PATHS` の全 target + 2 docker を同 PR** で実装する
2. 揃わないなら merge しない。 台帳の `gap` に理由を書き、 利用者に判断を仰ぐ
3. `docs/spec/*.toml` の version bump
4. `docs/migration/` にマイグレーションガイド追加

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| Python 変更が大きすぎて何が canonical か分からない | `git diff --stat origin/dev...HEAD` で行数の多いファイルから 3 カテゴリ (A/B/C) に分類 |
| 影響度判定に迷う | 「他 runtime に同じバグが潜むか?」 を考える。 Yes なら Medium 以上 |
| sync gate が無い領域を触ってしまった | `scripts/check_dictionary_consistency.py` をテンプレートに新規 gate を作成 (`/check-new-runtime-asset` 参照) |
| 全 runtime 同 PR が大きすぎる | `/implement-cross-runtime` の手順 ③ でランタイムごとの担当を並列に起動する。 それでも直せないものは台帳の `gap` に理由を書く (follow-up issue にしない) |
| docker image の wheel pin が古い | `docker/*/requirements.txt` または `pyproject.toml` で `piper-plus==X.Y.Z` を bump |
| CI で sync gate fail | 該当 sync gate の PAIRS / mirror に追加する canonical entry が漏れている可能性 |
| `declare: -A: invalid option` / `bad substitution` | 古い版の skill。macOS の bash 3.2 と zsh は連想配列を持たない。表は `scripts/cross_runtime_check.py` から出す |

## 関連ドキュメント / skill

- 実装手順: [`/implement-cross-runtime`](../implement-cross-runtime/SKILL.md) — 範囲の確定 → 契約と fixture → ランタイム別の担当 → Runtime Coverage
- 姉妹 skill: [`/check-runtime-parity`](../check-runtime-parity/SKILL.md) — ONNX グラフ I/O 限定
- 姉妹 skill: [`/check-new-runtime-asset`](../check-new-runtime-asset/SKILL.md) — 新規データファイル 7 箇所配布
- 姉妹 skill: [`/check-loanword`](../check-loanword/SKILL.md) — ZH-EN loanword 10 runtime mirror + 8 fixture mirror 同期
- 姉妹 skill: [`/check-pua`](../check-pua/SKILL.md) — PUA テーブル / fixture / config 整合
- 仕様: `docs/spec/inference-input-contract.toml`
- 仕様: `docs/spec/short-text-contract.toml`
- 仕様: `docs/spec/text-splitter-contract.toml`
- 仕様: `docs/spec/phoneme-timing-contract.toml`
- マイグレーション: `docs/migration/v1.11-to-v1.12.md`
- 新規データファイルは `/check-new-runtime-asset` の 7 箇所すべてに配る。1 箇所でも漏れると wheel / sdist に入らず、インストールした先で読めない
- PR #391 / PR #443 — Python のみ修正 → N runtime 追随漏れ silent regression の参考事例
- PR #384 — ZH-EN loanword schema 拡張で 5 runtime fail の事例
