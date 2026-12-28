# Contract / Specification Index

piper-plus の **ランタイム横断の仕様・整合契約** の目次。`.toml` 形式で、対応する CI gate が読み取ります。

設計書 / 運用 SOP / テストマトリクスなどの `.md` 文書は [`../reference/`](../reference/README.md) を参照。

## Core Contracts

ランタイム横断の形式・数値規則・対応範囲を定める契約。byte-for-byte 一致、数値の許容差、未対応項目は各契約と検査スクリプトで定義します。G2P 専用の Kotlin/Android などには音声合成の契約を適用しません。

| 仕様 | パス | 適用範囲 |
|------|------|--------|
| PUA マッピング | [`pua-contract.toml`](pua-contract.toml) | Python/Rust/Go/C++/C#/WASM/Swift/Kotlin |
| Phoneme Set バージョン | [`phoneme-set-version.toml`](phoneme-set-version.toml) | live 185 シンボル (`1.1`) + 出荷済み snapshot 173 (`1.0`) / PUA v2 |
| 音素タイミング | [`phoneme-timing-contract.toml`](phoneme-timing-contract.toml) | 対応する推論ランタイムの JSON/TSV/SRT 出力 |
| Audio Format | [`audio-format-contract.toml`](audio-format-contract.toml) | WAV 出力 |
| Audio Parity | [`audio-parity-contract.toml`](audio-parity-contract.toml) | 推論ランタイム間の WAV 階層化等価性 (peak RMS / chromaprint / mel-spec) |
| Streaming API | [`streaming-api-contract.toml`](streaming-api-contract.toml) | 文単位の streaming 入口 (各ランタイムの実在する関数を gate がソースで照合) |
| Text Splitter | [`text-splitter-contract.toml`](text-splitter-contract.toml) | 句読点ベース文分割 |
| Short-text 戦略 | [`short-text-contract.toml`](short-text-contract.toml) | Strategy A/B/C |
| SSML | [`ssml-contract.toml`](ssml-contract.toml) | `<speak>` / `<break>` / `<prosody rate>` |
| 推論入力 | [`inference-input-contract.toml`](inference-input-contract.toml) | scales / language_id 正規化 |
| ONNX エクスポート | [`onnx-export-contract.toml`](onnx-export-contract.toml) | EMA / FP16 / emb_lang 統一 |
| ONNX 入出力シグネチャ | [`onnx-io-signature.toml`](onnx-io-signature.toml) | モデル種別ごとの入出力の名前・dtype・rank・動的軸と、種別によらないグラフの規則 (opset・IR version・演算子の domain と許可リスト・重みと I/O の precision)。`check_onnx_inputs.py --signature` と、export のたびの `onnx_validation.validate_export(signature=...)` が使う |
| ONNX 互換性の表 | [`onnx-compat-matrix.toml`](onnx-compat-matrix.toml) | モデル × ランタイム × 検査のセル (`checked` / `gap` / `n/a`)。`onnx_compat_report.py check-matrix` が表と fixture を照合し、`runtime-parity-deep.yml` の compare と `public-base-runtime.yml` の summarize が各セルの結果を出す |
| CLI フラグ | [`cli-flag-contract.toml`](cli-flag-contract.toml) | CLI parity とランタイム別の未対応項目 |
| 言語 ID マップ | [`language-id-map-contract.toml`](language-id-map-contract.toml) | ja=0 ~ sv=6 (拡張: ko=7) |
| PT 方言 | [`pt-dialect-contract.toml`](pt-dialect-contract.toml) | BR / EU 切替 |
| 日本語 N バリアント | [`japanese-n-variant-contract.toml`](japanese-n-variant-contract.toml) | 「ん」の 4 allophone 規則 (8 G2P ランタイム) |
| 日本語の疑問マーカー | [`japanese-question-marker-contract.toml`](japanese-question-marker-contract.toml) | 文末の空白と閉じ括弧を飛ばして EOS (`?` / `?!` / `?.` / `?~` / `$`) を決める規則 (共通 fixture `tests/fixtures/g2p/ja_question_marker_cases.json`) |
| 中国語声調 | [`chinese-tone-contract.toml`](chinese-tone-contract.toml) | `tone1`〜`tone5` 音素 token と PUA mapping |
| CJK 句読点 | [`cjk-punctuation-contract.toml`](cjk-punctuation-contract.toml) | 言語判定で neutral 扱いする範囲と Latin 系 segment での置換 |
| Checkpoint 互換 | [`checkpoint-compat-contract.toml`](checkpoint-compat-contract.toml) | 公開 checkpoint の key → shape snapshot (strict load 検査) |
| ORT セッション | [`ort-session-contract.toml`](ort-session-contract.toml) | warmup / cache / threads |
| ORT プロバイダ | [`ort-provider-contract.toml`](ort-provider-contract.toml) | EP 選択優先度 |
| Speaker Encoder | [`speaker-encoder-contract.toml`](speaker-encoder-contract.toml) | legacy ECAPA-TDNN の mel front end と E2E cosine (2 層、共通 fixture `test/fixtures/speaker_encoder_golden.json`。説明は [`docs/reference/speaker-encoder-contract.md`](../reference/speaker-encoder-contract.md)) |
| Swift G2P FFI | [`swift-g2p-contract.toml`](swift-g2p-contract.toml) | iOS / macOS FFI ABI |
| 入力の制御文字 | [`input-sanitize-contract.toml`](input-sanitize-contract.toml) | 音素化の前に制御文字を消す規則 (全 G2P / TTS ランタイム、共通 fixture `tests/fixtures/g2p/input_sanitize_cases.json`) |

## Versions & Manifests

| 仕様 | パス | 用途 |
|------|------|------|
| Release バージョン | [`release-versions.toml`](release-versions.toml) | package version の単一ソース |
| Dictionary バージョン | [`dictionary-versions.toml`](dictionary-versions.toml) | 外部辞書 SHA-256 pin |
| Dictionary mirrors | [`dictionary-mirrors.toml`](dictionary-mirrors.toml) | WASM 配布 mirror |
| Loanword mirrors | [`loanword-mirrors.toml`](loanword-mirrors.toml) | ZH-EN JSON のランタイムデータ・テスト fixture mirror |
| Swedish LID mirrors | [`swedish-lid-mirrors.toml`](swedish-lid-mirrors.toml) | sv function-word JSON のランタイムデータ・テスト fixture mirror |
| Language segmentation mirrors | [`language-segmentation-mirrors.toml`](language-segmentation-mirrors.toml) | 多言語テキストの言語分割の規則と、共通 fixture `language_segmentation_cases.json` の mirror (Issue #1095) |
| Dependency floors | [`dependency-floors.toml`](dependency-floors.toml) | Python 依存のセキュリティ下限 version |
| Model SHA-256 | [`model-sha256-manifest.toml`](model-sha256-manifest.toml) | 公式モデル hash |

## CI Baselines & Allowlists

既存の状態を上限・許可リストとして固定し、新規の悪化だけを検出する設定です。

| 仕様 | パス | 用途 |
|------|------|------|
| Cargo.lock 重複 | [`cargo-lock-duplicates-baseline.toml`](cargo-lock-duplicates-baseline.toml) | 同名 crate の複数 version 併存数 (実数と一致させる。重複が減ったら下げる) |
| Lockfile サイズ | [`lockfile-size-baseline.toml`](lockfile-size-baseline.toml) | 各 lockfile の byte size baseline (+20% warning / +50% fail) |
| unwrap 密度 | [`unwrap-density-budget.toml`](unwrap-density-budget.toml) | Rust crate 別の `.unwrap()` / `.expect()` / `panic!` 密度上限 |
| continue-on-error | [`continue-on-error-allowlist.toml`](continue-on-error-allowlist.toml) | workflow の `continue-on-error` 許可リスト |
| Test skip | [`test-skip-allowlist.toml`](test-skip-allowlist.toml) | CI で skip してよいテストの許可リスト |
| OpenJTalk 版の既知のずれ | [`openjtalk-version-known-drift.toml`](openjtalk-version-known-drift.toml) | cmake と違う pyopenjtalk-plus の版を使ってよいファイル・版・Issue・理由 (#1048 / #1075) |
| Mutation testing | [`mutation-testing.toml`](mutation-testing.toml) | mutation testing の対象・テスト・`break` score |
| テストと helper の起動条件 | [`test-trigger-map.toml`](test-trigger-map.toml) | ランタイムのテストを回す workflow の対応表と、paths に入れない helper / fixture / Docker の `COPY` 元の許可リスト (#1113) |

## CI / Repository Policy

| 仕様 | パス | 用途 |
|------|------|------|
| Artifact 保持期間 | [`artifact-retention-contract.toml`](artifact-retention-contract.toml) | GitHub Actions `retention-days` のカテゴリ |
| Test retry | [`test-flake-retry-contract.toml`](test-flake-retry-contract.toml) | ランタイム別の flaky test retry 方針 |
| Doc examples | [`doc-examples-contract.toml`](doc-examples-contract.toml) | `docs/` の fenced code block の分類・実行方針 |
| Deferred proposals | [`wave3-deferred-proposals.toml`](wave3-deferred-proposals.toml) | Wave 3/5/6 で個別 PR に回した提案の集約 (多くは未実装。記載パスは予定のものを含む) |
| 機能 × ランタイム台帳 | [`feature-matrix.toml`](feature-matrix.toml) | 利用者から見える振る舞いごとに、全ランタイムのセル (implemented / n/a / gap)。env 変数・CLI フラグ・言語コードの在庫も照合 (下の「機能 × ランタイム台帳の書き方」) |
| 実装逆引きマップ | `_implementation-map.auto.toml` (commit しない) | 各 toml が参照する実装パスの自動生成 dump。必要なときに `uv run python scripts/build_spec_implementation_map.py` (または `--stdout`) で手元に作る。spec を触る PR ごとに作り直して commit すると衝突するため `.gitignore` 済み。enforce しない |

## 新しい契約の作り方

新しい契約は [`_template-contract.toml`](_template-contract.toml) をコピーして作ります。どの契約にも共通の節は次の 3 つです。

- `[meta]` — `spec_version` / `issue` / `forward_compat_policy`。
- `[[consumers]]` — 規則を各ランタイムに守らせるテストの一覧。ランタイムの一覧は [`scripts/runtime_registry.py`](../../scripts/runtime_registry.py) の 1 か所だけにあり、その全ランタイムに 1 行ずつ (1 行で複数ランタイムをまとめてよい) `status = "covered"` / `"n/a"` / `"gap"` を書きます。`covered` はテストのパスと、そのテストがコードで呼ぶ本番の入口 (`entry_points`: 公開 API・CLI の処理・言語コード → phonemizer の分岐) が必須で、テストは共通 fixture (`[consumer_defaults] fixture`) をコード中のパスの文字列で開きます。`n/a` と `gap` は理由が必須です (`issue` は、同じ件を指す open の Issue があるときだけ書きます)。行が 0 件の契約、行の無いランタイム、入口をコメントや文字列でしか書かないテスト、同じ名前の関数を定義するだけで呼ばないテストは落ちます。
- `[[known_differences]]` — 規則から外れているランタイム・値。`reason` が必須で、`issue` (同じ件を指す open の Issue) や `until` (TOML の日付) は書いたときだけ形を検査します。既存の契約の `[[skips]]` / `exceptions` / `exemptions` / `limitations` / `deferred` / `drift` / `known_divergences` / `divergent_cases` も `reason` が必須です。

検査は [`scripts/check_contract_consumers.py`](../../scripts/check_contract_consumers.py) (共通ライブラリ [`scripts/contract_consumers.py`](../../scripts/contract_consumers.py)) が全 `docs/spec/*.toml` に対して行います。ランタイムを足すときは `scripts/runtime_registry.py` に 1 行足すと、`[[consumers]]` を持つ全契約がその行を求めて落ちます。

## 機能 × ランタイム台帳の書き方

[`feature-matrix.toml`](feature-matrix.toml) は、利用者から見える振る舞い (CLI フラグ・env 変数・言語・契約のある機能) ごとに、すべてのランタイムの対応を 1 か所に書く台帳です。`scripts/check_feature_matrix.py` (pre-commit `feature-matrix-contract`、CI `lint-gates.yml`) が検査します。

- **新しい振る舞いを足す PR は、台帳に `[[feature]]` を足す。** 既存の振る舞いを別のランタイムに広げる PR は、そのセルを書き換える。
- **全ランタイムのセルを埋める。** ランタイムの一覧は `scripts/cross_runtime_check.py` の `RUNTIME_PATHS` から導く (台帳には書かない)。`RUNTIME_PATHS` に行を足すと、全機能にそのランタイムのセルが要る。
- セルは次のどれか:
  - `implemented` — `files` (実装) と `tests` と `refs`。各テストファイルは test を宣言し、`refs` のどれかをコードで参照する (fixture 名は文字列のパス、`--flag` は文字列の中のトークン、それ以外は識別子か文字列そのもの。コメントと docstring は数えない)。本番の入口 (公開 API・CLI) を通すテスト、共通 fixture を読むテストを書く。別ランタイムの実装を出すだけのラッパーは `via = "<ランタイム>"` で、`tests` を省いてよい。
  - `n/a` — `reason`。そのランタイムにこの振る舞いの入口が無い (G2P 専用のパッケージに合成の機能、など)。
  - `gap` — `reason`。入口はあるのに振る舞いが無い・違う。直していない差を正直に書く。
- **env 変数の差もセルに書く。** 機能の `env` に載せた変数を、`implemented` (via 以外) のセルは読むか、代わりに読むファイルを `env_elsewhere` (`{ 変数 = "パス" }`、そのファイルのコードが読むことを gate が確かめる) に書くか、読まない理由を `env_missing` (`{ 変数 = "理由" }`) に書く。`env_missing` は gap に数える。
- **gap は増やせない。** gap の数 (`gap` のセル + `env_missing` の項目) は `max_gaps` と一致しないと落ちる。gap を足す PR は落ち、gap を閉じた PR は `max_gaps` を下げるまで落ちる (ratchet)。新しい振る舞いは、当てはまる全ランタイムで実装するか、できない理由を PR に書いてレビューを通す。
- **在庫は機械で集める。** ランタイムのコード (テストを除く) が読む `PIPER_PLUS_*` env 変数、`[[inventory.cli]]` の CLI が宣言するフラグ、`[[inventory.languages]]` の言語コードは、どれかの機能の `env` / `cli_flags` / `language` に載っていないと落ちる。env 変数を読むランタイムのセルは `implemented`、フラグを宣言する CLI のセルは `n/a` 以外。利用者が設定しない内部の env 変数 (子プロセスへの受け渡しなど) は `[inventory.env_exempt]` に理由を書く。コードから消えた項目が台帳に残っていても落ちる。
- 契約 toml がある機能は `contract = "docs/spec/<x>.toml"` と `gates` を書く。`/check-cross-runtime` の `features` はこの台帳を読む。

## ファイル命名規則

- `*-contract.toml` — ランタイム横断の形式・数値規則・対応範囲の契約
- `*-versions.toml` / `*-mirrors.toml` — バージョン pin / mirror リスト
- `*-manifest.toml` — 公式アセットの hash
- `*-baseline.toml` / `*-budget.toml` / `*-allowlist.toml` / `*-floors.toml` — 既存状態の上限・許可リスト・下限 (新規の悪化だけを検出)
- `_*.auto.toml` — スクリプトが生成するファイル (手編集しない)
- `_template-*.toml` — 新しい契約の雛形 (コピーして使う)

## CI Gate

対応する `scripts/check_*.py` が spec を参照し、各 workflow で設定された範囲を検査します。すべてのモデル・実機・品質を検証する意味ではありません。

- `check_loanword_consistency.py` ← `loanword-mirrors.toml`
- `check_phoneme_set_version.py` ← `phoneme-set-version.toml`
- `check_version_manifest_sync.py` ← `release-versions.toml`
- `check_cli_flag_parity.py` ← `cli-flag-contract.toml`
- `check_feature_matrix.py` ← `feature-matrix.toml`

その他の多くの toml も、冒頭コメントに対応する検査スクリプト (`scripts/check_*.py`) を記載しています。

Ruff の pin 同期は `check_ruff_version_sync.py` が `pyproject.toml`、pre-commit、Python lint workflow を直接照合します。
