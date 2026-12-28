# Model Contribution Guide / モデル投稿ガイド

piper-plus モデル Zoo へモデルを投稿するためのガイドラインです。
コミュニティのモデル投稿を歓迎します。

This guide explains how to contribute a trained model to the piper-plus model zoo.
Community contributions are welcome.

---

## 目次 / Table of Contents

1. [概要 / Overview](#概要--overview)
2. [前提条件 / Prerequisites](#前提条件--prerequisites)
3. [データセット要件 / Dataset Requirements](#データセット要件--dataset-requirements)
4. [ライセンスポリシー / License Policy](#ライセンスポリシー--license-policy)
5. [品質チェックリスト / Quality Checklist](#品質チェックリスト--quality-checklist)
6. [ファインチューニング手順 / Fine-tuning Steps](#ファインチューニング手順--fine-tuning-steps)
7. [ONNX エクスポート手順 / ONNX Export Steps](#onnx-エクスポート手順--onnx-export-steps)
8. [voices.json エントリ / voices.json Entry](#voicesjson-エントリ--voicesjson-entry)
9. [投稿プロセス / Submission Process](#投稿プロセス--submission-process)
10. [FAQ](#faq) <!-- markdownlint-disable-line MD051 -->

---

## 概要 / Overview

piper-plus は 6 言語 (JA/EN/ZH/ES/FR/PT) に対応するマルチリンガル TTS モデルを提供しています。
コミュニティメンバーは、6 言語ベースモデルからファインチューニングしたモデルを投稿できます。
投稿されたモデルはレビュー後に `piper_plus_voices.json` へ登録されます。
各 runtime の catalog/release 同期が完了した runtime で `--model <name>`
を利用できます。登録だけで全 runtime への公開が完了するわけではありません。

piper-plus provides multilingual TTS models supporting 6 languages (JA/EN/ZH/ES/FR/PT).
Community members can submit models fine-tuned from the 6-language base model.
Accepted models are registered in `piper_plus_voices.json`; each runtime must
sync its catalog/release before `--model <name>` is available there.

---

## 前提条件 / Prerequisites

モデルを投稿するには、以下の条件を満たす必要があります。

| 条件 | 詳細 |
|------|------|
| ベースモデル | 公開 `zs-v1` bundle ([revision `3620ed78`](https://huggingface.co/ayousanz/piper-plus-base/tree/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1)) の `base.ckpt` 等からファインチューニングしたもの。これは機能確認済みの実験 bundle で、品質承認済みモデルを意味しません |
| エクスポート形式 | ONNX (FP16) — `export_onnx.py` でエクスポート済み |
| 品質チェック | 全 6 言語で推論テスト済み |
| ライセンス | MIT 互換のライセンス (後述) |
| HuggingFace | モデルを HuggingFace にアップロード済み |

公開 `zs-v1` のファイルを直接指定する最小の Python 動作確認は、公開
`piper-plus` 2.0.0 で実施済みです。これはダウンロードした ONNX/config を
使えることを示すだけで、公開済み 2.0.0/2.0.1 に新しい model alias が
存在することを示しません。alias の追加は source の catalog 更新と次回
release の対象として扱い、リリース後に各 runtime を同期してください。

---

## データセット要件 / Dataset Requirements

### 発話数

| 用途 | 最小発話数 | 推奨 |
|------|-----------|------|
| ファインチューニング | 100 | 1,000+ |
| 事前学習 (新規ベースモデル) | 10,000+ | 50,000+ |

### 音声仕様

| 項目 | 値 |
|------|-----|
| サンプリングレート | 22,050 Hz |
| チャンネル | モノラル (mono) |
| フォーマット | WAV (16-bit PCM) |
| SNR | > 15 dB |
| 発話長 | 1 -- 15 秒 (推奨) |

### データセット構成

LJSpeech 形式 (フラットディレクトリ + `metadata.csv`) を使用してください。

```text
dataset/
  wavs/
    utterance_001.wav
    utterance_002.wav
    ...
  metadata.csv          # format: id|text|normalized_text
```

`python -m piper_train.preprocess` は `--output-dir` に `config.json` と
`dataset.jsonl` (発話ごとの音素と phoneme ID) を書き出します。

---

## ライセンスポリシー / License Policy

piper-plus は MIT ライセンスです。投稿モデルには以下のライセンスポリシーが適用されます。

### 許可されるライセンス (Allowed)

| ライセンス | 備考 |
|-----------|------|
| CC0-1.0 | パブリックドメイン |
| CC-BY-4.0 | 帰属表示のみ |
| CC-BY-SA-4.0 | 帰属表示 + 継承 |
| Apache-2.0 | |
| MIT | |

### 条件付きで許可 (Conditional)

| ライセンス | 条件 |
|-----------|------|
| CC-BY-NC-4.0 | 非商用のみ。Model Card に **non-commercial use only** と明記すること |

### 不可 (Prohibited)

| ライセンス | 理由 |
|-----------|------|
| GPL / LGPL / AGPL | piper-plus MIT との互換性なし |
| SSPL / BSL | 商用利用制限 |

### データソースのライセンス

モデルのライセンスに加えて、学習に使用したデータセットのライセンスも明記してください。
例: 「モデル: CC-BY-4.0 / データ: LJSpeech (CC0-1.0)」

---

## 品質チェックリスト / Quality Checklist

投稿前に、以下の全項目を確認してください。

- [ ] **6 言語推論テスト完了** -- 以下のテスト文で各言語の音声を生成し、品質を確認
  - JA: 「こんにちは、今日は良い天気ですね。」
  - EN: "Hello, how are you today?"
  - ZH: "你好，今天天气很好。"
  - ES: "Hola, como estas hoy?"
  - FR: "Bonjour, comment allez-vous?"
  - PT: "Ola, como voce esta hoje?"
- [ ] **音声長が妥当** -- テスト文で 1 -- 10 秒の範囲
- [ ] **FP16 ONNX エクスポート済み** -- `export_onnx.py` でエクスポート (デフォルトで FP16)
- [ ] **config.json の `num_symbols` が 173** -- 6 言語ベースモデルと一致
- [ ] **Model Card (README.md) 作成済み** -- HuggingFace リポジトリに配置
- [ ] **md5_digest 計算済み** -- ONNX ファイルと config.json の MD5 ハッシュを計算

`md5_digest` はこの repository の voices catalog の現行フィールドです。
公開 `zs-v1` bundle 自体は revision 固定と `SHA256SUMS` を使うため、Model
Card には使用した bundle revision と hash も記録してください。

### md5_digest の計算方法

```bash
# macOS
md5 -q model.onnx
md5 -q config.json

# Linux
md5sum model.onnx
md5sum config.json
```

---

## ファインチューニング手順 / Fine-tuning Steps

piper-plus 公開 `zs-v1` bundle の `base.ckpt` (v7 epoch 32 / step
216326、571 話者、6 言語、173 symbols) からのシングルスピーカー
ファインチューニング手順です。bundle は機能確認済みの実験版であり、
品質承認済みという意味ではありません。別の checkpoint を使う場合は
revision、config、音素・言語 ID を Model Card に記録してください。

### 1. データセット準備

```bash
# LJSpeech形式を前処理（日本語のシングルスピーカー。base と同じ 6 言語の経路）
uv run python -m piper_train.preprocess \
  --language ja-en-zh-es-fr-pt \
  --input-dir /path/to/your/ljspeech \
  --output-dir /path/to/preprocessed \
  --dataset-format ljspeech \
  --single-speaker \
  --sample-rate 22050

# 公開 base の phoneme/language ID に合わせる
uv run python scripts/prepare_single_speaker_finetune.py \
  --input-dir /path/to/preprocessed \
  --base-config /path/to/zs-v1/config.json \
  --output-dir /path/to/dataset
```

日本語のデータセットは `--language ja` ではなく、base と同じ 6 言語の
`--language ja-en-zh-es-fr-pt` で前処理します。`zs-v1` は音素の間に pad を
入れた ID 列 (`phoneme_type` `multilingual`) で学習されており、推論でも同じ
並びで ID を作ります。`--language ja` (`openjtalk`) は pad を入れないため、
その出力で学習すると推論の入力と食い違ったモデルになります。
`prepare_single_speaker_finetune.py` は、入力と base で pad の並び
(`phoneme_type`) が違うデータセットや、pad の無い ID 列を見つけると、合わせる
`--language` を示してエラーで止まります。6 言語の経路は文字から言語を決める
ため、仮名を含まない文 (漢字だけの文など) は中国語として音素化されます。
`dataset.jsonl` の `language_id` が 0 (`ja`) でない行は、仮名を含む文に
直すか除いてください。

日本語以外の単言語データセットは `--language en` / `zh` / `es` / `fr` /
`pt` (ブラジル) で前処理します (この経路は pad を入れ、ラテン文字をその言語の
規則で読みます)。`sv` も前処理はできますが、`zs-v1` の言語 (`ja` / `en` / `zh`
/ `es` / `fr` / `pt`) に無いため整列で止まります。前処理は piper-plus 独自の
G2P だけを使い、eSpeak の経路 (`--phoneme-type espeak` / `text`) は廃止されました。
`ko` 単独・`pt-PT`・`en-gb` などはエラーになります。対応表と旧 eSpeak
データセットからの移行は
[学習ガイド](docs/guides/training/training-guide.md#pre-processing)を参照して
ください。`prepare_single_speaker_finetune.py` も、入力または base の
`config.json` の `phoneme_type` が `espeak` / `text` のときはエラーで止まります。

複数言語を統合する場合は `prepare_multilingual_dataset` の必須引数を
明示します。`--input-dir` はこのツールの引数ではありません。

```bash
uv run python -m piper_train.tools.prepare_multilingual_dataset \
  --ja-en-dataset /path/to/ja-en/dataset.jsonl \
  --zh-aishell3 /path/to/zh/dataset \
  --es-cml-tts /path/to/es/dataset \
  --fr-cml-tts /path/to/fr/dataset \
  --pt-cml-tts /path/to/pt/dataset \
  --output-dir /path/to/multilingual-dataset
```

### 2. ファインチューニング実行

以下は推奨パラメータです。[`CLAUDE.md`](CLAUDE.md) の「学習テンプレート」節にある Template B (シングルスピーカー ファインチューニング) と同じ設定です。

```bash
uv run python -m piper_train \
  --dataset-dir /path/to/dataset \
  --prosody-dim 16 \
  --accelerator gpu --devices 1 --precision bf16-mixed \
  --max_epochs 500 --batch-size 4 --samples-per-speaker 4 \
  --checkpoint-epochs 50 --quality medium \
  --base_lr 2e-5 --disable_auto_lr_scaling \
  --ema-decay 0.9995 \
  --max-phoneme-ids 400 \
  --val-every-n-epochs 50 \
  --audio-log-epochs 50 \
  --resume-from-multispeaker-checkpoint /path/to/base-model-checkpoint.ckpt \
  --default_root_dir /path/to/output
```

> **GPU fallback (V100 等 sm_70):** `--precision 32-true --no-wavlm` を
> 開始点にし、実機で互換性と VRAM を確認してください。旧 checkpoint の
> 再開は、その checkpoint が作成された PyTorch/依存関係を再現してから行います。

### パラメータガイド

| パラメータ | 推奨値 | 説明 |
|-----------|-------|------|
| `--base_lr` | 2e-5 | catastrophic forgetting 防止のため事前学習の 1/10 |
| `--max_epochs` | 500 | 100 発話なら 500 epoch で ~12,500 gradient steps |
| `--batch-size` | 4 | 小データセット向け |
| `--resume-from-multispeaker-checkpoint` | (必須) | emb_g 除去 + emb_lang 補正 + freeze-dp を自動実行 |
| `--precision bf16-mixed` | (Ada/Blackwell の開始点) | BF16 を使う。品質・速度の保証ではない |
| `--no-wavlm` | (T4/V100 の開始点) | WavLM の読み込みを無効化し、VRAM を節約 |

### 3. 学習の確認

- WandB で loss カーブを確認
- `--audio-log-epochs 50` で定期的に音声サンプルを確認
- 音声が「ピー」音になる場合は `--base_lr` を下げる

---

## ONNX エクスポート手順 / ONNX Export Steps

学習完了後、チェックポイントを ONNX 形式にエクスポートします。

```bash
# 標準エクスポート (EMA + FP16、推奨)
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
  /path/to/checkpoints/epoch=499-step=22000.ckpt \
  /path/to/output/model-name.onnx
```

**重要:**

- デフォルトで FP16 変換が適用されます (モデルサイズ ~50% 削減)
- シングルスピーカー多言語モデルでは `--unify-emb-lang` が自動有効化され、声質が統一されます
- `CUDA_VISIBLE_DEVICES=""` で CPU モードを使用してください

### エクスポートオプション

| オプション | デフォルト | 説明 |
|-----------|----------|------|
| `--no-fp16` | - | FP16 変換を無効化 |
| `--no-stochastic` | - | deterministic エクスポート (デバッグ用) |
| `--unify-emb-lang` / `--no-unify-emb-lang` | auto | emb_lang 統一の手動制御 |
| `--simplify` | - | ONNX simplification を適用 |

### エクスポート後の確認

**重要**: 配布前に `scripts/check_onnx_inputs.py` で ONNX の入力グラフを検証してください。voice-cloning 用フラグ (`speaker_embedding`/`speaker_embedding_mask`) が必須入力として残っていると CLI ランタイム経由で動かなくなります (Issue #385)。

```bash
# 入力グラフ検証
python scripts/check_onnx_inputs.py /path/to/model-name.onnx
# 期待される出力: OK: ['input', 'input_lengths', 'lid', 'prosody_features', 'scales']

# voice-cloning モデルとして意図的に配布する場合
python scripts/check_onnx_inputs.py --allow-voice-cloning /path/to/model-name.onnx
```

```bash
# 推論テスト
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
  --model /path/to/model-name.onnx \
  --config /path/to/dataset/config.json \
  --output-dir /path/to/output \
  --text "こんにちは、今日は良い天気ですね。" \
  --language ja-en-zh-es-fr-pt --speaker-id 0
```

---

## voices.json エントリ / voices.json Entry

投稿が承認されると、`src/cpp/piper_plus_voices.json` にエントリが追加されます。
Issue 投稿時に以下のテンプレートを記入してください。

### エントリ形式

```json
{
    "<language_code>-<model_name>-<quality>": {
        "key": "<language_code>-<model_name>-<quality>",
        "name": "<model_name>",
        "language": {
            "code": "<language_code>",
            "family": "<lang>",
            "region": "<REGION>",
            "name_native": "<native_name>",
            "name_english": "<english_name>",
            "country_english": "<country>"
        },
        "quality": "medium",
        "num_speakers": 1,
        "speaker_id_map": {},
        "source": "community",
        "repo": "<huggingface_username>/<repo_name>",
        "files": {
            "<model_filename>.onnx": {
                "size_bytes": 0,
                "md5_digest": "<md5_hash>"
            },
            "config.json": {
                "size_bytes": 0,
                "md5_digest": "<md5_hash>"
            }
        },
        "aliases": ["<alias1>", "<alias2>"],
        "description": "<Short description of the model>"
    }
}
```

### 言語コード一覧

| 言語 | code | family | region | name_native | name_english | country_english |
|------|------|--------|--------|-------------|--------------|-----------------|
| 日本語 | ja_JP | ja | JP | 日本語 | Japanese | Japan |
| 英語 | en_US | en | US | English | English | United States |
| 中国語 | zh_CN | zh | CN | 中文 | Chinese | China |
| スペイン語 | es_ES | es | ES | Espanol | Spanish | Spain |
| フランス語 | fr_FR | fr | FR | Francais | French | France |
| ポルトガル語 | pt_BR | pt | BR | Portugues | Portuguese | Brazil |

### 命名規則

- キー: `<language_code>-<model_name>-<quality>` (例: `ja_JP-my-model-medium`)
- モデル名: 英小文字 + ハイフン区切り (例: `my-model`)
- エイリアス: 短縮名を含める (例: `["my-model", "ja-my-model"]`)
- source: コミュニティ投稿は `"community"`

---

## 投稿プロセス / Submission Process

### Step 1: HuggingFace にモデルをアップロード

1. [HuggingFace](https://huggingface.co) にアカウントを作成
2. 新しいリポジトリを作成 (例: `username/piper-plus-my-model`)
3. 以下のファイルをアップロード:
   - `<model-name>.onnx` -- FP16 ONNX モデル
   - `config.json` -- モデル設定ファイル
   - `README.md` -- Model Card (後述)

**重要**: 直接アップロードする代わりに `scripts/upload_model_to_hf.py` を使ってください。このスクリプトは `update_model_config.py --validate-only` を必ず先に走らせるので、`phoneme_id_map` に multi-codepoint key (例: `ɔɪ`/`œ̃`/`ɐ̃`) が残ったままアップロードされる事故 (v1.12.0 で発生) を防げます。

```bash
# 検証 + アップロード (config + onnx)
HF_TOKEN=hf_xxx python scripts/upload_model_to_hf.py \
    --repo username/piper-plus-my-model \
    --config path/to/config.json \
    --onnx   path/to/model.onnx

# 検証のみ (dry run)
python scripts/upload_model_to_hf.py \
    --repo username/piper-plus-my-model \
    --config path/to/config.json \
    --dry-run
```

CI 経由で投稿する場合は GitHub Actions の `Release Model Config to HF Hub` workflow (`workflow_dispatch`) も利用できます。

### Step 2: Model Card (README.md) を作成

HuggingFace リポジトリの README.md に以下の情報を含めてください。

````markdown
---
language:
  - ja
  - en
  - zh
  - es
  - fr
  - pt
license: cc-by-4.0
tags:
  - piper-plus
  - tts
  - onnx
---

# Model Name

## Description
(モデルの説明)

## Training
- Base model: piper-plus `zs-v1` (`ayousanz/piper-plus-base`, revision `3620ed788667cb76f08bd6cf2db8152c1f4c8bd1`, `releases/zs-v1/base.ckpt`)
- Dataset: (データセット名, 発話数)
- Epochs: (エポック数)
- Fine-tuning parameters: (主要パラメータ)

## License
- Model: (モデルのライセンス)
- Training data: (データセットのライセンス)

## Usage

```bash
# Rust
piper-plus --model <model-name> --text "こんにちは"

# C#
piper-plus --model <model-name> --text "こんにちは"
```

````

### Step 3: GitHub Issue で投稿

1. [Model Submission](https://github.com/ayutaz/piper-plus/issues/new?template=model-submission.yml) テンプレートを使用して Issue を作成
2. 全ての必須項目を記入
3. 品質チェックリストの全項目にチェック

### Step 4: レビューとマージ

1. メンテナーが以下を確認:
   - ライセンスの互換性
   - 音声品質 (サンプルを聴取)
   - config.json の整合性
   - HuggingFace リポジトリの構成
2. 承認後、メンテナーが `piper_plus_voices.json` を更新する PR を作成
3. PR マージ後、各 runtime の catalog/release 同期が完了した環境で `--model <name>` が利用可能になる

---

## FAQ

### Q: ベースモデル以外からのファインチューニングは投稿できますか?

A: 現時点では piper-plus 6 言語ベースモデルからのファインチューニングのみ受け付けています。
これは `num_symbols = 173` やシンボルマッピングの互換性を保証するためです。

### Q: 多話者モデルは投稿できますか?

A: はい。`num_speakers` と `speaker_id_map` を正しく設定してください。
ただし、emb_lang の統一 (`--unify-emb-lang`) はシングルスピーカーモデル専用のため、多話者モデルでは使用しないでください。

### Q: GPU がありません。ファインチューニングできますか?

A: CPU でも可能ですが非常に時間がかかります。
Google Colab (GPU ランタイム) や、GPU を提供するクラウドサービスの利用を推奨します。

### Q: 6 言語以外の言語 (例: 韓国語, スウェーデン語) のモデルは?

A: G2P コードは 8 言語 (JA/EN/ZH/KO/ES/FR/PT/SV) に対応していますが、ベースモデルは 6 言語で学習されています。
KO/SV を含むモデルは、新しいベースモデルの学習が必要になるため、現時点では受け付けていません。

### Q: 投稿から公開までどのくらいかかりますか?

A: 通常 1 -- 2 週間です。レビューの状況により前後します。

### Q: Model Card は英語で書くべきですか?

A: 日本語でも英語でも構いません。両方併記を推奨します。

### Q: md5_digest は必須ですか?

A: はい。ダウンロード時の整合性チェックに使用されます。
ONNX ファイルと config.json の両方の MD5 ハッシュを計算してください。

---

## 関連リンク

- [CONTRIBUTING.md](CONTRIBUTING.md) -- 開発コントリビューションガイド
- [piper-plus ベースモデル (HuggingFace)](https://huggingface.co/ayousanz/piper-plus-base)
- [つくよみちゃんモデル (参考実装)](https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan)
- [voices.json](src/cpp/piper_plus_voices.json) -- 登録済みモデル一覧
