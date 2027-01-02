# Piper TTS - プロジェクト概要

VITS ベースの高品質ニューラル TTS。**6言語マルチリンガルモデル**を学習済み、**8言語の G2P コード**を実装済み。ランタイムと配布物の対応は下記のパッケージ表および各仕様書を参照してください。

**基準ブランチ**: `dev`。root `VERSION` は `2.1.0`。v1.12 / v2.0 の破壊的変更は [docs/migration/v1.12-to-v2.0.md](docs/migration/v1.12-to-v2.0.md) と [docs/migration/v1.11-to-v1.12.md](docs/migration/v1.11-to-v1.12.md) を参照してください。

---

## Research / archive and publication pointers

研究用の v7 zero-shot 学習結果と手順は、重複した agent context ではなく次の文書を正本とします。

- [v7 学習結果・根本原因](docs/design/multi-6lang-zero-shot-v7-training-results.md) — epoch 32、6言語、571話者、研究上の修正と評価。
- [zero-shot handoff](docs/handoff/zero-shot-tts-handoff-2026-06-20.md) — private/gated 研究保存先、旧 `/data/piper` パス、再現・再開手順。
- [品質改善計画](docs/design/zero-shot-quality-improvement-plan.md) — historical findings と未完了の改善計画。
- [公開モデルカタログ](docs/guides/development/pretrained-models.md) — legacy root、public `releases/zs-v1`、private/gated research stores の区別。
- [public zs-v1 release record](docs/design/zero-shot-base-zs-v1-release-2026-10-10.md) — pinned public base の配布・検証記録。
- [Tsukuyomi publication record](docs/design/tsukuyomi-publication-ready-2026-10-12.md) — public `releases/zs-v1` の公開記録と品質上の制約。

> 旧 root `model.ckpt` / `config.json`、`piper-v11-local`、`output/`、private/gated research stores は歴史的・研究用資産として保持します。public `zs-v1` と legacy root の設定・用途を混同しないでください。

---

## 現在の状態

### 学習済みモデル (6言語マルチリンガル)

> 本表は開発・研究用の状態を示します。user / 外部参照向けの HF 配布カタログ (ダウンロードリンク + zero-shot variants 含む) は [`docs/guides/development/pretrained-models.md`](docs/guides/development/pretrained-models.md) を参照してください。

| モデル | 学習基盤 | 状態 | パス |
|-------|--------|------|------|
| **6lang base (HiFi-GAN)** | 75 epoch (v1.11 系) | 完了 (2026-03-16) | `/data/piper/output-multilingual-6lang/` |
| **6lang base MB-iSTFT** | 75 epoch スクラッチ | 完了 (2026-04-16) | `/data/piper/output-multilingual-6lang-mb-istft/multilingual-6lang-mb-istft-scratch-75epoch.onnx` |
| **Zero-Shot base zs-v1** | v7 ep32 / step216326、6言語・173音素・571話者・CAM++ 192次元 | revision `3620ed788667cb76f08bd6cf2db8152c1f4c8bd1` で一般公開。公開 PyPI 2.0.0 consumer の推論・短いFTを機能確認済み。後続 source 6-runtime public-base CI (run `38189966578`) も成功。pt は v7 の学習でサンプラーが枠を回さず未学習 (pt は FT が必要、PR #1523) | [HF releases/zs-v1](https://huggingface.co/ayousanz/piper-plus-base/tree/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1)。品質改善・人手試聴合格とは別 |
| **つくよみちゃん 6lang-v2** | 6lang ベースから FT 500 epoch | 完了 (2026-03-16) | `/data/piper/output-tsukuyomi-finetune-6lang-v2/tsukuyomi-6lang-v2-fixed.onnx` |
| **つくよみちゃん MB-iSTFT** | 6lang MB-iSTFT ベースから FT 500 epoch | 完了 (2026-05-02) | `/data/piper/output-tsukuyomi-mb-istft-finetune/tsukuyomi-mb-istft-500epoch.onnx` |
| **つくよみちゃん Zero-Shot FT** | v7 ep32 zero-shot ベースから FT 500 epoch | public `releases/zs-v1` を機能確認済み。実験公開であり全言語・品質承認ではない (2026-10-15) | `/data/piper/eval-tsukuyomi-zs-ft/tsukuyomi-ft-epoch499-zs.onnx` (研究時 SECS 0.7749)。公開先は [publication record](docs/design/tsukuyomi-publication-ready-2026-10-12.md) |
| **CSS10 JA 6lang** | 6lang ベースから 50 epoch | 完了 (2026-03-16) | `test/models/multilingual-test-medium.onnx` |

### データセット

| データセット | 発話数 | 話者数 | シンボル | パス |
|-------------|-------|-------|---------|------|
| `dataset-multilingual-6lang-filtered` (legacy root) | **508,187** | 571 | 173 | `/data/piper/dataset-multilingual-6lang-filtered/` |
| `dataset-multilingual-6lang-filtered-new` (v7 research) | **497,519** | 571 | 173 | `/data/piper/dataset-multilingual-6lang-filtered-new/` |
| `dataset-tsukuyomi-finetune-6lang` | 100 | 1 | 173 | `/data/piper/dataset-tsukuyomi-finetune-6lang/` |

**6lang 内訳:** ja 60,148 (20話者, MOE-Speech。前処理後の件数で、元の metadata.csv は 60,233 行) / en 74,912 (310, LibriTTS-R) / zh 63,223 (142, AISHELL-3) / es 168,374 (63, CML-TTS) / fr 107,464 (28, CML-TTS) / pt 34,066 (8, CML-TTS)。言語コード: ja=0, en=1, zh=2, es=3, fr=4, pt=5。

**前処理:** `src/python/piper_train/tools/prepare_multilingual_dataset.py`

---

## 開発環境セットアップ

clone 直後 1 回だけ実行 (commit 時の lint drift / format drift を CI 待ち前に検出):

```bash
pip install pre-commit  # または: uvx pre-commit
pre-commit install      # .git/hooks/pre-commit を生成
```

これで `git commit` 時に ruff (check + format) と PUA consistency が自動実行され、
drift があれば commit がブロックされます (auto-fix も適用)。手動全件確認は
`pre-commit run --all-files`。

**Pre-push 段階 (opt-in、推奨):**

```bash
pre-commit install --hook-type pre-push   # .git/hooks/pre-push を追加生成
```

`git push` 直前に contract gate (loanword / PUA / language parity /
CHANGELOG unreleased / changelog.d 断片) を full-repo で実行 (~20-30 秒)。`SKIP=...` で commit
時に gate を bypass した場合でも push 前に drift を検出できる。bypass は
`git push --no-verify`。

> **Why:** PR #401 で ruff format 漏れが 2 度起きた (commits 5d9c60e6 / 8dc19e3b)。
> CI 検出 (~12 秒) → 修正 → commit → push の cycle of shame を断つため、
> ローカル commit 時点で format drift を fail-fast。CI 側にも
> `.github/workflows/pre-commit.yml` で同じ hook を gate 化済み (install 忘れ
> しても PR 時に検出)。

> **ruff version pin:** `.pre-commit-config.yaml` の `rev: vX` と
> `.github/workflows/lint-gates.yml` (python-lint step) の `pip install ruff==X`、加えて
> `pyproject.toml` の 3 dependency group エントリ (合計 5 箇所) は同期必須。
> drift = local-clean / CI-fail mismatch (PR #401 の根本原因の一つ)。
> `scripts/check_ruff_version_sync.py` (lint-gates.yml の ruff-version-sync step) で
> 5 箇所一致を CI gate (本 gate がなければ Dependabot uv-workspace PR が
> pyproject.toml だけ bump → drift → 後追い PR が発生する)。
> `ci.yml` は PR #462 で ruff job を削除済み (旧 python-lint.yml と重複) のため
> pin サイトではない。 site 一覧に載る場所が pin を失った場合は gate が
> 落ちる (`EXPECTED_PIN_COUNT`) — 以前は無言で skip され、 pin が消えた
> ときに限って gate が緑になっていた。

### ローカルテスト実行 (特に macOS)

各ランタイムを CI と同条件でローカル実行する際の注意点 (macOS で検証済み):

- **Python**: `uv sync --extra dev` で pytest-cov 等を入れてから `uv run --no-sync pytest <dir> --no-cov`。bare `uv sync` は plugin を入れず pytest.ini の `addopts=--cov` で usage error (exit 4) になる。
- **Rust**: per-crate (`cargo test -p piper-plus` 等) で実行。`cargo test --workspace` は piper-plus-python (pyo3 auto-initialize) を含み、macOS の framework Python (`/usr/bin/python3`) では `@rpath` 解決失敗で SIGABRT。全 crate を回すなら `cargo test --workspace --exclude piper-plus-python --exclude piper-plus-wasm` (python は maturin / wasm は wasm-pack で別途テスト)。
- **Go**: `src/go` と `src/go/phonemize` は別 go.mod。両方で `go test ./...` する。
- **npm (openjtalk-web)**: `npm install "@piper-plus/g2p@file:../g2p"` でローカル g2p をリンク (registry 版は古いと isSsml 等の root export を欠く)。生成された file: リンクの lockfile は commit しない (lockfile-size gate)。
- **C++**: `cmake -B build -DBUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build` (ORT/OpenJTalk は cmake が自動 DL、sudo 不要)。
- **Swift**: release 用 `Package.swift` は未リリース xcframework を参照するため `swift test` が 404。CI と同じ manifest swap か tag リリース後に実行する。

---

## 学習テンプレート

> 6lang ベース学習は完了済み。新規 FT を行う際は Template B を使う。

### Template A: 事前学習 (Multi-speaker pretraining)

```bash
export WANDB_API_KEY=$(grep WANDB_API_KEY /data/piper/.env | cut -d= -f2) && \
NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
nohup /data/piper/.venv/bin/python -m piper_train \
    --dataset-dir <DATASET_DIR> \
    --prosody-dim 16 \
    --accelerator gpu --devices 4 --precision bf16-mixed \
    --max_epochs <EPOCHS> --batch-size 20 --samples-per-speaker 2 \
    --checkpoint-epochs 5 --quality medium \
    --base_lr 2e-4 --disable_auto_lr_scaling \
    --ema-decay 0.9995 --max-phoneme-ids 400 \
    --audio-log-epochs 5 \
    --default_root_dir <OUTPUT_DIR> > training.log 2>&1 &
```

### Template B: シングルスピーカー ファインチューニング

```bash
export WANDB_API_KEY=$(grep WANDB_API_KEY /data/piper/.env | cut -d= -f2) && \
NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
nohup /data/piper/.venv/bin/python -m piper_train \
    --dataset-dir <FINETUNE_DATASET> \
    --prosody-dim 16 \
    --accelerator gpu --devices 1 --precision bf16-mixed \
    --max_epochs 500 --batch-size 4 --samples-per-speaker 4 \
    --checkpoint-epochs 50 --quality medium \
    --base_lr 2e-5 --disable_auto_lr_scaling \
    --ema-decay 0.9995 --max-phoneme-ids 400 \
    --val-every-n-epochs 50 --audio-log-epochs 50 \
    --resume-from-multispeaker-checkpoint <BASE_CHECKPOINT> \
    --default_root_dir <OUTPUT_DIR> > training.log 2>&1 &
```

### A vs B 主要差分

B (FT) は A から `--devices 1`、`--base_lr 2e-5` (1/10 で catastrophic forgetting 防止)、`--batch-size 4`、`--max_epochs 500`、`--freeze-dp` 自動有効 (`--no-freeze-dp` で外せる)、`--audio-log-epochs 50` (Validation 頻度に合わせ) を変更。HiFi-GAN ckpt からの resume/FT は v1.12.0 で明示エラー (MB-iSTFT base から再 FT)。

### Precision の選び方 (Issue #527 / DR-008 適用後)

- **`--precision bf16-mixed`** (default、 Template A/B canonical) — Ada 6000 / RTX 5090 で BF16 native Tensor Core を活用、 numerical stable (FP16 より loss spike しにくい、 loss scaling 不要)。 TF32 enable (DR-007) と直交、 両方の恩恵を受ける。 bf16-mixed でも MB-iSTFT decoder の後段 (`subband_conv_post` → iSTFT → PQMF) と mel 損失の filterbank / log は fp32 で計算する (bf16 だと無音を作れず、 FT で凍結 DP の間が縮んでいた。 #1447)
- `--precision 16-mixed` (旧 default、 legacy) — T4 等 sm_75 以下で BF16 native 非対応の場合、 ただし VITS 推論用途中心
- `--precision 32-true` (legacy V100 互換) — 数値再現性最優先 (`torch.use_deterministic_algorithms(True)` 併用時)、 通常学習では非推奨

> **過去 ckpt resume 非サポート (Issue #527 / DR-006):** v2.0 では torch 2.11 + cu128 環境で旧 ckpt (torch 2.2 製) の resume を保証しない。 継続学習が必要なユーザは v1.12 Docker image tag を継続利用 (registry 長期保持)。 新規学習は from scratch、 もしくは torch 2.11 で生成した base からの FT のみ対応。

---

## 実装済み機能

### Decoder & 生成

- **MB-iSTFT-VITS2 Decoder** (`vits/mb_istft.py`, `vits/stft_onnx.py`) — HiFi-GAN を完全置換、モデル全体の CPU 推論で **2.21x 高速化** (100 phoneme の平均 HiFi-GAN 168.2ms → MB-iSTFT 76.2ms、p50 は 167.7ms → 73.3ms、PR #320 の A/B。decoder 単体の約 3.6x は計算量の比からの推定で実測ではない)。End-to-end の Latency P50 は README.md の Benchmark 表 (Xeon E5-2650 v4 / 25 phoneme 英文 / warmup 5 + 30 runs で **27ms**) を canonical 値とする (測定環境・テスト長が異なるため別値)。`upsample_rates=(4,4)` + iSTFT(4x) + PQMF(4x) = 256x。出力形状 `[B, 1, T]` 維持で C#/Rust/Go/WASM/C++ ランタイム変更不要。CLI: `--c-sub-stft` (sub-band STFT loss 係数; hparams `sub_stft_{fft,hop,win}_sizes` は config-only)。Issue #268, PR #320。
- **WavLM Discriminator** (`vits/models.py:WavLMDiscriminator`) — 学習時のみ知覚品質判別。GPU +1-2GB。CLI: `--no-wavlm`, `--wavlm-every-n-steps`, `--c-wavlm`。**T4 (VRAM 16GB)** では `--no-wavlm` 推奨 (VRAM 制約)。 **Ada 6000 (48GB) / RTX 5090 (32GB)** では WavLM 利用可、 Template default も WavLM 有効。
- **prosody_features (A1/A2/A3)** (`vits/models.py`) — OpenJTalk 由来の韻律情報を DP 入力に活用。射影 `prosody_proj` は duration loss で学習し、encoder・話者/言語条件への遮断は残す (#1445、テスト: `src/python/tests/test_dp_prosody_grad.py`)。CLI: `--prosody-dim 16` (デフォルト)。
- **EMA + stochastic** — ONNX エクスポート時に EMA 自動適用 (チェックポイントに state あれば)。`--no-stochastic` で deterministic。

### 学習補助

- **Duration Predictor 凍結** (`vits/lightning.py:configure_optimizers`) — CLI `--freeze-dp` で DP 凍結 (`prosody_proj` も勾配を止めて固定。optimizer の引数は変えない)。`--resume-from-multispeaker-checkpoint` 使用時は自動有効で、`--no-freeze-dp` を明示したときだけ凍結しない (1 言語のデータで DP を学ぶとほかの言語の長さが崩れるので既定は凍結のまま。データの言語だけで使う声向け、Issue #1447)。`--resume_from_checkpoint` はどちらも指定しなければ再開元の値を引き継ぎ、再開元と食い違う指定は ckpt に optimizer の状態があればエラー。テスト: `src/python/tests/test_freeze_dp.py`、`test_multispeaker_transfer.py`。
- **転移学習** (`__main__.py:load_multispeaker_checkpoint`) — CLI `--resume-from-multispeaker-checkpoint` で emb_g 除去 + emb_lang 補正 + freeze-dp (`--no-freeze-dp` で外せる) を一括実行。HiFi-GAN ckpt は明示エラー。
- **公開 base からの続きの学習と学習する範囲の制限** (`vits/init_checkpoint.py`, `vits/train_scope.py`) — CLI `--init-from-checkpoint PATH` は ckpt の重み (model_g・model_d・`dino_center`・`spk_proj_teacher`) と EMA の状態を読み、epoch 0・新しい optimizer で始める (optimizer の状態を持たない zs-v1 の `base.ckpt` 向け。`--resume_from_checkpoint` の重みだけの fallback に頼らない)。key の過不足と形の違いはエラーで、`--init-allow-missing` / `--init-allow-unexpected` で名前を挙げたものだけ許す。resume 系の 3 つとは併用できない。`--init-reset-ema` を付けると ckpt の EMA の状態を読まず、EMA を読み込んだ重みから作り直す (`num_updates` 0。`--init-from-checkpoint` が要り、`--no-ema` とは併用できない)。`--resume_from_checkpoint` は optimizer_states / lr_schedulers の無い ckpt なら Lightning の再開を試さずに理由を warning に出して重みだけを読み、形のそろった ckpt では再開の時点の例外 (state_dict の不一致・unpickle の失敗) だけで重みだけの読み込みに落ちる (以前は学習中の OOM や NCCL の例外でも epoch 0 から黙ってやり直していた)。`--train-only PATTERN` は合う generator の param だけを学習し、`--train-embedding-rows NAME=ROWS` / `--train-phoneme-rows SYMBOL` は埋め込みの選んだ行だけを学習する (ほかの行は勾配 0、weight decay 0 の param group で bit 単位で変わらない)。既定は無効で、無効時は optimizer・ckpt の key・ONNX が変わらない。手順: `docs/guides/training/training-guide.md`。テスト: `src/python/tests/test_init_from_checkpoint.py`。
- **PQMF の bank の切り替え** (`vits/lightning.py:apply_pqmf_bank_option`、Issue #1444) — 公開済みの MB-iSTFT は全部 legacy の bank。既定 (`--pqmf-bank checkpoint`) は読み込んだ bank のまま、`--pqmf-bank canonical` はどの読み込み経路でも読み込み後に修正版へ替え、ckpt (`checkpoint["pqmf_bank"]`) と ONNX の metadata (`piper_plus.pqmf_bank`) に記録する。`detect_pqmf_variant` が `recorded` として出す。decoder だけを学び直す道具: `python -m piper_train.tools.train_decoder_only {train,export-checkpoint}` (`train --band-split-mrd` で帯域分割 MRD も一緒に学習する。opt-in・学習専用で、無効時は今までと同じ、export した ckpt と ONNX に入らない。zs-v1 の 60 秒適応 3 声・2,000 step では高域のずれは減らなかった。#1443)。テスト: `src/python/tests/test_pqmf_bank_switch.py`、`test_train_decoder_only.py`。手順: `docs/guides/training/training-guide.md`。
- **言語グループ均等サンプリング** (`vits/dataset.py:SpeakerBalancedBatchSampler`) — 話者比 ≥ 3:1 で自動有効化。CLI: `--language-balanced-sampling`。1 エポックは別々の話者で埋められるバッチの最大数で、発話の少ない話者 1 人で短くならず、`__len__` と出すバッチの数が一致する。言語ごとの枠は `speakers_per_batch // 言語数` で、余りの枠はエポックごとに混ぜた順でバッチごとに言語を回すので、どの言語も 1 エポックに入る話者の延べ数がそろう (以前は余りを言語 ID の若い順に配り、公開 zs-v1 の学習では pt に枠が回らなかった) (テスト: `src/python/tests/test_speaker_balanced_sampler.py`)。
- **学習高速化** — Validation 頻度削減、DataLoader 最適化 (num_workers=2, pin_memory)、DDP `find_unused_parameters=True`。CLI: `--val-every-n-epochs`, `--limit-val-batches`, `--num-workers`, `--no-pin-memory`。
- **韻律の補助 head (opt-in)** (`vits/prosody_aux.py`、Issue #1448) — `preprocess --extract-f0` の F0 を dataset → collate → 学習 step に渡し、prior の平均 `m_p` から話者ごとに標準化した log F0 / 有声・無声 / フレームの log energy を予測する補助損失 (勾配は text encoder だけに届く)。無声 (`vuv=0`) と F0 の欠測 (`f0_mask=0`) を分ける。既定は無効で、無効時は損失・param group・ckpt の key・ONNX が変わらない。学習専用で ONNX に入らない。品質の効果は未確認。CLI: `--aux-f0`, `--aux-vuv`, `--aux-energy`, `--c-aux-{f0,vuv,energy}` (既定 1.0)。テスト: `src/python/tests/test_prosody_aux.py`。
- **抑揚の幅とポーズの損失 (opt-in)** (`vits/pitch_pause.py`、Issue #1449) — `--aux-pitch-spread` は発話ごとの有声フレームの log F0 の標準偏差を、`--aux-f0` の head の予測と録音とで比べる (L1。有声 10 フレーム未満の発話・無声・F0 の欠測・padding は除く。`--aux-f0` が要る)。`--pause-loss` は音素の列から決めた休止の候補 (2 つの音素の間にある句読点・単語境界の記号、または PAD が 2 つ続く所 = 日本語の pau。音素の間の PAD 1 つ・BOS/EOS・最初の音素の前と最後の音素の後は候補にしない。組み込みの記号表と zs-v1 の base では ja 以外の空白・句読点が前処理で落ちるので、候補は ja だけ。ほかの言語は前処理の `--phoneme-aliases` で `#` と PAD 2 つに残すと候補になる) ごとに、DP の log duration (SDP はノイズなしで逆向きに回す) を区間で足した長さを、MAS が区間に割り当てたフレーム数に合わせる (log(1+frames) の L1、休止あり・なしを同じ重み)。休止の有無は区間の無音フレーム (発話の 95 パーセンタイルから `--pause-silence-db` 下) が `--pause-min-ms` 以上か半分未満かで決め、その間は欠測として損失に入れない。DP と `prosody_proj` だけを学習し、`--freeze-dp` とは併用できない (`--resume-from-multispeaker-checkpoint` では `--no-freeze-dp` が要る)。F0 は不要で、`--dataset-dir` の `phoneme_id_map` を読む。既定は無効で、無効時は損失・param group・ckpt の key・ONNX が変わらない。param を足さず、ONNX に入らない。品質の効果は未確認。CLI: `--aux-pitch-spread`, `--c-aux-pitch-spread`, `--pause-loss`, `--c-pause` (既定 1.0), `--pause-silence-db` (既定 40), `--pause-min-ms` (既定 50)。テスト: `src/python/tests/test_pitch_spread_pause.py`。
- **帯域分割の識別器 (band-split MRD、opt-in)** (`vits/band_split_discriminator.py`) — STFT 2048/1024/512 を 5 帯域に分けて判定する DAC 型の識別器を MPD に足し、高域のざらつきを狙う。既定は無効で、無効時は損失・optimizer・ckpt の key が変わらない。学習専用で ONNX に入らない。`--resume_from_checkpoint` は有効で学習した run を有効のまま再開する。品質の効果は未確認 (#1446)。CLI: `--band-split-mrd`, `--c-band-split-mrd` (既定 1.0)。テスト: `src/python/tests/test_band_split_mrd.py`。
- **WandB Audio Logging** (`vits/lightning.py:on_validation_epoch_end`) — Validation 時に音声サンプルアップロード。CLI: `--audio-log-epochs`, `--num-test-examples`。
- **エネルギー VAD 高速キャッシュ** (`norm_audio/__init__.py`) — Silero ONNX VAD を numpy エネルギー VAD に置換、~25x 高速化 (~390ms → ~8ms/file)。
- **Super-MAS Triton-GPU MAS accelerator** (`vits/monotonic_align/__init__.py`) — arXiv:2409.07704 (Park et al., 2024)。 CUDA tensor + `super_monotonic_align` package 利用可能時に Triton kernel に dispatch、 19-72x 高速化 (報告値)。 既存 Cython は CPU / package 未導入 / `PIPER_PLUS_DISABLE_SUPER_MAS=1` 時のフォールバックとして温存。 推論経路への影響ゼロ (学習時 `SynthesizerTrn.forward` 内 1 箇所のみ呼び出し)。 Opt-in install: `pip install "piper-train[super-mas]"` (PyPI 非配布、 git+https のみ)。 algorithmic equivalence (upstream は bit-identical を明示保証しないが `max_neg_val` edge case 修正済)。

### ONNX エクスポート

- **FP16 デフォルト** (`export_onnx.py`) — モデルサイズ ~50% 削減。CLI: `--no-fp16` で無効化。
- **emb_lang 自動統一** (`export_onnx.py:should_unify_emb_lang`) — シングルスピーカー多言語モデルで自動有効化、声質統一。CLI: `--unify-emb-lang` / `--no-unify-emb-lang` (auto), `--unify-emb-lang-source N`。テスト: `src/python/tests/test_export_onnx.py`。
- **Speaker Embedding 入力パス** (`vits/models.py:infer`, `export_onnx.py`) — `speaker_embedding` テンソルで声質指定、speaker_id と排他。export CLI: `--export-mode auto|zero-shot|sid` (`sid` は非推奨で zero-shot に fallback)。推論 CLI (`infer_onnx.py`): `--speaker-embedding`, `--reference-audio`, `--speaker-encoder-model`。テスト: `src/python/tests/test_speaker_embedding.py`。
- **ONNX シグネチャ検査** (`onnx_validation.py:validate_export(signature=...)`, `scripts/check_onnx_inputs.py --signature`) — export のたびに、書いたモデル (FP16 の前後と streaming の encoder / decoder) を `docs/spec/onnx-io-signature.toml` の種別と比べ、入出力 (名前・dtype・rank・軸) と種別によらない規則 (opset・IR version 8 以下・演算子の許可リスト・重みと I/O の precision) が違えば export を失敗させる。tiny の構成で出ない演算子を本番の構成が書くと export が落ちるので、その演算子を全ランタイムで回してから spec に足す (#1442)。テスト: `src/python/tests/test_onnx_io_signature.py`、`tests/scripts/test_onnx_artifact_validation.py`。

### Voice Cloning

- **Speaker Encoder (ECAPA-TDNN)** (`src/python/piper_train/speaker_encoder/`) — 256 次元 L2 正規化 embedding。テスト: `test/test_speaker_encoder.py` (legacy 位置、その他は `src/python/tests/` 配下)。
- **ランタイム別 voice cloning** — Rust/Go/C#/WASM は `--reference-audio` と `--speaker-encoder-model` から embedding を生成でき、各 runtime は `speaker_embedding` 入力にも対応。C++ は pre-computed `--speaker-embedding` の入力のみ実装し、`--reference-audio` / ECAPA-TDNN 推論と C API の speaker encoder は未実装 (stub)。CLI フラグと対応範囲は runtime ごとの help を確認する。

### G2P (8言語)

`MultilingualPhonemizer` が `UnicodeLanguageDetector` で言語自動検出、各言語 Phonemizer に委譲。

| 言語 | コード | 実装 | 依存 |
|------|--------|------|------|
| 日本語 | ja | JapanesePhonemizer | pyopenjtalk-plus |
| 英語 | en | EnglishPhonemizer | g2p-en (Apache-2.0) |
| 中国語 | zh | ChinesePhonemizer | pypinyin (MIT) |
| 韓国語 | ko | KoreanPhonemizer | g2pk2 (Apache-2.0) + python-mecab-ko (BSD-3-Clause)。`[ko]` extra、Linux / macOS の Python 3.12 以下のみ |
| ES/PT/FR/SV | es/pt(=pt-BR)/pt-PT/fr/sv | 各 Phonemizer | 規則ベース (依存なし) |

> **PT BR/EU 切替:** `pt` と `pt-BR` は Brazilian Portuguese (BR、 後方互換のため `pt` は BR alias を維持)、 `pt-PT`/`pt-pt` は European Portuguese (EU、 全 8 ランタイム実装)。 `PortuguesePhonemizer(dialect=Dialect.BR | Dialect.EU)` で同一クラス内 dialect 切替。 EU は BR との 5 主要差分 (t/d palatalisation / final-e / final-s / coda-l / r-realization) を post-processing で表現。 IPA 専用 codepoint `ɨ` (中央母音) と `ɫ` (velarised lateral) を PUA contract に追加。 仕様: `docs/spec/pt-dialect-contract.toml`。共通 fixture `tests/fixtures/g2p/pt_dialect_parity.json` を読むテストと、入口から EU に届くかを、契約の `[[consumers]]` がランタイムごとに示す (届かないランタイムは `gap`、#1399)。ランタイム側は `tʃ`/`dʒ` を PUA 1 文字で持つため、EU の子音判定はその PUA も子音として扱う。TTS ランタイムの言語コードの入口 (CLI `--language`・JSON 入力・合成 API・C API・サーバー) も 5 コード (`pt` / `pt-BR` / `pt-br` = BR、`pt-PT` / `pt-pt` = EU、言語 ID はどれも `pt`) を受け、`[[consumers]]` の covered 行が入口ごとのテストを挙げ、`literals` に 5 コードを全部書く (#1399)。Kotlin G2P (libpiper_plus の C API) も言語 ID の横に dialect を持つため、5 コードを全部テストする。map に無い言語コードは全 CLI でエラー、`language_id_map` の無いモデルは警告して続行 (`docs/spec/cli-flag-contract.toml` `[language_resolution]`、#1019)。

> **学習済みモデルは 6 言語 (sv/ko 未含有)、コードは 8 言語対応。**

**実装:** `src/python/g2p/piper_plus_g2p/{multilingual,japanese,english,chinese,korean,spanish,portuguese,french,swedish}.py` (学習側) / `src/python_run/piper_plus/phonemize/` (ランタイム側)。
**ABC + レジストリ:** `g2p/piper_plus_g2p/{base,registry}.py`。

### G2P 詳細機能 (日本語)

- **疑問詞マーカー拡張** (`japanese.py:_get_question_type`) — `?!` 強調 / `?.` 平叙 / `?~` 確認 (Issue #204)。
- **文脈依存 N バリアント** (`japanese.py:_apply_n_phoneme_rules`) — 「ん」を後続音で 4 種に分類: N_m / N_n / N_ng / N_uvular (Issue #207)。

### G2P 詳細機能 (中国語)

- **ZH-EN 混在ピンイン化** (`chinese.py:phonemize_embedded_english`) — 中国語に隣接する英単語 (acronym/loanword) を米国英語ではなく Mandarin pinyin で発音。`MultilingualPhonemizer` が `[zh,en,zh]`/`[zh,en]`/`[en,zh]` パターンを自動検出してディスパッチ。辞書 (canonical source): `src/python/g2p/piper_plus_g2p/data/zh_en_loanword.json` (acronyms 66 / loanwords 40 / letter_fallback 26 (A-Z))。カスタム上書きは `ChinesePhonemizer(zh_en_loanword_dict_paths=...)`。**全 10 mirror 同期** (Python canonical + Rust 2 crate / Go / C# / WASM / C++ / Kotlin Android / Swift G2P)。CI gate `Sync Gates` (`.github/workflows/sync-gates.yml` の loanword の step、check 名 `Sync gates (<os>)`) が mirror + fixture の byte-for-byte 一致を強制 (`scripts/check_loanword_consistency.py`、`/check-loanword` skill)。Forward-compat loader: 全ランタイムで `schema_version: 2` の未来フィールド受理を pinning。Issue #384, [docs/reference/zh-en-loanword/README.md](docs/reference/zh-en-loanword/README.md)。

### G2P 詳細機能 (スウェーデン語)

- **単語単位 言語判定 (per-word LID)** (`multilingual.py` / `UnicodeLanguageDetector`) — `å`/`ä`/`ö` を含む sv 語 (例: `så`/`och`/`för`/`är`) の英語誤判定を修正 (Issue #539、#297 で実装 → #300 抽出で Python/Rust から脱落した回帰を復旧)。**保守的ポリシー**: strong indicator = `å`/`Å` (`strong_chars`) または 46 語の function-word リスト完全一致のみ。`ä`/`ö` 単独は独語/フィンランド語/借用語と共有のため weak (NOT strong_chars)。辞書 (canonical source): `src/python/g2p/piper_plus_g2p/data/sv_function_words.json`。**全ランタイム同期** (Python canonical + Python runtime / Rust 2 crate / Go / C# / WASM / C++ = 7 データミラー)。CI gate `Sync Gates` (同 workflow の swedish の step) が ZH-EN loanword gate と同型で 7 データミラー + 6 fixture matrix ミラーの byte-for-byte 一致を強制 (`scripts/check_swedish_lid_consistency.py` + `docs/spec/swedish-lid-mirrors.toml`)。Forward-compat loader: `schema_version: 2` の未来フィールド受理を pinning。[docs/reference/swedish-lid/README.md](docs/reference/swedish-lid/README.md)。

### ランタイム共通機能

- **入力の制御文字除去** — 全 G2P / TTS ランタイム (Python G2P・runtime / Rust / Go / C# / C++ / npm 2 パッケージ / Kotlin / Swift G2P) が音素化の前に Unicode Cc を消す (`\n` `\t` `\r` は残し、VT/FF/NEL は空白に)。Kotlin JNI (modified UTF-8) と Swift FFI (C 文字列) は NUL が下の層に届かないためラッパー側でも消す。仕様: `docs/spec/input-sanitize-contract.toml`、共通 fixture: `tests/fixtures/g2p/input_sanitize_cases.json`、gate: `scripts/check_input_sanitize_contract.py` (`/check-cross-runtime` の `RUNTIME_PATHS` に足したランタイムは契約の `[coverage]` に行が無いと落ちる)。
- **CPU 推論最適化 (Tier 1-2)** — 4 言語実装で ORT セッション設定統一、Warmup 2 回 (100 phonemes、scales=[0.4,1.0,0.5]、C++ は CLI と C API `piper_plus_create()` の読み込み後)、`.opt.onnx`+`.ok` キャッシュ、JA 音素化 LRU キャッシュ (Python のみ)。仕様: `docs/spec/ort-session-contract.toml`。CLI: `--no-warmup`。env: `PIPER_PLUS_DISABLE_WARMUP`, `PIPER_PLUS_DISABLE_CACHE`, `PIPER_PLUS_INTRA_THREADS`, `PIPER_PLUS_G2P_PARALLELISM` (G2P 文単位並列度、`=1` で逐次の旧挙動。Issue #383 / PR #403)。
- **短テキスト合成品質改善 (Strategy A/B/C)** — 全 6 ランタイム (Python/Rust/C#/Go/WASM/C++) 並列実装。A: Silence Padding + Post-trim、B: Dynamic Scales、C: SSML `<break>` 自動挿入 (SSML 実装ランタイムでのみ)。仕様: `docs/spec/short-text-contract.toml`。
- **ストリーミング文単位分割** — 終止符 `.`/`!`/`?`/`。`/`！`/`？`/`．` で分割し文ごとに音素化・推論・yield。SSML は単一ユニット。`[[ ]]` インライン音素の中では切らない (閉じていない `[[` は普通の文字、#1016)。Python: `src/python_run/piper_plus/text_splitter.py`、Rust: `piper-core/src/streaming.rs`、他言語: 同等実装。仕様: `docs/spec/text-splitter-contract.toml`。文単位の合成 API は Python `PiperPlus.synthesize_stream` / Rust `PiperVoice::synthesize_stream` (文ごとに推論する iterator) / C# `PiperSession.SynthesizeStreamAsync` (`IAsyncEnumerable<SentenceAudio>`) / Go `Voice.SynthesizeStream` / WASM `synthesizeStreaming` / C API `piper_plus_synthesize_streaming` で、入力全体を先に合成しない。CLI の `--streaming` は Python runtime / Rust / Go / C# / C++ で同じ名前・同じ意味 (文ごとに合成し raw PCM int16 を stdout へ逐次書き、各文の後ろに `--sentence-silence` の無音。JSONL/`--batch` の `text` は文単位・`phoneme_ids` は 1 チャンク、SSML は 1 チャンク、空白だけは 0 チャンク。`--output-file`/`--output-dir`/`--output-timing`/`--auto-play`/`--test-mode` との併用はモデルを読む前に拒否。Rust の `--stream` は非推奨の別名) で、この API に乗る (#1126 / #1017 / #1089。契約 `[cli]`)。各ランタイムの入口は「N 文なら推論 N 回、1 個目のチャンクは推論 1 回の後」を `split_cases` (`tests/fixtures/text_splitter/contract.json`) と偽セッションで確かめるテストを持ち、契約 `[inference_count]` が gate で照合される。チャンクは「1 文の音声」という論理単位で、渡す型 (`AudioResult` / `SentenceChunk` / `SentenceAudio` / `AudioSink.WriteAudio` / `Float32Array` / `PiperPlusAudioChunk`) と項目名は runtime ごとに違い、契約の `[chunk.runtimes]` が gate で照合される。最後のチャンクの印は C API `piper_plus_synth_next` の `is_last` だけで、ほかは iterator 等の終了で示す。error code や取り消し時の最終チャンクは無い (#1127)。仕様: `docs/spec/streaming-api-contract.toml`。音声を全文まとめて返す非ストリーミングの合成も全ランタイムで文ごとに推論し、各文の後 (最後の文も) に `--sentence-silence` の無音を入れ、int16 は文ごとに正規化する (SSML は 1 単位、`phoneme_ids` 入力は 1 行 1 発話。契約 `[non_streaming]`、#1503)。**Breaking (v1.12.0):** Python `PiperVoice.phonemize()` が単一要素から複数要素へ (詳細: マイグレーションガイド)。
- **SSML 基本サポート** (Python/Rust/C#/Go/WASM/C++ の 6 ランタイム + G2P-only npm 解析 API) — `<speak>`, `<break>`, `<prosody rate>` を W3C サブセットで実装。実装: `g2p/piper_plus_g2p/ssml.py`, `piper-plus-g2p/src/ssml.rs` (Rust canonical), `PiperPlus.Core/Ssml/SsmlParser.cs`, `go/piperplus/ssml/parser.go`, `wasm/g2p/src/ssml.js` (npm `@piper-plus/g2p`), `src/cpp/ssml.{hpp,cpp}` (CLI `--ssml` 経由、C API 非エクスポート)。 piper-core は `piper-plus-g2p::ssml` を re-export (API 互換維持)。 piper-wasm は同パーサーを `isSsml` / `parseSsml` で WASM expose (TTS 統合は openjtalk-web の `synthesizeSsml` 側で iterate して silence 挿入 + length_scale 切替)。
- **Phoneme Timing 出力** — 仕様 `docs/spec/phoneme-timing-contract.toml` の `(hop_length / sample_rate) × 1000` と fixture parity を各実装が共有する。出力形式と公開面は runtime ごとに異なり、Python HTTP は JSON/TSV、C# CLI は JSON/TSV、Rust/Go/C++/Python CLI は JSON/TSV/SRT (`--output-timing FILE` + `--timing-format`。Rust の旧 `--timing FORMAT` は stderr に出す非推奨の別名)、WASM は `AudioResult.timing` と formatter API を提供する。WASM streaming/SSML、C++ SSML、C# の未配線 formatter には timing 制限がある。Python: `piper_plus.timing`、`PiperVoice.synthesize_with_timing()`、HTTP `/api/phoneme-timing`。WASM: `AudioResult.timing` (deep frozen)。byte parity の範囲と例外は仕様および golden fixture を参照する。

### ランタイム別パッケージ

| ランタイム | パッケージ | バージョン | テスト | パス |
|-----------|----------|----------|-------|------|
| Python (PyPI) | `piper-plus` | 2.1.0 (VERSION 経由 dynamic) | pytest 多数 | `src/python_run/piper_plus/` |
| C# (NuGet) | `PiperPlus.Core` / `PiperPlus.Cli` | 0.6.1 | CI / `dotnet test` 実測 | `src/csharp/PiperPlus.{Core,Cli}/` (TFM `net10.0`) |
| Rust (crates.io) | `piper-plus` / `piper-plus-cli` | 0.5.4 | 多数 | `src/rust/piper-{core,cli,python,wasm}/` |
| Go (Go module) | `github.com/ayutaz/piper-plus/src/go` | tag-based | CI / `go test ./...` 実測 | `src/go/piperplus/`, `src/go/cmd/piper-plus/` |
| JS/WASM (npm) | `piper-plus` | 0.9.1 | CI / `npm run test:npm-package:all` 実測 | `src/wasm/openjtalk-web/`, `src/rust/piper-wasm/` |
| C API | `libpiper_plus` | shared lib | C/Dart/Godot サンプル | `src/cpp/piper_plus.{h,c_api.cpp}`, `cmake/PiperPlusShared.cmake` |
| iOS xcframework + SPM | `piper-plus` (Swift Package) | 2.1.0 | release-shared-lib CI | `Package.swift`, `Sources/PiperPlus/`, `cmake/PrivacyInfo.xcprivacy` |
| **Kotlin/Android G2P (Maven Central)** | `io.github.ayutaz:piper-plus-g2p-android` | 1.1.0 | L1〜L5 (kotlin-g2p-ci.yml) | `android/piper-plus-g2p/` |
| iOS / macOS Swift G2P (SPM) | `PiperPlusG2P` (Swift product, 別 xcframework `-apple-`) | 2.1.0 | XCTest (CI) + `examples/swift-g2p/HelloG2P` CLI | `Sources/PiperPlusG2P/`, `tests/PiperPlusG2PTests/`, `examples/swift-g2p/`, `Package.swift` (Issue #387) |
| 独立 G2P | `piper-plus-g2p` (Py/Rust)、`@piper-plus/g2p` (npm)、`src/go/phonemize` (Go)、`io.github.ayutaz:piper-plus-g2p-android` (Kotlin) | Py 0.4.0 / Rust 0.5.4 (workspace 共通) / npm 0.5.1 / Go 0.4.0 / Kotlin 1.1.0 | — | `src/{python/g2p,rust/piper-plus-g2p,wasm/g2p,go/phonemize}/`、`android/piper-plus-g2p/` |

**主な追加機能 (ソースブランチの対応):** モデル名自動解決 (`--model tsukuyomi` でエイリアス + 自動 DL)、カスタム辞書 (JSON v1/v2 / TSV)、`[[ phoneme ]]` インライン音素記法 (C++/C#/Go/Python、Rust/WASM は未対応)、`--sentence-silence` / `--phoneme-silence` 制御、`--list-models` 言語フィルタ。`base` / `zero-shot-base-zs-v1` alias は Python 2.0.2 に収録され、旧 2.0.0 / 2.0.1 にはないため、公開 package の catalog は [`docs/guides/development/pretrained-models.md`](docs/guides/development/pretrained-models.md) を確認する。

### サーバー / Docker / 統合

- **OpenAI 互換 TTS API** (`docker/python-inference/inference.py`) — FastAPI ベース、`/v1/audio/speech`、`/v1/models`、`/v1/audio/speech/languages`、`/health`、`/api/phoneme-timing`。テスト: `test_openai_api.py`。
- **WebUI (Gradio)** (`docker/webui/app.py`) — 6lang モデル対応。CI: `consumer-contracts.yml` が `environments/webui` で WebUI のテスト (`docker/webui/test_app.py` を含む) を実行。ドキュメント: `docs/features/webui.md`。
- **Wyoming Docker + HA 統合** (`docker/wyoming/`) — Home Assistant 連携。ガイド: `docs/guides/integration/home-assistant.md`。
- **MOS ベンチマーク** (`tools/benchmark/`) — サンプル生成、PESQ/STOI 計算、調査フォーム生成。ドキュメント: `docs/benchmark-mos.md`。
- **iOS/Android ビルド CI** (`release-shared-lib.yml`, `cmake/ios.toolchain.cmake`) — libpiper_plus を iOS arm64 / Android (arm64-v8a/armeabi-v7a/x86_64) でクロスコンパイル。iOS は xcframework (device + simulator universal) として配信、`Package.swift` 経由で SPM 利用可能。Apple-embedded プラットフォーム検出は `PIPER_APPLE_EMBEDDED` 変数で集約 (CMakeLists.txt)、OpenJTalk 関数は `src/cpp/openjtalk_ios_stub.c` で stub 化。詳細: `docs/guides/platform/ios-integration.md`、`docs/reference/ios-shared-lib.md`。
- **モデル投稿ガイド** — `CONTRIBUTING_MODELS.md` + GitHub Issue テンプレート (`.github/ISSUE_TEMPLATE/model-{request,submission}.yml`)。

---

## 主要ファイル索引

### Python (学習側)

| 用途 | パス |
|------|------|
| 学習スクリプト | `src/python/piper_train/__main__.py` |
| VITS 実装 | `src/python/piper_train/vits/` (`models.py`, `lightning.py`, `mb_istft.py`, `stft_onnx.py`, `stft_loss.py`) |
| ONNX エクスポート | `src/python/piper_train/export_onnx.py` |
| 推論スクリプト | `src/python/piper_train/infer_onnx.py` |
| ORT セッション管理 | `src/python/piper_train/ort_utils.py` |
| Speaker Encoder | `src/python/piper_train/speaker_encoder/` |
| データセット前処理 | `src/python/piper_train/tools/{prepare_multilingual_dataset,add_prosody_features,prepare_bilingual_dataset}.py` |

### Python (ランタイム側 + G2P)

| 用途 | パス |
|------|------|
| Voice / 音素化 | `src/python_run/piper_plus/{voice,timing,text_splitter}.py`, `src/python_run/piper_plus/phonemize/` |
| HTTP サーバー | `src/python_run/piper_plus/http_server.py` (FastAPI) |
| G2P パッケージ | `src/python/g2p/piper_plus_g2p/` (基底: `base.py`, レジストリ: `registry.py`) |

### 横断的な仕様 / ドキュメント

| 用途 | パス |
|------|------|
| ORT セッション仕様 | `docs/spec/ort-session-contract.toml` |
| 短テキスト戦略仕様 | `docs/spec/short-text-contract.toml` |
| テキスト分割仕様 | `docs/spec/text-splitter-contract.toml` |
| Phoneme Timing 仕様 | `docs/spec/phoneme-timing-contract.toml` |
| Audio Parity 仕様 | `docs/spec/audio-parity-contract.toml` |
| ORT バージョン表 | `docs/reference/ort-versions.md` |
| マイグレーションガイド | `docs/migration/v1.12-to-v2.0.md` (最新)、`docs/migration/v1.11-to-v1.12.md` |

### 各言語ランタイム

| ランタイム | エントリ | テスト |
|-----------|---------|-------|
| C# | `src/csharp/PiperPlus.sln` | `src/csharp/PiperPlus.Core.Tests/` |
| Rust | `src/rust/Cargo.toml` (workspace) | `src/rust/piper-core/tests/` |
| Go | `src/go/cmd/piper-plus/` | `src/go/piperplus/`, `src/go/phonemize/` |
| WASM/npm | `src/wasm/openjtalk-web/src/index.js` | `src/wasm/openjtalk-web/test/js/` |
| C API | `src/cpp/piper_plus.h`, `piper_plus_c_api.cpp` | `src/cpp/tests/test_c_api*.cpp` |

---

## 基本コマンド

### ONNX エクスポート

```bash
# 推奨 (EMA + stochastic + FP16 + emb_lang 自動統一)
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
    /path/to/checkpoint.ckpt /path/to/output.onnx
```

| オプション | 既定 | 説明 |
|-----------|------|------|
| `--no-stochastic` | - | deterministic (デバッグ用) |
| `--no-fp16` | - | FP16 変換を無効化 |
| `--unify-emb-lang` / `--no-unify-emb-lang` | auto | emb_lang 自動統一 (シングルスピーカー多言語で自動有効) |
| `--unify-emb-lang-source N` | 0 | emb_lang 統一のソース言語 index |
| `--simplify` | - | ONNX simplification 適用 |
| `--debug` | - | デバッグログ |

### 推論

```bash
# テキスト直接 (6lang multilingual)
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model <model.onnx> --config <config.json> --output-dir <out> \
    --text "こんにちは" --language ja-en-zh-es-fr-pt --speaker-id 0 --noise-scale 0.667

# Voice Cloning (参照音声から)
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model <model.onnx> --config <config.json> --output-dir <out> \
    --text "こんにちは" \
    --reference-audio <ref.wav> --speaker-encoder-model <encoder.onnx> \
    --language ja-en-zh-es-fr-pt
```

`--language` の言語コード順は任意 (内部で canonical key に正規化)。

**JSONL 入力 (phoneme_ids 直接指定):**

```bash
cat test.jsonl | uv run python -m piper_train.infer_onnx --model <model.onnx> --output-dir <out>
# 1 行 1 発話: {"phoneme_ids": [...], "speaker_id": 0, "prosody_features": [{"a1": -2, ...}]}
```

`prosody_features` は `phoneme_ids` と同じ数の要素を持ち、各要素は `{"a1":..,"a2":..,"a3":..}`・`[a1, a2, a3]`・`null` (= 0) のどれでもよい (行の中で混在可)。全ランタイムの JSONL 入力が同じ規則で読み、数や形が違う行は `piper-plus: prosody_features: <code>` で止める。仕様: `docs/spec/inference-input-contract.toml` `[prosody_features.jsonl]`、共通 fixture: `tests/fixtures/phoneme_input/jsonl_prosody_cases.json`・`tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl`。

---

## トラブルシューティング

| 症状 | 対処 |
|------|------|
| 推論音声が「ピー」音 | DP 学習失敗。`--samples-per-speaker` を使う / `--disable_auto_lr_scaling` / `--base_lr 1e-4` |
| GPU OOM | `NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` / batch_size と samples_per_speaker を下げる / 異なる batch size からの resume を避ける |
| 学習速度が遅い (Ada/Blackwell) | TF32 enabled 確認 (`torch.backends.cuda.matmul.allow_tf32 == True`、 DR-007 で default ON) / `--precision bf16-mixed` 使用 (Template default、 DR-008) / `--compile` 試行 (Triton 3.x autotune、 warm 後 +5-10%。 FT / resume との併用は #1030 修正後のみ可、 それ以前は重みが読み込まれない) / `nsys profile` で bottleneck 分析 |
| 学習速度が遅い (T4、 VRAM 16GB) | VRAM 制約を確認、 batch_size 8-12 に絞る / `--no-wavlm` で VRAM 1-2GB 節約 / 6lang base 規模なら Ada 6000 / RTX 5090 移行検討 |
| ゾンビ GPU プロセス | `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` で残存 PID 確認、 `kill` で解放 |
| ONNX 変換エラー | `CUDA_VISIBLE_DEVICES=""` で CPU モード |
| HiFi-GAN ckpt resume 失敗 | v1.12.0 で `Generator` 削除。旧 v1.12/v1.13 系は legacy root の `piper-plus-base/model.ckpt` から再 FT。v2.0 系は、実験用 Zero-Shot/FT base `releases/zs-v1/base.ckpt` (revision `3620ed788667cb76f08bd6cf2db8152c1f4c8bd1`) を使う。詳細: マイグレーションガイド |

---

## 外部リソース

| リソース | URL |
|----------|-----|
| 6lang ベース ckpt (legacy root、v1.12/v1.13 系) | `ayousanz/piper-plus-base/model.ckpt` (HF) |
| Zero-Shot/FT base `zs-v1` (v2.0 系、実験用) | [`releases/zs-v1/base.ckpt`](https://huggingface.co/ayousanz/piper-plus-base/resolve/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/base.ckpt) |
| つくよみちゃん `zs-v1` (public, 実験公開) | [`releases/zs-v1/tsukuyomi.onnx`](https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan/resolve/93c1fb6d67c29accc9ddf52326bb4582b1b52a3d/releases/zs-v1/tsukuyomi.onnx) + [publication record](docs/design/tsukuyomi-publication-ready-2026-10-12.md) |
| つくよみちゃん legacy ONNX | `ayousanz/piper-plus-tsukuyomi-chan` (HF root files; package aliases remain legacy) |
| CSS10 JA ONNX | `ayousanz/piper-plus-css10-ja-6lang` (HF) |
| 20話者データセット | `tts-dataset/moe-speech-20speakers-ljspeech` (HF、gated で手動承認。旧名 `ayousanz/moe-speech-20speakers-ljspeech` はリダイレクトされる) |
| パッケージレジストリ | PyPI / NuGet / crates.io / npm — それぞれ `piper-plus` または `PiperPlus.*` で検索。Kotlin G2P は Maven Central (`io.github.ayutaz:piper-plus-g2p-android`)、Swift は SwiftPM (本リポジトリの `Package.swift`) |

---

## Automation (skill / hook / pre-commit)

開発作業の繰り返しを skill / pre-commit / pre-push gate に落とし込んでいる。 詳細仕様は [.claude/README.md](.claude/README.md)。 主要 skill 一覧:

| skill | 用途 |
|-------|------|
| `/create-pr` | push → 構造化 PR 本文 (pull_request_template.md 準拠) → CI 監視ループ → review thread 返信+resolve まで 1 skill で完結 (skill 間 handoff なし、 工程の取りこぼし防止)。 **`gh pr create` 直接実行は禁止** — 構造化フローを通すため。 hook `.claude/hooks/guard-bash.sh` で block 済み |
| `/watch-pr <PR>` / `/watch-ci-patterns` | CI 監視、 failure を flake/drift/env/test bug に分類 |
| `/reply-review <PR>` | unresolved review thread への返信 + resolve |
| `/check-review-backlog` | open PR の review backlog 集計 |
| `/precheck` / `/check-pr-ready` / `/run-tests` | scope 自動判定で local CI equivalent を実行 |
| `/commit` / `/sync-docs` | コミット前 ドキュメント整合性 + 構造化メッセージ |
| `/implement-cross-runtime` | 同じ規則が複数ランタイムにある新機能・振る舞いの変更・バグ修正の実装手順 (範囲の確定 → 台帳・契約・共通 fixture → ランタイム別の担当を並列起動 → Runtime Coverage → dev 専用 CI の確認 → `/check-cross-runtime`)。 model からも起動する |
| `/check-loanword` / `/check-pua` / `/check-runtime-parity` / `/check-cross-runtime` / `/check-new-runtime-asset` | cross-runtime 同期検査。 `/check-cross-runtime` と `/check-runtime-parity` は `RUNTIME_PATHS` のどれかを変えたときに model からも起動する |
| `/add-language <code>` / `/review-language <code>` | 新言語追加と 10 エージェント並列レビュー |
| `/release-prep` / `/prepare-release` | リリース確認 (read-mostly) と bump 適用案 |
| `/publish-model` | 学習 ckpt → export + sanity + bench + HF upload chain |
| `/bump-deps` | ORT/openjtalk/ruff の cross-runtime canonical sync 更新 |
| `/skill-health` | skill / hook 自身の health check (frontmatter / script 参照 / trigger 衝突 / settings.json の hook 参照)。 lint-gates.yml でも毎 PR 実行 |

### 新しい振る舞いの実装ルール

同じ規則が 2 つ以上のランタイムにある変更 (新機能・振る舞いの変更・バグ修正) は `/implement-cross-runtime` に従う。

- 全ランタイムを同じ PR で直す。直せないものは `docs/spec/feature-matrix.toml` の `gap` に理由を書き、follow-up issue に回さない。
- 契約と共通 fixture を先に作る。期待値は正本の学習側 Python から作り、ランタイムの出力を写さない。
- テストは本番の入口 (CLI・公開 API・言語コード → 処理の分岐) を通し、全ランタイムで RED → GREEN を記録する。
- 変えた出力の読み手と、同じ種類の処理 (ライブラリの暗黙の処理を含む) を grep で全部列挙する。
- 台帳 (`docs/spec/feature-matrix.toml`) と PR 本文の `## Runtime Coverage` を更新する。
- dev だけで回る CI の組み合わせやローカルで回せないテストを、未確認のまま merge しない。

pre-commit / pre-push gate は `.pre-commit-config.yaml` に集約 (cross-language formatter 6 言語)。 hook の数は文書に書かない (hook を足す PR どうしが同じ行で衝突するため。`python scripts/check_doc_hook_count.py --print` で表示、 数を書くと同 script が落とす)。 各 hook の trigger 条件と既知パターンは [.claude/README.md](.claude/README.md) を参照。

### CHANGELOG は `changelog.d/` の断片で書く

利用者に見える変更をする PR は `CHANGELOG.md` を編集せず、 `changelog.d/<PR 番号か短い名前>.<category>.md` を 1 つ足す (category は `breaking` / `added` / `changed` / `deprecated` / `removed` / `fixed` / `security`、 中身は今の CHANGELOG の 1 項目と同じ英語の箇条書き)。 全 PR が `[Unreleased]` の同じ節に追記すると dev の取り込みで毎回衝突していたため (GitHub では `merge=union` が効かない)。 `[Unreleased]` に既にある項目はそのまま残し、 項目を増やす PR は `scripts/check_changelog_fragments.py` (pre-commit `changelog-fragments` / `lint-gates.yml`) が落とす。 `breaking` の断片にも移行ガイドへのリンクが要る (`check_migration_xref.py`)。 リリース時は `python scripts/build_changelog.py collect` で断片を `[Unreleased]` に畳み込んでから `promote_changelog.py --version X.Y.Z`。 書き方: [changelog.d/README.md](changelog.d/README.md)。

生成物を commit して PR ごとに作り直す形も衝突のもとなので避ける。 `docs/spec/_implementation-map.auto.toml` は commit せず `scripts/build_spec_implementation_map.py` で必要なときに作る。 `tests/fixtures/doc_examples_audit/audit.json` は docs の行番号を持たない (schema 2、 block の hash で引く) ので、 docs の block 自体を足す・消す・変えるときだけ `python scripts/check_doc_examples.py audit --output tests/fixtures/doc_examples_audit/audit.json` で作り直す。

### PR と dev の CI matrix

PR では macOS / Windows を matrix ごとに代表 1 構成だけ、Linux は代表の版と変わったランタイムの
job だけを回し、全部の組み合わせは dev への push で回す (無料プランの同時実行は全体で約 20、macOS は
5)。例外として、`python-tests` / `g2p-python-ci` / `rust-tests` の `piper-plus-python build` の macOS は dev の
push でも Python 3.13 だけで、ほかの版は毎晩の schedule と dispatch で回す。dev で落ちた組み合わせは
dev-failure-notifier が 1 件の Issue の表に載せる (毎晩の失敗は `<workflow> (schedule)` の行)。workflow を足す・matrix を広げる
ときは [`docs/ci/pr-vs-dev-matrix.md`](docs/ci/pr-vs-dev-matrix.md) の書き方に従う。PR で回る
macOS / Windows の job は `tests/scripts/test_pr_os_job_allowlist.py` の許可リストと、Linux の選択は
`tests/scripts/test_pr_linux_job_selection.py` と一致しないと落ちる。
macOS の代表も、PR では macOS に固有の入力 (macOS の job が使う action・script、依存の宣言と lock、
Apple の build 設定、`darwin` / `__APPLE__` などの分岐を持つソース。workflow 自身は入れない) が
変わったときだけ回す。分岐を足したファイルは、その workflow の `changes` job の macOS の filter に
入れる (`tests/scripts/test_pr_macos_job_selection.py`)。
ランタイムのテストの Windows の代表も同じで、`win32` / `_WIN32` / `OSPlatform.Windows` などの分岐を
足したファイルは `changes` job の `windows` の filter に入れる (`tests/scripts/test_pr_windows_job_selection.py`。
C++ の Windows Debug と `tests/scripts` の Windows は毎回回す)。
workflow が呼ぶ composite action・reusable workflow・スクリプトと、テストが開く fixture は、その
workflow の paths に入れる (`scripts/check_helper_fixture_triggers.py`、対応表と例外は
`docs/spec/test-trigger-map.toml`、[`docs/ci/dev-push-triggers.md`](docs/ci/dev-push-triggers.md))。

### CircleCI (PR offload と Linux pilot)

GitHub Actions の required gate (`required-gate/all-workflows`) が正本。GitHub Free の同時実行
(全リポジトリで 20 本) の待ちを減らすため、同じリポジトリから dev への PR では、対応表
`.circleci/offload.toml` に載った Linux の job を CircleCI で回す (PR offload)。CircleCI は
GitHub App pipeline の trigger で PR ごとに自動で起動し (skill が起動するのではない)、結果は
commit status `ci/circleci: <job>` になる。repo 変数 `CIRCLECI_PR_OFFLOAD` が `false` でないあいだ (未設定を含む) 対応表の
Actions の job は外れ、required gate はその job について「Actions の success」か「CircleCI の
success」のどちらかを求める (どちらも無ければ pending)。fork の PR と dev への push は Actions
だけで回る。`/create-pr` / `/watch-pr` は `ci/circleci: <job>` も check として監視し、失敗のログは
CircleCI 側にある。旧来の手動 pilot (merge SHA の allowlist) は別物で、ユーザーが明示したとき
だけ起動する。有効化・停止の手順、判定、job の足し方、credit の見積もりは
[`docs/ci/circleci-pilot.md`](docs/ci/circleci-pilot.md) を参照する。

---

## アーカイブ: バイリンガル版 (v2/v3/v4) の履歴

v2/v3/v4 は 6lang に置き換え済み。詳細・旧データセットパス・つくよみちゃん FT 履歴 (v3→v4→6lang-v2 の段階的改善、`emb_lang` コピーや `--freeze-dp` の learnings) は git 履歴 (`git log --grep="bilingual\\|v[234]"`) または `CHANGELOG-archive.md` を参照。
