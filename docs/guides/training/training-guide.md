# Training Guide

既存のZero-Shot baseを追加学習する場合は、[zs-v1の配布・検証記録](../../design/zero-shot-base-zs-v1-release-2026-10-10.md)を参照してください。
音素数が同じでもIDの対応が異なる場合があります。前処理済みdatasetは
`scripts/prepare_single_speaker_finetune.py --input-dir PREPARED --base-config BASE_CONFIG --output-dir ALIGNED`
でbaseの音素・言語IDへ合わせてから使用します。このスクリプトは既存出力を上書きせず、学習に必要なaudio cacheの所在も確認します。
`zs-v1` (`phoneme_type` `multilingual`) は音素の間に pad を入れた ID 列で学習されているため、日本語のデータセットは `--language ja` (`openjtalk`、pad なし) ではなく base と同じ `--language ja-en-zh-es-fr-pt` で前処理します。pad の並びが base と違うデータセットは、このスクリプトが合わせる `--language` を示して止めます。
各行の `language_id` が `null` のときは学習時と同じく言語 0 として読み、`language_id_map` の無いデータセットは `config.json` の `language.code` (前処理の `--language`) の 1 言語としてbaseのIDへ合わせます (#987)。

Check out a [video training guide by Thorsten Müller](https://www.youtube.com/watch?v=b_we_jma220)

For Windows, see [ssamjh's guide using WSL](https://ssamjh.nz/create-custom-piper-tts-voice/)

## 目次

- [環境](#env)
- [Getting Started](#getting-started)
- [Preparing a Dataset](#preparing-a-dataset)
- [3段階前処理パイプライン](#3段階前処理パイプライン)
- [Training a Model](#training-a-model)
- [Multi-Speaker Fine-Tuning](#multi-speaker-fine-tuning)
- [Zero-Shot TTS Training](#zero-shot-tts-training)
- [Multilingual Training (6言語ベース)](#multilingual-training-6言語ベース)
- [Transfer Learning (転移学習)](#transfer-learning-転移学習)
- [Continuing a published base (`--init-from-checkpoint`)](#continuing-a-published-base---init-from-checkpoint)
- [WavLM Discriminator](#wavlm-discriminator)
- [Band-split MRD (帯域分割の識別器)](#band-split-mrd-帯域分割の識別器)
- [Testing](#testing)
- [Multilingual Inference (6言語モデル)](#multilingual-inference-6言語モデル)
- [Tensorboard](#tensorboard)
- [Exporting a Model](#exporting-a-model)
- [CLI Options Reference](#cli-options-reference)
- [DataLoader ワーカー数 (`--num-workers`)](#dataloader-ワーカー数---num-workers)
- [チェックポイント保存個数 (`--save-top-k`)](#チェックポイント保存個数---save-top-k)



---

## env

- python 3.13 (推奨、 3.11+ サポート)
- [uv](https://docs.astral.sh/uv/) (recommended package manager)
- Single or Multi-GPU support (PyTorch Lightning 2.x)

Training a voice for Piper involves 3 main steps:

1. Preparing the dataset
2. Training the voice model
3. Exporting the voice model

Choices must be made at each step, including:

- The model "quality" (`--quality`, choices `x-low` / `medium` / `high`; default `medium`)
  - x-low = smaller voice model (96 hidden/inter channels, 384 filter channels)
  - medium = default voice model (192 hidden/inter channels, 768 filter channels)
  - high = larger voice model (resblock type 1, 512 initial decoder channels)
  - The preset changes model size only. The sample rate comes from the dataset
    `config.json` (`preprocess --sample-rate`); all presets keep the same
    MB-iSTFT 256x upsampling. See `--quality` in
    [`src/python/piper_train/__main__.py`](../../../src/python/piper_train/__main__.py).
- Single or multiple speakers
- Fine-tuning an existing piper-plus checkpoint (for example the public
  [`zs-v1` base](https://huggingface.co/ayousanz/piper-plus-base/tree/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1))
  or training from scratch
- Exporting to [ONNX Runtime](https://onnxruntime.ai/docs/) or PyTorch

## Getting Started

Start by installing system dependencies:

``` sh
sudo apt-get install python3-dev
```

Install [uv](https://docs.astral.sh/uv/) if you haven't already:

``` sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then install the project dependencies:

``` sh
cd piper-plus
uv sync
```

The `docker/python-train` image installs the local `src/python/g2p` package
before installing `src/python[train]`, so training-side G2P utilities use the
bundled English backend from the same checkout. `piper_train.preprocess` uses
the piper-plus G2P for every language, as described below. This image provides the
`piper_train` training tools; it does not install the separate `piper_plus`
runtime package. Use the runtime package instructions when running inference
outside the training image.

Run the `build_monotonic_align.sh` script in the `src/python` directory to build the extension.

`piper_train.preprocess` does not use espeak-ng or `piper-phonemize`
(Issue #995): it no longer has an eSpeak or codepoint path, so neither needs to
be installed for preprocessing. The root `preprocess` extra that installed
PyPI `piper-phonemize` and the bundled `piper_phonemize` package were removed
in Issue #996 (see [piper-phonemize retirement](../../migration/piper-phonemize-retirement.md)).
Japanese uses pyopenjtalk, and the
other languages use the piper-plus G2P selected by `--language` (see
[Pre-processing](#pre-processing)). At inference time the bundled
English G2P backend (the `g2p-en` 2.1.0 source, with its Apache-2.0 and
Tacotron MIT notices) can phonemize English without espeak-ng. This development
checkout does not install the external `g2p-en` or `Distance` packages; existing
PyPI releases retain their old metadata. See the
[migration guide](../../migration/python-g2p-license.md).


## Preparing a Dataset

The Piper training scripts expect two files that can be generated by `uv run python -m piper_train.preprocess`:

- A `config.json` file with the voice settings
  - `audio` (required)
    - `sample_rate` - audio rate in hertz
  - `espeak` (written by `preprocess`; no runtime reads it)
    - `voice` - the normalized `--language` code (e.g. `ja`, `en`, `ja-en-zh-es-fr-pt`).
      The key is kept for compatibility with older model configs; it does not
      mean that eSpeak is used.
  - `language`
    - `code` - the same normalized `--language` code
  - `num_symbols` (required)
    - Number of phonemes in the model (must match `phoneme_id_map`). The published
      6-language models use 173; `piper_train.preprocess` writes the size of the
      map it uses (for example 185 for the shared multilingual map)
  - `num_speakers` (required)
    - Number of speakers in the dataset
  - `phoneme_id_map` (required)
    - Map from a phoneme (UTF-8 codepoint) to a list of ids
    - Id 0 ("_") is padding (pad)
    - Id 1 ("^") is the beginning of an utterance (bos)
    - Id 2 ("$") is the end of an utterance (eos)
    - Id 3 (" ") is a word separator (whitespace)
  - `phoneme_type`
    - "openjtalk", "bilingual", or "multilingual", decided by `--language`
    - "openjtalk" is set automatically for `--language ja` (pyopenjtalk)
    - "bilingual" is set automatically for `--language ja-en`
    - "multilingual" is set automatically when `--language` lists 3 or more
      languages (e.g. `ja-en-zh-es-fr-pt`) or is one supported non-Japanese
      language (e.g. `en`, `es`), and is also written by
      `piper_train.tools.prepare_multilingual_dataset`
    - "espeak" and "text" are no longer written. No piper-plus runtime loads a
      config with these values (the Python runtime `piper_plus` reads only
      "openjtalk", "bilingual", and "multilingual"; missing value = "multilingual")
  - `language_id_map` / `num_languages` (bilingual and multilingual)
    - Map from a language code to its id, and the number of languages. A
      single-language dataset has `{"<lang>": 0}` and `1`
  - `speaker_id_map`
    - Map from a speaker name to id
  - `phoneme_map`
    - Map from a phoneme (UTF-8 codepoint) to a list of phonemes
  - `inference` - scales used when the caller gives none; a value passed on the
    command line or through the API wins, and 0.4 / 1.0 / 0.5 apply when the
    section or a key is missing (`docs/spec/inference-input-contract.toml`)
    - `noise_scale` - noise added to the generator (default: 0.4)
    - `length_scale` - speaking speed (default: 1.0)
    - `noise_w` - phoneme width variation (default: 0.5)
- A `dataset.jsonl` file with one line per utterance (JSON objects)
  - `phoneme_ids` (required)
    - List of ids for each utterance phoneme (0 <= id < `num_symbols`)
  - `audio_norm_path` (required)
    - Absolute path to [normalized audio](https://github.com/rhasspy/piper/tree/master/src/python/piper_train/norm_audio) file (`.pt`)
  - `audio_spec_path` (required)
    - Absolute path to [audio spectrogram](https://github.com/rhasspy/piper/blob/fda64e7a5104810a24eb102b880fc5c2ac596a38/src/python/piper_train/vits/mel_processing.py#L40) file (`.pt`)
  - `speaker_id` (required for multi-speaker)
    - Id of the utterance's speaker (0 <= id < `num_speakers`)
  - `language_id` (bilingual and multilingual)
    - Id of the utterance's language from `language_id_map` (always 0 for a
      single-language dataset)
  - `audio_path`
    - Absolute path to original audio file
  - `text`
    - Original text of utterance before phonemization
  - `phonemes`
    - Phonemes from utterance text before converting to ids
  - `speaker`
    - Name of utterance speaker (from `speaker_id_map`)


### Dataset Format

The pre-processing script expects data to be a directory with:

- `metadata.csv` - CSV file with text, audio filenames, and speaker names
- `wav/` - directory with audio files

The `metadata.csv` file uses `|` as a delimiter, and has 2 or 3 columns depending on if the dataset has a single or multiple speakers.
There is no header row.
Lines are split on `|` only: `"` is an ordinary character of the text, not a CSV quote, so a text may start with `"` or leave one unclosed, and it cannot contain `|`.
A line with fewer than 2 columns (an empty line included) stops preprocessing before any utterance is processed, with status 1 and an error naming the file and line (`<path>:<line>: expected at least 2 columns separated by '|' ...`); fix the line and rerun. It is not skipped, and `--allow-failed-utterances` does not change this: that flag covers utterances the workers could not process, not mistakes in the metadata. The same holds for the `*-metadata.txt` files of `--dataset-format mycroft` (`filename|text|length`). A missing `metadata.csv`, or a dataset in which no utterance is left (for example, every audio file it lists is missing), also exits with status 1. These checks do not depend on `assert`, so they hold under `python -O` too.
A line with more than 3 columns stops preprocessing the same way (`<path>:<line>: expected at most 3 columns separated by '|' ...`), since a text cannot contain `|`; earlier versions kept the second column as the speaker and the last as the text and dropped the columns between them. The mycroft files have the same limit.
An empty column that preprocessing reads also stops it with the file and line (`<path>:<line>: empty text (column 2) ...`): the id, the text, and in a multi-speaker dataset the speaker (for mycroft, the filename and the text). A column of only spaces counts as empty.
When preprocessing stops on any of these errors, it has not created `--output-dir`, the audio cache directory or `config.json`: they are created only after the whole metadata has been read and checked.

For single speaker datasets:

```csv
id|text
```

where `id` is the name of the WAV file in the `wav` directory. For example, an `id` of `1234` means that `wav/1234.wav` should exist.
With `--single-speaker`, a line may have a third column, as in the original LJSpeech `id|text|normalized_text`: the last column is the text, and the second is not read.

For multi-speaker datasets:

```csv
id|speaker|text
```

where `speaker` is the name of the utterance's speaker. Speaker ids will automatically be assigned based on the number of utterances per speaker (speaker id 0 has the most utterances).
If every line names the same speaker, the dataset is a single-speaker one (no speaker ids, `num_speakers` 1), as with `--single-speaker`.


### Pre-processing

An example of pre-processing a single speaker dataset:

``` sh
uv run python -m piper_train.preprocess \
  --language en \
  --input-dir /path/to/dataset_dir/ \
  --output-dir /path/to/training_dir/ \
  --dataset-format ljspeech \
  --single-speaker \
  --sample-rate 22050
```

`--language` selects the piper-plus G2P and the `phoneme_type` (case is ignored and `_` equals `-`, so `en_US` is read as `en-us`). `--phoneme-type` is optional; leave it out.

| `--language` | `phoneme_type` | Notes |
|--------------|----------------|-------|
| `ja` (`ja-jp`) | `openjtalk` | pyopenjtalk, Japanese 65-symbol map |
| `ja-en` | `bilingual` | Japanese + English |
| 3 or more of `ja` / `en` / `zh` / `ko` / `es` / `fr` / `pt` / `sv`, no duplicates (e.g. `ja-en-zh-es-fr-pt`) | `multilingual` | Shared multilingual map |
| `en` (`en-us`), `zh` (`zh-cn`, `cmn`), `es`, `fr` (`fr-fr`), `pt` (`pt-br`, Brazilian), `sv` (`sv-se`) | `multilingual` | Single language. Shared multilingual map (185 symbols, the same as the 3+ language path), `language_id_map: {"<lang>": 0}`, `num_languages: 1` |

A single-language dataset is phonemized with the same `MultilingualPhonemizer` as the inference runtimes (ja/en/zh/es/fr/pt, plus sv for `sv`), with the dataset's language as the default for Latin-script text. `language.code` and `espeak.voice` in `config.json` hold the normalized code (e.g. `en` for `en-us`). espeak-ng is not used.

These values are rejected with an error:

- `ko` alone: the Korean G2P needs the optional g2pk2 + python-mecab-ko, and the inference runtimes' multilingual phonemization does not split Hangul. `ko` still works inside a 3+ language combination.
- `pt-pt`: the runtimes cannot select European Portuguese from a config and read `pt` as Brazilian, so training and inference would disagree.
- English other than US (e.g. `en-gb`): `g2p_en` supports US English only.
- `es-es`: the Spanish G2P implements Latin American seseo only, not Castilian distinción. Use `es`.
- Two-language combinations other than `ja-en`, and unsupported languages such as `de` or `ar`.
- `--phoneme-type espeak`, `--phoneme-type text`, and `--tashkeel` (see [Migrating from eSpeak preprocessing](#migrating-from-espeak-preprocessing)).

If `--phoneme-type openjtalk`, `bilingual`, or `multilingual` disagrees with the type that `--language` selects, preprocessing logs a warning and uses the type from `--language`.

For Japanese OpenJTalk preprocessing (`--language ja`), the existing repository-relative
`data/dictionaries/user_custom_dict.json` is used when present. Wheel and Docker
installations can pass an explicit `--custom-dict /path/to/dictionary.json`. The
option is supported only for `--language ja`, and a missing explicit file stops
preprocessing with an input error. When the repository default is absent,
preprocessing logs an INFO message and continues without a custom dictionary.

> **Inference note:** always pass the language when you run a single-language model. `piper_train.infer_onnx` defaults to `--language ja`, so pass `--language en` (or `zh`, `es`, `fr`, `pt`, `sv`). With the `piper_plus` runtime, pass `language_id=0` (`PiperVoice.synthesize()` / `synthesize_stream_raw()`, or `?language_id=0` on the HTTP server); with the `piper-plus` CLI, pass `--language <code>` (e.g. `--language es`, resolved through the config's `language_id_map`). Without the language, an `es`, `fr`, `pt`, or `sv` model reads Latin-script text as English (the existing runtime default).

To pre-process a multi-speaker dataset, remove the `--single-speaker` flag and ensure that your dataset has the 3 columns: `id|speaker|text`
Verify the number of speakers in the generated `config.json` file before proceeding.

`--speaker-id N` (ljspeech) writes speaker id N on every row of a dataset with the 2 columns `id|text`, without `--single-speaker`; the two together are a usage error (exit status 2).

#### When utterances fail

A worker that raises an exception on an utterance tries it once more (a transient failure passes the second time); an utterance longer than `--timeout-seconds` is not tried again. An utterance that still fails is left out of `dataset.jsonl`; the other utterances are written. At the end, preprocessing logs at ERROR how many utterances could not be processed and the first 20 ids (the audio file name without its suffix), and writes every failed id with the reason, `<utt_id><TAB><reason>` sorted by id, to `failed_utterances.txt` in `--output-dir` (written on every run, empty when none failed). It then exits with status 1, so that a dataset that lacks utterances is not taken for a complete one; `--allow-failed-utterances` accepts the dataset without them and exits with status 0. If no utterance produced a result, it exits with status 1 even with `--allow-failed-utterances` instead of finishing with nothing added to `dataset.jsonl`. Missing or empty audio files are skipped before the workers, as before, and do not count as failed utterances; both `--dataset-format ljspeech` and `mycroft` log each one at WARNING (`Missing <file>` / `Empty file: <path>`). The dataset is read once, before the workers start: an audio file removed after that is a failed utterance, and one added after that is not preprocessed. If a worker process exits before every utterance is processed (killed by the OOM killer, a crash in a native extension, or an error while it starts), preprocessing stops the other workers and exits with status 1, naming the worker's exit code; rows written before the stop stay in `dataset.jsonl`, which is appended to, so remove it or use a new `--output-dir` before rerunning. Workers log the reason only with `--debug`.

`--extract-f0` caches F0 for each utterance (`f0_path`) with pyworld, using the same VAD-trimmed waveform and exact frame count as the spectrogram cache (256 samples, the model's `hop_length`). The cache file is `<sha256 of the absolute audio path>.f0.pt` in `--cache-dir` (default `<output-dir>/cache/<sample-rate>`), the same key as the `.pt` / `.spec.pt` caches, so equal file names in different directories do not collide. An entry whose extraction parameters, waveform or frame count no longer match is extracted again. Files named `<stem>_f0.pt` from earlier versions are neither read nor deleted; remove them to free space. Preprocessing alone does not change training: the training loader reads `f0_path` only when an F0 auxiliary head is switched on (`--aux-f0` / `--aux-vuv`, see [Auxiliary prosody heads](#auxiliary-prosody-heads---aux-f0----aux-vuv----aux-energy)). A `null` `f0_path` (extraction failed) marks the utterance as having no F0; it stays in training and is left out of the F0 / V-UV losses. If pyworld cannot be imported, it stops with an error (exit status 2) before preprocessing. pyworld comes with the `train` extra as `pyworld-prebuilt` (the same `pyworld` module, with wheels for Linux, macOS and Windows); upstream `pyworld` 0.3.5 imports `pkg_resources`, which setuptools 81 removed, so uninstall it first if it is installed.

#### Phoneme aliases (`--phoneme-aliases`)

The multilingual G2P emits tokens that the built-in phoneme tables (and the `zs-v1` base) have no symbol for: the word-boundary space of en / es / fr / pt / zh, the punctuation `, . ! ; : —`, pt `ã`, es `ʝ` and fr `ɥ`. Preprocessing drops them by default, so a model never learns a word boundary or a pause outside Japanese. `--phoneme-aliases` (opt-in) maps each of them onto a symbol the table already has instead:

| Token | Mapped to |
|-------|-----------|
| word-boundary space | `#` (the Japanese accent-phrase boundary) |
| `,` `.` `!` `;` `:` `—` | `_` (the pause; it gets no extra pad, so it becomes two pads in a row) |
| `ã` (pt) | `ɐ̃` |
| `ʝ` (es) | `j` |
| `ɥ` (fr) | `y` |

``` sh
uv run python -m piper_train.preprocess \
  --language en \
  --input-dir /path/to/dataset_dir/ \
  --output-dir /path/to/training_dir/ \
  --dataset-format ljspeech \
  --single-speaker \
  --sample-rate 22050 \
  --phoneme-aliases
```

`python -m piper_train.tools.prepare_multilingual_dataset` takes the same flag. It reuses the rows of `--ja-en-dataset` as they are, so prepare that dataset with `--phoneme-aliases` too (or convert it with `remap`, below); it logs a warning when that dataset's `config.json` has no `phoneme_id_aliases`.

- `config.json` gets the alias keys as ordinary `phoneme_id_map` entries pointing at the ids of their canonical key, plus `phoneme_id_aliases` (alias key -> canonical key). `num_symbols` and the embedding size do not change. An alias is skipped when the table already has its own id for the token (the legacy 173-symbol tables) or has no canonical key for it (`ã` with `--language ja`).
- Without the flag the output is byte-for-byte the same as before.
- The aliases are only for models trained with them. Published models are unchanged: their configs have no `phoneme_id_aliases`. Every runtime looks tokens up in the config's `phoneme_id_map`, so a config with aliases works as it is. Phoneme timing names an id by its canonical key, and passing an alias key to `--phoneme-silence` is an error (`,` shares the pad id, so a silence after it would follow every pad).
- The sequences get longer: in the research runs the mean length of en / es utterances went from 128 to 148 ids. Check `--max-phoneme-ids` (the `remap` report shows how many rows exceed it before and after).
- `python -m piper_train.update_model_config` (which rewrites multi-codepoint keys to PUA characters) rewrites the keys in `phoneme_id_aliases` the same way.

An already prepared dataset can be re-encoded from the `phonemes` stored in each row, without running the G2P again. The tool refuses a config that already has `phoneme_id_aliases`:

``` sh
uv run python -m piper_train.tools.phoneme_aliases remap \
  --jsonl /path/to/training_dir/dataset.jsonl \
  --config /path/to/training_dir/config.json \
  --out-jsonl /path/to/aliased_dir/dataset.jsonl \
  --out-config /path/to/aliased_dir/config.json \
  --report /path/to/aliased_dir/remap-report.json \
  --max-phoneme-ids 400
```

To add only some of the aliases, list their tokens with `--phoneme-alias-keys KEY [...]` (it implies `--phoneme-aliases`; `prepare_multilingual_dataset` takes the same flag and `remap` takes `--keys`). For example, `--phoneme-alias-keys ã` encodes pt `ã` as `ɐ̃` while the space and the punctuation stay dropped, so the id sequences of the other languages are the ones a base trained without aliases saw (the setting for [continuing the zs-v1 base](#continuing-a-published-base---init-from-checkpoint)). `phoneme_id_aliases` then lists only the chosen keys, which every runtime accepts as it is. An unknown key, or a key the table cannot take (it has its own id for the token, or no canonical key for it), is an error.

Fine-tuning from a base works even when the base's table has no aliases. `scripts/prepare_single_speaker_finetune.py` adds the aliases to the output `config.json` (the base's config) when the input dataset has them, and stops, naming the line, when the base has aliases but a row's `phonemes` hold an alias token the dataset's table dropped (the fine-tuning data would lack the boundaries and pauses the runtime gives the model). Contract: [`docs/spec/phoneme-alias-contract.toml`](../../spec/phoneme-alias-contract.toml).

#### Migrating from eSpeak preprocessing

`piper_train.preprocess` no longer has the eSpeak path (`--phoneme-type espeak`, formerly the default) or the codepoint path (`--phoneme-type text`), and `--tashkeel` (Arabic diacritization for the eSpeak path; Arabic is not supported) is removed. These options now stop with an error message. No piper-plus runtime loads a config whose `phoneme_type` is `espeak` or `text`.

- To keep training an existing eSpeak-based model or dataset, use upstream Piper or an environment with piper-plus v2.1.0 or earlier, which still has the eSpeak path. In those versions the `preprocess` extra installs `piper-phonemize` only on macOS x86_64 with CPython 3.11 / 3.12 (see the environment marker in that version's `pyproject.toml`); the extra no longer exists after Issue #996.
- To switch to the piper-plus G2P, preprocess again from `metadata.csv`. Because `dataset.jsonl` is opened in append mode, preprocessing stops with an error when the output directory already has a `config.json` whose `phoneme_type` is `espeak` / `text`, or whose `phoneme_type` / `phoneme_id_map` differs from the current run, so old eSpeak ids and new ids are never mixed. Use a new output directory.
- `scripts/prepare_single_speaker_finetune.py` also stops when the input dataset's or the base's `config.json` has `phoneme_type` `espeak` / `text`, instead of silently remapping old eSpeak phonemes to new ids by matching token strings.

### Auditing a Dataset (read-only)

`piper_train.tools.audit_dataset` measures every utterance and writes a decision candidate per row (`keep` / `review` / `reject`) without touching the manifest or the audio (issue #1450). Dropping rows is a separate step (see below).

``` sh
uv run python -m piper_train.tools.audit_dataset \
  --dataset-dir /path/to/training_dir/ \
  --manifest eval=/path/to/eval.jsonl \
  --output /path/to/audit/audit.jsonl \
  --jobs 8
```

- Input: `--dataset-dir` reads `dataset.jsonl` (or an LJSpeech `metadata.csv`) as split `train`; `--manifest SPLIT=PATH` adds more splits. `language` / `corpus` come from the row (`language_id` through `config.json`), else `--default-language` / `--default-corpus`. A `metadata.csv` is read as `preprocess` reads it: a row `preprocess` stops on (fewer than 2 or more than 3 columns, an empty id, text or speaker) is counted as invalid and not audited, and `--single-speaker` reads a third column as the normalized text (`id|text|normalized_text`) instead of the speaker.
- Output: `audit.jsonl` has one JSON object per row with `decision`, `reasons`, `metrics`, `missing` (measurements that could not be taken, such as F0 without pyworld), `not_applicable` (checks that do not apply to the file, such as the SNR of an utterance without a pause), `not_run` (ASR, phoneme recognition and forced alignment are not run yet), `duplicates` and `tool` (git commit, threshold version and the hash of the thresholds; the version is 3 since the speaking rate was added). `missing` and `not_applicable` decide nothing. `audit.summary.json` has the retention rate per split, language, corpus and speaker, the counts of `missing` / `not_applicable`, and the audio / text / speaker overlap between splits.
- `reject` reasons: missing or unreadable audio, too short, silent, a band-limited recording (`band_cutoff60_low`), a transcript with nothing but punctuation or symbols (`text_empty`, such as `-`, `—` or `.`), and the same audio twice in one split. `review` reasons (provisional thresholds): clipping, low SNR, F0 anomalies, a transcript of one character (`text_too_short`), a speaking rate far below the speaker's (`text_rate_low`), an external transcript score past its threshold (`transcript_score_low` / `transcript_score_high`), and the same audio in two splits. The module docstring lists every measurement and where each default comes from.
- Band: `cutoff60_hz` is the highest frequency within 60 dB of the spectral peak, measured over the active frames only, and a row is rejected below `--cutoff60-min` (8000 Hz). It measures the shape of the recording's band (a low-pass, audio resampled from a lower rate), not how much high-frequency energy the voice has. The 8 kHz default comes from the audit of the train splits in issue #1450 and has not been checked by listening; listen to `reason_examples` in the summary before relying on it. The per-utterance `hi_ratio` and `fmax999` are still recorded, but decide nothing by default: in that audit 98-99 % of the ja / en / zh rows they rejected were normal full-band recordings of short utterances, humming, or low or breathy voices. `--hi-ratio-min 0.0005 --fmax999-min 6000` (the v9 corpus gate) turns them into `review` reasons.
- Silence: a frame is active at -34 dB or more relative to the file's peak, so a quiet recording (AISHELL-3 peaks of 0.03-0.08) is not silent. A row is `silent` when its peak is below `--min-peak` (0.01) or no frame is active. Preprocessing does not drop silent files: `preprocess` uses an absolute -34 dBFS only to trim the edges (a file in which no frame reaches it stays untrimmed), and `prepare_multilingual_dataset` runs no VAD for AISHELL-3 and CML-TTS.
- SNR: the 95th minus the 10th percentile of frame energy. It is not judged (`not_applicable`, `snr_db` `null`) when the pauses are digital silence (below -100 dBFS, `digital_silence`) or when the file has no pause: more than 90 % of its frames are active and its quietest frames look like voice, not noise (spectral flatness below `--min-noise-flatness` 0.3, `no_pauses`). Broadband noise loud enough to fill the pauses is still judged; strongly coloured noise (rumble) that fills them is not judged, because its spectrum falls off like a voice's.
- Speaking rate (`review`: `text_rate_low`): finds a transcript that covers only the first part of the audio, without ASR. The transcript is counted in kana of the reading for `ja` (pyopenjtalk, small ャュョァィゥェォ not counted) and in characters after removing punctuation, symbols and spaces for `zh` / `ko` / `en` / `es` / `fr` / `pt` / `sv`, and divided by the active seconds (`text_units` / `speech_sec` = `text_rate`). A row is a `review` candidate when `text_rate_rel`, its rate over the median rate of the same corpus, language and speaker, is below `--min-text-rate-rel` (0.4; 0 turns the reason off). In the issue #1450 audit of the ja train split, 554 of 60,233 rows were below 0.4, 329 of them from a speaker whose transcripts often stop after the first sentence, and 34 of the 43 among them that ASR had read were misread. It is not judged (`not_applicable` `text_rate`) for a row without a transcript (`no_text`), a language without a counter (`no_counter`), a silent row, or a speaker with fewer than `--min-rate-utterances` (20) measured rows (`few_utterances`). Without pyopenjtalk the `ja` rate is `missing`. A speaker whose transcripts are mostly truncated moves its own median and is not found.
- External transcript score (`review`, off by default): `--transcript-score-field NAME` reads a number from each manifest row (CML-TTS `levenshtein`, a CER from an ASR run elsewhere) into `metrics.transcript_score`. `--min-transcript-score X` reviews a lower score (`transcript_score_low`, for a similarity; the #1450 audit used `levenshtein` below 0.7) and `--max-transcript-score X` a higher one (`transcript_score_high`, for an error rate). A row without the field or with a value that is not a number is `missing` (`no_field` / `invalid_value`) and not judged. The thresholds need the field.
- Set thresholds on the training data. Do not tune them on an evaluation split.

To train on the filtered data, write a new dataset directory from the decisions. `apply_audit` reads the source `dataset.jsonl` and the `audit.jsonl` of an audit run with `--dataset-dir` on it, and writes `dataset.jsonl` without the excluded rows, the same `config.json` and `apply_audit.json` (the dropped rows with their reasons, the counts, and the audit's commit and thresholds hash). The source is never changed.

``` sh
uv run python -m piper_train.tools.apply_audit \
  --dataset-dir /path/to/training_dir/ \
  --audit /path/to/audit/audit.jsonl \
  --output-dir /path/to/training_dir_filtered/ \
  --exclude reject
```

- `--exclude reject` (default) drops the `reject` rows; `--exclude reject,review` also drops the `review` rows.
- `--exclude-ids FILE` (repeatable) also drops the rows named in an external list, such as transcript mismatches from an ASR run or the CML-TTS Levenshtein scores. Each entry has `split`, `id` (the audit's id: `id`, else `utt_id`, else `audio_path`) and `reason`: a `.jsonl` file holds one object per line (`{"split": "train", "id": "wav/a.wav", "reason": "asr_cer_high"}`), a `.tsv` file starts with the header `split<TAB>id<TAB>reason` and is split on tabs without quoting. Entries of another split are ignored. An id with no row in the dataset, or an id listed twice (in one list or across lists), stops with exit status 2; `--allow-missing-exclude-ids` ignores ids with no row and lists them in `apply_audit.json`. The listed rows are recorded under `excluded_by_list` (list, line and reason, and the row's audit decision), apart from the rows dropped by an audit decision (`excluded`), and each list's path and sha256 under `exclude_ids`. The record holds no time stamp, so two runs on the same inputs write the same bytes.
- Relative paths in the rows (`audio_path`, `audio_norm_path`, `audio_spec_path`, `f0_path`, `speaker_embedding_path`) become absolute, because training reads them relative to the directory of `dataset.jsonl`. `config.json` is copied unchanged: speaker ids are not renumbered even when a speaker loses every row.
- Rows and audit records are matched by split and id. A row without a record, a record without a row, a duplicated id, or a different `audio_path` stops with exit status 2 (the audit is stale or of other data); `--allow-unaudited` keeps unaudited rows instead and lists them in `apply_audit.json`. The output directory must be new or empty and outside the source directory.
- Audit the source directory, not the written one: its `audio_path` values are absolute, so a row without an `id` gets a different id there and no longer matches the first audit.


## 3段階前処理パイプライン

大規模データセット（数万発話）では、従来の一体型前処理（~12 utt/s）を3段階に分離することで約5-8倍高速化できます（合計 10-15 分 vs 従来 ~80 分）。

> worker を 2 つ以上使うとき (`preprocess --max-workers`、`cache_audio` / `add_prosody_features` / `prepare_multilingual_dataset` / `prepare_bilingual_dataset` の `--workers`、`audit_dataset` の `--jobs`)、各 worker の torch・BLAS・OpenMP・numexpr・onnxruntime は既定で 1 スレッドで動きます (以前は worker ごとに全コア分のスレッドを作り、96 コアで load average が 3,200 になっていました)。worker あたりのスレッド数を変えるときは `OMP_NUM_THREADS` (torch と OpenMP) / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` / `VECLIB_MAXIMUM_THREADS` / `NUMEXPR_NUM_THREADS` / `PIPER_PLUS_INTRA_THREADS` (onnxruntime) を指定すると、その値を使います。worker が 1 つのときは変わりません。

### Stage 1: 音素化（--skip-audio）

```bash
uv run python -m piper_train.preprocess \
  --input-dir /path/to/dataset \
  --output-dir /path/to/training_dir \
  --language ja --sample-rate 22050 --dataset-format ljspeech \
  --max-workers 30 --skip-audio
```

`--skip-audio` を指定すると音声処理をスキップして音素化のみを実行します（~538 utt/s）。

### Stage 2: 音声正規化（cache_audio）

```bash
uv run python -m piper_train.tools.cache_audio \
  --dataset /path/to/training_dir/dataset.jsonl \
  --cache-dir /path/to/training_dir/cache/22050 \
  --sample-rate 22050 \
  --workers 30
```

Energy VAD + soxr リサンプリングで音声を正規化し `.pt` ファイルに保存します。`dataset.jsonl` の `audio_norm_path` と `audio_spec_path` (Stage 3 が `.pt` の隣に作る `.spec.pt`) を絶対パスで書き込みます。相対の `audio_path` は、まず `dataset.jsonl` のディレクトリから探し、無ければ作業ディレクトリから探します。

> 学習は `dataset.jsonl` の相対パスを、作業ディレクトリではなく `dataset.jsonl` のあるディレクトリから解決します。`preprocess` / `cache_audio` / `prepare_multilingual_dataset` などの書く側は、相対の `--output-dir` / `--cache-dir` を渡しても絶対パスを書きます。古い版の `preprocess` に相対の `--output-dir` を渡して作った `dataset.jsonl` は、パスが作業ディレクトリ基準のため学習が読めません。作り直してください。

### Stage 3: スペクトログラム計算（batch_spectrograms）

```bash
uv run python -m piper_train.tools.batch_spectrograms \
  --cache-dir /path/to/training_dir/cache/22050 \
  --workers 30
```

CPU 並列でスペクトログラムを計算し `.spec.pt` ファイルを保存します。この3段階パイプラインは Zero-Shot TTS の大規模データセット準備にも使用します。


## Training a Model

Once you have a `config.json`, `dataset.jsonl`, and audio files (`.pt`) from pre-processing, you can begin the training process with `uv run python -m piper_train`

For most cases, you should fine-tune from an existing piper-plus checkpoint, such as the public [`zs-v1` base](https://huggingface.co/ayousanz/piper-plus-base/tree/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1). The dataset must use the same quality preset, sample rate, and phoneme inventory as the base checkpoint, but does not necessarily need to be in the same language. Checkpoints from upstream rhasspy/piper (`rhasspy/piper-checkpoints`, e.g. lessac) use the removed HiFi-GAN decoder and an older torch; v2.0 cannot resume or fine-tune from them.

The dataset must also have the base's phoneme ID layout. `zs-v1` has `phoneme_type` `multilingual`: it was trained with a pad between phonemes, and the runtimes build its input the same way. `--language ja` (`openjtalk`) puts no pad between phonemes, so preprocess Japanese data for `zs-v1` with the base's languages, `--language ja-en-zh-es-fr-pt`; `en`, `zh`, `es`, `fr` and `pt` alone already use the padded layout. Then align the dataset to the base with `scripts/prepare_single_speaker_finetune.py --input-dir PREPARED --base-config BASE_CONFIG --output-dir ALIGNED`. It matches the base's keys in their PUA spelling (`src/python/g2p/piper_plus_g2p/data/pua.json`): preprocess writes `ɐ̃`, `ɔɪ` and the other multi-codepoint phonemes as one PUA character and the `zs-v1` config as the plain code points, with the same ids (before this, a dataset with such a phoneme stopped as "absent from the base vocabulary"). It stops, naming the `--language` to use, when the dataset's `phoneme_type` has the other layout or an utterance has two phonemes without a pad between them (Issue #1216: the `zs-v1` base read unpadded Japanese at a CER of 143%, padded at 16.6%). The six-language path picks each utterance's language from its characters, so a Japanese sentence with no kana (kanji only) is phonemized as Chinese; check that every row of `dataset.jsonl` has `language_id` 0 (`ja`) and rewrite or drop the others.

The Colab notebook [`notebooks/finetune.ipynb`](../../../notebooks/finetune.ipynb) fine-tunes the public `zs-v1` base on one speaker. It fetches the training source at a fixed dev commit that contains the native G2P preprocessing (PR #1001), because no release tag contains it yet, and accepts `PRIMARY_LANGUAGE` `ja`, `en`, `zh`, `es`, `fr` or `pt` without eSpeak NG. It preprocesses `ja` with `--language ja-en-zh-es-fr-pt` for the padded layout above and the other languages alone. `sv` stops in the settings cell: the `zs-v1` base has no Swedish language or Swedish-only phonemes. The notebook aligns the preprocessed dataset to the base's 173-symbol `phoneme_id_map` and `language_id_map` with `scripts/prepare_single_speaker_finetune.py` from that commit, which stops instead of remapping a phoneme or language the base does not have.

> **Inference note for notebook models:** the fine-tuned model keeps the base's six-language `language_id_map`, so pass the dataset's language at inference: `piper_train.infer_onnx --language es`, `piper-plus --language es` (Issue #1006), or the language's id from `language_id_map` as `language_id` in the `piper_plus` API. Without it, `piper_train.infer_onnx` reads the text as `ja`, and the `piper-plus` CLI and API read Latin-script `en`, `es`, `fr` and `pt` text with English rules.

### Multi-GPU Training

Piper supports multi-GPU training using PyTorch Lightning's DDP (Distributed Data Parallel) strategy:

```sh
# Use 2 GPUs with DDP; batch-size is per GPU
NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
uv run python -m piper_train \
    --dataset-dir /path/to/training_dir/ \
    --accelerator 'gpu' \
    --devices 2 \
    --strategy ddp \
    --batch-size 16 \
    --max_epochs 10000
```

Key features for multi-GPU training:

- **NCCL environment variables**: `NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` are required for stable multi-GPU training
- **Automatic learning rate scaling**: Enabled by default. Use `--disable_auto_lr_scaling` to turn off
- **Optimized DDP settings**: Automatically configured for VITS models
- **DataLoader optimizations**: `pin_memory` and `persistent_workers` enabled by default

It is **highly recommended** to train with the training image in
[`docker/python-train/Dockerfile`](../../../docker/python-train/Dockerfile)
(CUDA 12.8.1 + cuDNN 9, Ubuntu 24.04, Python 3.13, torch 2.11 cu128). Build and
run instructions are in [`docker/README.md`](../../../docker/README.md).

As an example, we will fine-tune the public `zs-v1` base checkpoint into a
single-speaker voice. Download `base.ckpt` from the pinned revision and run the
following command in your training environment:

``` sh
wget -q "https://huggingface.co/ayousanz/piper-plus-base/resolve/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/base.ckpt" \
  -O /path/to/zs-v1/base.ckpt

uv run python -m piper_train \
    --dataset-dir /path/to/training_dir/ \
    --prosody-dim 16 \
    --accelerator gpu --devices 1 --precision bf16-mixed \
    --max_epochs 500 --batch-size 4 --samples-per-speaker 4 \
    --checkpoint-epochs 50 --quality medium \
    --base_lr 2e-5 --disable_auto_lr_scaling \
    --ema-decay 0.9995 --max-phoneme-ids 400 \
    --val-every-n-epochs 50 --audio-log-epochs 50 \
    --resume-from-multispeaker-checkpoint /path/to/zs-v1/base.ckpt \
    --default_root_dir /path/to/output-dir
```

`--resume-from-multispeaker-checkpoint` loads the weights only (optimizer state
is reset and training starts from epoch 0) and enables `--freeze-dp`
automatically (`--no-freeze-dp` opts out; see
[Transfer Learning](#transfer-learning-転移学習)). The `zs-v1` base uses 173 symbols, so build `dataset.jsonl` with
the `phoneme_id_map` / `num_symbols` from the `zs-v1` `config.json` (see the
phoneme inventory note in
[Pretrained Models](../development/pretrained-models.md)). The base is an
experimental functional release, not a quality-approved model. See
[Transfer Learning](#transfer-learning-転移学習) for details.


#### New defaults

The following features are enabled by default and do not need explicit flags:

- **Prosody features** (`--prosody-dim 16`): A1/A2/A3 accent features from OpenJTalk are fed into the Duration Predictor. Their projection (`prosody_proj`) is trained by the duration loss, which still does not reach the text encoder or the speaker / language conditioning (#1445). In a multilingual model (`num_languages > 1`) only Japanese (`prosody_language_ids`, fixed to `{0}`; the training CLI has no option for it) feeds real features; for the other languages the features are zeroed, so only the projection's bias learns from them. A single-language model feeds its features as they are.
- **EMA weights** (`--ema-decay 0.9995`): Exponential Moving Average is applied to the decoder for smoother convergence.
- **WavLM Discriminator**: training-only perceptual discriminator (no inference
  graph or inference-speed change). This repository has no controlled MOS study,
  so the size of any quality change is **unmeasured**. It adds approximately
  1--2 GB/GPU in the documented configuration; reduce `--batch-size` if needed.
  Control its weight with `--c-wavlm` (default 0.5). **T4 (16 GB) では
  `--no-wavlm` を推奨**。Ada 6000/RTX 5090 では WavLM を有効にできますが、
  品質改善量は測定してください。**Zero-Shot TTS 学習や T4/V100 の
  multi-GPU 設定では `--no-wavlm` を推奨** (詳細: [Zero-Shot TTS Training](#zero-shot-tts-training))。

追加対応機能を踏まえて学習をする場合は、以下のようになります。学習を再開する際には `--resume_from_checkpoint "${LATEST_CHECKPOINT_PATH}"` をつけて実行します

```sh
# Mixed precision training (faster, less memory)
uv run python -m piper_train \
  --dataset-dir ${PREPROCESSED_MOE_DIR} \
  --accelerator 'gpu' \
  --devices 1 \
  --quality medium \
  --precision 16-mixed \
  --batch-size 64 \
  --max_epochs 150 \
  --checkpoint-epochs 10 \
  --validation-split 0.01 \
  --num-test-examples 10 \
  --num-workers 45 \
  --save-top-k -1
```

> **精度の選択:** parser の既定値は `bf16-mixed` です。Ada/Blackwell
> ではそのまま使えます。T4 では WavLM を無効化し、`16-mixed` または
> OOM 時の `32-true` を試してください。V100 (sm_70) では `32-true`
> と `--no-wavlm` を開始点にし、実機で互換性とメモリを確認してください。

Use `--quality high` to train a larger voice model (resblock type 1, 512 initial decoder channels; sounds better, but is much slower).

You can adjust the validation split (5% = 0.05) and number of test examples for your specific dataset. For fine-tuning, they are often set to 0 because the target dataset is very small.

Batch size can be tricky to get right. It depends on the size of your GPU's vRAM, the model's quality/size, and the length of the longest sentence in your dataset. The `--max-phoneme-ids <N>` argument to `piper_train` will drop sentences that have more than `N` phoneme ids. In practice, using `--batch-size 32` and `--max-phoneme-ids 400` will work for 24 GB of vRAM (RTX 3090/4090). `--max-spec-length <N>` drops utterances whose spectrogram has more than `N` frames instead (at 22050 Hz and hop 256, 700 frames is about 8.1 s); it is off unless you pass it, and the number of excluded utterances is logged at startup.

**Note on multilingual models:** The current public base uses 173 symbols (vs
97 for bilingual JA+EN), which increases embedding-table and GPU memory use.
The G2P code supports 8 languages, but the public `zs-v1` base is trained for
6 (JA/EN/ZH/ES/FR/PT). The following are starting points, not benchmarks:
RTX 6000 Ada 48 GB `--batch-size 32-64` with `bf16-mixed`; RTX 5090 32 GB
`--batch-size 32-48` with `bf16-mixed`; T4 16 GB `--no-wavlm` and a reduced
batch size; V100 16 GB `32-true --no-wavlm` and a reduced batch size. For
single-speaker fine-tuning, start at `--batch-size 4-8` and measure OOM.

### Advanced Training Options

Additional options for fine-tuning your training:

```sh
uv run python -m piper_train \
  --dataset-dir /path/to/training_dir/ \
  --accelerator 'gpu' \
  --devices 1 \
  --batch-size 32 \
  --precision 16-mixed \
  --resume_from_checkpoint /path/to/checkpoint.ckpt
```

> **精度の選択:** parser の既定値は `bf16-mixed` です。Ada/Blackwell
> ではそのまま使えます。T4 は `--no-wavlm` と `16-mixed` を開始点にし、
> V100 (sm_70) は `32-true --no-wavlm` を開始点にしてください。

> **cuDNN のカーネル探索:** 既定では `torch.backends.cudnn.benchmark` を無効にします
> (`--cudnn-benchmark` で有効)。VITS の学習は batch ごとに系列長が変わるため、有効にすると
> conv の形が初めて出るたびに CPU で数秒の探索が走り、ほぼ毎 step 探索になります (#1521)。
> RTX 4090・torch 2.11 の FT では、有効で 0.13〜0.14 it/s、無効で 3.5〜3.6 it/s でした。
> 有効の間は GPU 使用率が 0〜2% で、学習のログが 50 step ごとにしか出ないため、
> 止まったように見えます。形が全部出そろった後も、有効のほうが速くはなりませんでした。
> RTX 5090・batch 24 の学習でも、無効で 1.22 秒/batch が約 0.6 秒/batch になり、
> GPU 電力は約 120 W から約 400 W に上がりました。
> `--no-cudnn-benchmark` は既存の手順のために受け付け、既定と同じく無効にします。

#### Auxiliary prosody heads (`--aux-f0` / `--aux-vuv` / `--aux-energy`)

Optional training-only heads (Issue #1448) predict, for every spectrogram frame, the log F0, the voiced / unvoiced decision and the energy contour from the expanded prior mean (the text encoder output spread over the frames by the alignment). Their losses train the text encoder to carry pitch, voicing and loudness into the prior that inference samples from. The heads are not used at inference and are not in the exported ONNX graph: the model's inputs and outputs do not change, and no F0 file is needed to synthesize.

All three are off by default; off, training is exactly as before (same losses, optimizer parameters and checkpoint keys). Each can be switched on alone:

| Option | Target | Needs | Loss |
|--------|--------|-------|------|
| `--aux-f0` | log F0, standardised per speaker with the mean / std of the **training split** (logged at startup; recomputed each run, not stored in the checkpoint) | F0 caches (`preprocess --extract-f0`) | L1 over voiced frames that have F0 |
| `--aux-vuv` | voiced (1) / unvoiced (0) | F0 caches | binary cross-entropy over frames that have F0 |
| `--aux-energy` | log frame energy of the linear spectrogram, standardised within each utterance (recording gain is arbitrary) | nothing extra | L1 over valid frames |

`--c-aux-f0`, `--c-aux-vuv` and `--c-aux-energy` (default `1.0` each) weight the losses, which are logged as `loss_aux_f0`, `loss_aux_vuv` and `loss_aux_energy`. An unvoiced frame (V/UV target 0) and a frame without F0 (no cache, or padding) are kept apart: unvoiced frames train the V/UV head, frames without F0 train neither F0 head. Training stops at startup if `--aux-f0` / `--aux-vuv` is set and no training utterance has an `f0_path`, and an F0 cache whose frame count differs from its spectrogram is an error (re-run `--extract-f0`).

```sh
# Preprocess with F0 caches (pyworld comes with the train extra as pyworld-prebuilt)
uv run python -m piper_train.preprocess \
  --language ja --input-dir /path/to/dataset_dir/ \
  --output-dir /path/to/training_dir/ --dataset-format ljspeech \
  --single-speaker --sample-rate 22050 --extract-f0

uv run python -m piper_train \
  --dataset-dir /path/to/training_dir/ --batch-size 32 \
  --aux-f0 --aux-vuv --aux-energy
```

Resuming with different `--aux-*` flags is allowed: heads new to the run start from their initial values without optimizer moments, heads no longer requested are dropped, and the generator keeps its optimizer state. Whether the heads improve intonation has not been measured yet; compare against a run without them before adopting them.

#### Pitch spread and pause losses (`--aux-pitch-spread` / `--pause-loss`)

Two more optional training-only losses (Issue #1449). Each can be switched on alone; off (default), training is exactly as before. Neither adds parameters, checkpoint keys or anything to the exported ONNX, so a run can switch them on or off when it resumes.

| Option | Prediction | Teacher | Needs | Loss (logged as) |
|--------|-----------|---------|-------|------------------|
| `--aux-pitch-spread` | std of the `--aux-f0` head's log F0 over an utterance's voiced frames | std of the recorded log F0 over the same frames (per-speaker standardised units) | `--aux-f0` and its F0 caches | `\|std_pred - std_rec\|`, mean over utterances with at least 10 voiced frames (`loss_aux_pitch_spread`) |
| `--pause-loss` | duration predictor's log durations (the stochastic predictor without noise), summed over the tokens of each pause candidate | frames the alignment gives the candidate; present / absent from its silent frames | `phoneme_id_map` in `--dataset-dir/config.json` (no F0) | L1 of `log(1 + frames)`, present and absent candidates weighted equally (`loss_pause`) |

The frame L1 of `--aux-f0` pulls the prediction towards the mean; the spread term asks each utterance to keep its recorded range, and grows for a flattened and an exaggerated contour alike. Frames that are unvoiced, have no F0 data or are padding do not count, and an utterance with fewer than 10 voiced frames is left out.

Pause candidates are found from the phoneme ids alone: the gap between two phonemes that holds a punctuation or word-boundary symbol (space, `,` `.` `;` `:` `!` `?` `…` `—` `–`, Japanese `#` and the CJK forms) or two PAD tokens in a row (Japanese `pau` is written `_`; one PAD between phonemes is only the interleaved padding). BOS, EOS and the runs before the first and after the last phoneme are never candidates, so sentence-final punctuation, whose silence the trimming sets, is not trained. With the built-in phoneme tables and the `zs-v1` base, only Japanese has candidates (`pau` and `#`): the other languages' word-boundary space and punctuation are dropped by preprocessing, so their phoneme ids hold no gap and the loss does nothing for them. Preprocess with `--phoneme-aliases` ([Phoneme aliases](#phoneme-aliases---phoneme-aliases)) to keep them as `#` and two PADs, which are candidates. A candidate is a pause when at least `--pause-min-ms` (default 50 ms) of its frames lie `--pause-silence-db` (default 40 dB) below the utterance's loud level (95th percentile of its frame energies), and not a pause when less than half of that is silent; in between, or when the gap holds a BOS/EOS id, its label is missing and it is left out. The loss trains the duration predictor (and `prosody_proj`), not the text encoder, so it cannot be combined with `--freeze-dp` (which `--resume-from-multispeaker-checkpoint` turns on; pass `--no-freeze-dp` there).

```sh
uv run python -m piper_train \
  --dataset-dir /path/to/training_dir/ --batch-size 32 \
  --aux-f0 --aux-pitch-spread --pause-loss
```

`--c-aux-pitch-spread` and `--c-pause` (default `1.0` each) weight the losses. Whether either improves intonation or pauses has not been measured yet; compare against a run without them before adopting them.


### Multi-Speaker Fine-Tuning

If you're training a multi-speaker model, use `--resume_from_single_speaker_checkpoint` instead of `--resume_from_checkpoint`. This will be *much* faster than training your multi-speaker model from scratch.

For multi-speaker models, use `--samples-per-speaker <N>` to activate the `SpeakerBalancedBatchSampler`, which ensures each batch contains balanced speaker representation and prevents Duration Predictor collapse. For example, `--batch-size 20 --samples-per-speaker 2` with 10 speakers gives an effective batch of 20.

An epoch has as many batches as can be filled with distinct speakers (per language group when language-balanced sampling is on), which is about one use of every training utterance even when speakers have very different utterance counts. A speaker whose utterances do not all fit uses a different subset each epoch. Speakers with fewer training utterances than `--samples-per-speaker` (after the validation split) are never sampled; the sampler logs them. With language-balanced sampling every language that has such speakers gets slots: each batch gives every language `speakers per batch // languages` slots and rotates the remaining slots over the languages in an order shuffled each epoch, so every language contributes the same number of speakers per epoch (give or take one), and the epoch ends when the first language runs out of distinct speakers.


## Zero-Shot TTS Training

Zero-Shot TTS allows the model to reproduce a target speaker's voice from a reference audio at inference time, without requiring that speaker to appear in training. This is implemented via CAM++ speaker embeddings (192-dim, ONNX, Apache-2.0).

> For full configuration details and architecture choices, see **CLAUDE.md** in
> the project root. The command below is a reproducible example; its epoch
> count is a training setting, not a statement about the public base release.

### Prerequisites: CAM++ Speaker Encoder

Download the CAM++ ONNX model from the public `zs-v1` bundle. Pin the Hugging
Face revision and verify the published SHA-256 before using it with a matching
v2 Zero-Shot checkpoint:

```bash
mkdir -p /data/piper/models
wget -q "https://huggingface.co/ayousanz/piper-plus-base/resolve/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/campplus.onnx" \
  -O /data/piper/models/campplus.onnx
echo "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73  /data/piper/models/campplus.onnx" \
  | sha256sum -c -
```

The verified public file is 192-dimensional and Apache-2.0 licensed. The
`zs-v1` bundle also contains `base.onnx`, `base.ckpt`, and the matching config;
it is an experimental functional release, not a quality-approved model. The
private `ayousanz/campplus-onnx` research repository remains unchanged.

### Step 1: Extract Per-Utterance Speaker Embeddings

Extract a 192-dim speaker embedding for each utterance and write paths into `dataset.jsonl`:

```bash
# Per-utterance (recommended for training)
uv run python -m piper_train.extract_speaker_embedding \
  --encoder /data/piper/models/campplus.onnx \
  --dataset-dir /path/to/training_dir \
  --per-utterance --batch-size 64 --num-workers 12

# Per-speaker average (for inference reference files)
uv run python -m piper_train.extract_speaker_embedding \
  --encoder /data/piper/models/campplus.onnx \
  --dataset-dir /path/to/training_dir \
  --output-dir /path/to/embeddings
```

Per-utterance extraction adds `speaker_embedding_path` to each line in `dataset.jsonl`. Each embedding is stored as a `(192,)` float32 NumPy array (`speaker_embeddings/{hash}.npy`). Inference is done one utterance at a time to avoid zero-padding artefacts.

Only utterances whose embedding exists get `speaker_embedding_path`. An utterance whose `.pt` audio is missing or cannot be loaded gets no path (a stale path from an earlier run is removed), and the run logs how many utterances failed and lists the first ten. Training gives such an utterance a zero embedding, so check the warning and fix the audio before training when the count is not small. When every utterance fails, the tool exits with status 1 and leaves `dataset.jsonl` untouched. `dataset.jsonl` is backed up to `dataset.jsonl.bak` and rewritten through a temporary file, so a crash while writing never leaves a truncated file.

### Step 2: Training Command

```bash
WANDB_MODE=disabled NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
uv run python -m piper_train \
  --dataset-dir /data/piper/dataset-zero-shot-20speakers \
  --prosody-dim 16 \
  --accelerator gpu --devices 4 --precision 16-mixed \
  --max_epochs 100 --batch-size 20 --samples-per-speaker 4 \
  --checkpoint-epochs 2 --quality medium \
  --base_lr 2e-4 --disable_auto_lr_scaling \
  --ema-decay 0.9995 --num-workers 4 --no-pin-memory \
  --no-wavlm \
  --spk-emb-noise-sigma 0.05 \
  --d-update-interval 1 \
  --lr-scheduler cosine --lr-warmup-epochs 5 --lr-min 1e-5 \
  --c-spk 1.0 \
  --speaker-encoder-path /data/piper/models/campplus.onnx \
  --default_root_dir /data/piper/output-zero-shot-20speakers-zs-v1
```

Key flags for zero-shot training:

| Flag | Value | Purpose |
|------|-------|---------|
| `--no-wavlm` | — | WavLM is disabled; CAM++ SCL handles perceptual quality |
| `--speaker-encoder-path` | campplus.onnx path | Enables Speaker Consistency Loss (SCL) during training |
| `--c-spk` | 1.0 | SCL loss weight |
| `--spk-emb-noise-sigma` | 0.05 | Gaussian noise on embeddings for better generalisation to unseen speakers |
| `--lr-scheduler cosine` | — | Cosine annealing (more stable than exponential) |
| `--lr-warmup-epochs 5` | — | Linear warm-up before cosine decay |
| `--max_epochs 100` | — | Prevents overfitting on 20-speaker datasets |

### GPU Recommendations

| Parameter | T4 15GB × 4 | V100 16GB × 4 | RTX 6000 Ada 48GB × 1 |
|-----------|-------------|---------------|----------------------|
| `--devices` | 4 | 4 | 1 |
| `--precision` | `16-mixed` | `32-true` | `bf16-mixed` |
| `--batch-size` | 20 | 12 | 160 |
| `--samples-per-speaker` | 4 | 2 | 8 |
| `--num-workers` | 4 | 0 | 8 |
| `--no-pin-memory` | required | required | not needed |
| `--no-compile` | recommended | recommended | not needed |

**Note:** With DDP, total DataLoader workers = `--num-workers` × `--devices`. Keep this below ~16 to avoid CPU RAM exhaustion.

### Step 3: ONNX Export

```bash
# Zero-shot mode (speaker embedding input)
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
  --export-mode zero-shot \
  /path/to/checkpoint.ckpt /path/to/output_zeroshot.onnx

# Auto-detect the model mode for a traditional speaker-ID checkpoint
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
  --export-mode auto \
  /path/to/checkpoint.ckpt /path/to/output_sid.onnx
```

### Step 4: Zero-Shot Inference

```bash
# Python: reference audio → auto embedding extraction
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
  --model /path/to/zero_shot_model.onnx \
  --config /path/to/config.json \
  --output-dir /path/to/output \
  --text "こんにちは、今日は良い天気ですね。" \
  --speaker-audio /path/to/reference.wav \
  --speaker-encoder /data/piper/models/campplus.onnx

# C++ / C# / Rust / Go: pre-generated .npy embedding file
./piper-plus -m model.onnx -c config.json \
  --text "こんにちは" \
  --speaker-embedding /path/to/speaker.npy \
  -f output.wav
```

The `--speaker-embedding` option accepts a `.npy` file of float32 values (192 for a zero-shot model) or, in the native CLIs, a raw float32 little-endian binary (768 bytes for 192 values). It is supported across all native CLIs (C++, C#, Rust, Go) and the Python CLI. The C++, C#, Rust and Go CLIs pad or truncate the values to 192 for a zero-shot model; a model with `speaker_embedding_mask` takes them at its own width (e.g. 256), and the Python CLI passes the file's length through.

Recommended inference defaults for zero-shot models: `noise_scale=0.4`, `noise_scale_w=0.5`.


### Multilingual Training (6言語ベース)

Piper supports multilingual pretraining with up to 8 languages: Japanese (ja), English (en), Chinese (zh), Korean (ko), Spanish (es), French (fr), Portuguese (pt), and Swedish (sv).

**Supported languages and Phonemizers:**

| Language | Code | Phonemizer | Dependency |
|----------|------|------------|------------|
| Japanese | ja | JapanesePhonemizer | pyopenjtalk |
| English | en | EnglishPhonemizer | Bundled `g2p-en` 2.1.0 source (Apache-2.0 + Tacotron MIT; no external `g2p-en`/`Distance`) |
| Chinese | zh | ChinesePhonemizer | pypinyin (MIT) |
| Spanish | es | SpanishPhonemizer | Rule-based (no dependency) |
| French | fr | FrenchPhonemizer | Rule-based (no dependency) |
| Portuguese | pt | PortuguesePhonemizer | Rule-based (no dependency) |
| Korean | ko | KoreanPhonemizer | g2pk2 (Apache-2.0, optional) |
| Swedish | sv | SwedishPhonemizer | Rule-based (no dependency) |

> **Note:** Korean (ko) and Swedish (sv) G2P are code-ready but no Korean or Swedish model has been trained yet. The current 6-language base model does not include Korean or Swedish data.

**Multilingual pretraining command template:**

```sh
NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
uv run python -m piper_train \
  --dataset-dir /path/to/multilingual-dataset \
  --prosody-dim 16 \
  --accelerator gpu --devices 4 --precision bf16-mixed \
  --max_epochs 75 --batch-size 32 --samples-per-speaker 2 \
  --checkpoint-epochs 5 --quality medium \
  --base_lr 2e-4 --disable_auto_lr_scaling \
  --ema-decay 0.9995 \
  --max-phoneme-ids 400 \
  --audio-log-epochs 5 \
  --default_root_dir /path/to/output-dir
```

**Key parameters (Ada 6000 / RTX 5090 想定):**

| Parameter | Rationale |
|-----------|-----------|
| `--max_epochs 75` | Example setting for a large pretraining run; step count depends on the dataset and batch size |
| `--batch-size 32` | Ada 6000 48GB / RTX 5090 32GB で快適 (V100 16GB では 20 に絞る) |
| `--samples-per-speaker 2` | Balances speaker representation across languages |
| `--precision bf16-mixed` | Ada/Blackwell の BF16 Tensor Core 活用 (Issue #527 / DR-008、 旧 V100 互換は `32-true`) |
| WavLM 有効 | Ada/Blackwell 48GB+ で利用可。 T4 (16GB) は `--no-wavlm` で VRAM 節約 |

**Language-balanced sampling:** When the speaker count ratio between languages exceeds 3:1, `--language-balanced-sampling` is **automatically enabled** to ensure balanced representation across language groups. You can also force it on with `--language-balanced-sampling`.

**Dataset preparation:** Use `uv run python -m piper_train.tools.prepare_multilingual_dataset` to create a multilingual dataset from individual language sources. The current 6-language dataset uses 173 symbols in the `phoneme_id_map`; adding Swedish would increase this count.


### Transfer Learning (転移学習)

Transfer a multilingual multi-speaker model to a single-speaker voice using `--resume-from-multispeaker-checkpoint`. This automatically handles:

1. Removal of `emb_g` (speaker embedding)
2. Correction of `emb_lang` (language embedding)
3. Enabling `--freeze-dp` (Duration Predictor freezing), unless `--no-freeze-dp` is given

**Training the duration predictor (`--no-freeze-dp`):** the automatic freeze stays the default. With data in one language, training the duration predictor shifts the other languages' durations (0.58-0.82x the frozen lengths in the Issue #1447 measurement), so keep it frozen when the voice must speak several languages. When the fine-tuned voice is used in the data's language only, `--no-freeze-dp` trains the duration predictor and `prosody_proj` too; in that measurement it made the Japanese unit-length error slightly smaller (mean |log ratio| 0.235 → 0.207). `--pause-loss` trains the duration predictor, so a multispeaker fine-tune needs `--no-freeze-dp` to use it. A run resumed with `--resume_from_checkpoint` keeps its value when neither flag is given; a flag that contradicts it is refused while the checkpoint holds an optimizer state.

**Single-speaker fine-tuning command template:**

```sh
uv run python -m piper_train \
  --dataset-dir /path/to/finetune-dataset \
  --prosody-dim 16 \
  --accelerator gpu --devices 1 --precision bf16-mixed \
  --max_epochs 500 --batch-size 8 --samples-per-speaker 4 \
  --checkpoint-epochs 50 --quality medium \
  --base_lr 2e-5 --disable_auto_lr_scaling \
  --ema-decay 0.9995 \
  --max-phoneme-ids 400 \
  --val-every-n-epochs 50 \
  --audio-log-epochs 50 \
  --resume-from-multispeaker-checkpoint /path/to/base-model.ckpt \
  --default_root_dir /path/to/output-dir
```

**Parameter differences from pretraining:**

| Parameter | Pretraining | Fine-tuning | Reason |
|-----------|-------------|-------------|--------|
| `--devices` | 4 | 1 | Small data makes DDP overhead excessive |
| `--base_lr` | 2e-4 | 2e-5 | 1/10 to prevent catastrophic forgetting |
| `--batch-size` | 20 | 4 | e.g. 100 utterances / 4 = 25 batches/epoch |
| `--freeze-dp` | not set | auto-enabled (`--no-freeze-dp` to opt out) | Prevents DP catastrophic forgetting |
| `--audio-log-epochs` | 5 | 50 | Match validation frequency |

**Multilingual voice unification:**

For single-speaker multilingual models, `emb_lang` embeddings are automatically unified during ONNX export (`--unify-emb-lang`, auto-enabled when `num_speakers <= 1 and num_languages > 1`). The source language embedding (default: lang[0]) is copied to all other languages to ensure consistent voice timbre.

1. **Training**: `--resume-from-multispeaker-checkpoint` preserves all `emb_lang` embeddings so the frozen DP receives correct conditioning
2. **ONNX export**: `export_onnx` automatically copies `emb_lang[0]` → `emb_lang[1:N]` (use `--no-unify-emb-lang` to disable, `--unify-emb-lang-source N` to change source)

### Continuing a published base (`--init-from-checkpoint`)

The public Zero-Shot base (`releases/zs-v1/base.ckpt`) holds the weights and the EMA state but no optimizer or scheduler state. `--resume_from_checkpoint` is for continuing a run. Given a checkpoint without `optimizer_states` / `lr_schedulers`, it does not try the Lightning restore: it logs a warning with the reason and loads the weights only (`strict=False`, missing and unexpected keys are tolerated and listed) at epoch 0. It does the same, with the error in the warning, when Lightning cannot restore a complete checkpoint (a `load_state_dict` mismatch or an unpickling error). Any other error of a resumed run (out of memory, NCCL, a failing step) stops the run instead of restarting it from the checkpoint's weights, as it used to. To start a new run from a checkpoint's weights, use `--init-from-checkpoint PATH` instead:

- It loads the whole model state: generator, discriminators, and the DINO teacher and center (`spk_proj_teacher`, `dino_center`). Every model key must be in the checkpoint and the other way round, with the same shape; otherwise training stops before the first step and lists the keys. Keys that differ on purpose can be named with `--init-allow-missing PATTERN [...]` (model keys that keep their initial values, e.g. `aux_head` when `--aux-energy` is new) and `--init-allow-unexpected PATTERN [...]` (checkpoint keys that are ignored). A pattern is a glob or a module prefix. A shape mismatch cannot be allowed.
- When the checkpoint has an EMA state (`ema_generator_state`, `ema_spk_proj_state`), the EMA continues from it, so a decoder the run keeps frozen exports the same averaged weights as the base. Without one, the EMA starts from the loaded weights; the log says which. `--init-reset-ema` ignores the checkpoint's EMA state and starts the EMA from the loaded weights (`num_updates` 0; the discriminator EMA stays off, as in a run without one), for example to compare the two starts. It needs `--init-from-checkpoint` and cannot be combined with `--no-ema`.
- Training starts at epoch 0 with a new optimizer. The KL weight and the LR schedule follow the epoch, so set `--kl-annealing-epochs 0` and fix the epoch length with `--limit-train-batches` when continuing a converged base.
- It cannot be combined with `--resume_from_checkpoint`, `--resume_from_single_speaker_checkpoint` or `--resume-from-multispeaker-checkpoint`. A run started this way is continued later with `--resume_from_checkpoint` on its own checkpoints.
- The model options must match the base: the zs-v1 base was trained with `--no-wavlm` and the dataset config must have its `num_symbols` (173), `num_languages` (6) and a multi-speaker `num_speakers`.

**Restricting what the run trains.** These options are off by default; off, the optimizer and the checkpoints are the same as before. They are training-only: the state_dict keys and the exported ONNX do not change.

| Option | Effect |
|--------|--------|
| `--train-only PATTERN [...]` | Trains only the generator parameters whose name matches (glob or module prefix, e.g. `model_g.emb_lang.weight`, `model_g.enc_p`); the other generator parameters get `requires_grad=False`. The discriminators are not restricted. `--freeze-dp` still applies. |
| `--train-embedding-rows NAME=ROWS` | Trains only the listed rows of a 2-D generator parameter, e.g. `model_g.emb_lang.weight=5` or `model_g.enc_p.emb.weight=3,10-12` (repeatable). The other rows get a zero gradient, and the parameter is put in a parameter group with `weight_decay=0`: AdamW's decoupled weight decay (0.01 by default) would otherwise shrink the rows that get no gradient at every step. |
| `--train-phoneme-rows SYMBOL [...]` | Rows of `model_g.enc_p.emb.weight` by phoneme symbol, looked up in the dataset config's `phoneme_id_map` (a multi-codepoint symbol such as `dʒ` may be written as it is or as its PUA character). |

A parameter named by `--train-embedding-rows` / `--train-phoneme-rows` is trained even when `--train-only` does not name it. To train nothing but the chosen rows, name the same parameters in `--train-only`. The chosen scope is saved in the checkpoint's hyperparameters, and `--resume_from_checkpoint` keeps it when the command line gives none (the optimizer's parameter groups depend on it).

Example: teach the zs-v1 base Portuguese by training only the pt language row (language id 5) and the rows of the phonemes only pt uses. Every other weight stays bit-identical, so the other five languages synthesize exactly as before:

```sh
uv run python -m piper_train \
  --dataset-dir /path/to/6lang-dataset \
  --accelerator gpu --devices 1 --precision bf16-mixed \
  --batch-size 20 --samples-per-speaker 4 --language-balanced-sampling \
  --max_epochs 30 --limit-train-batches 1000 --checkpoint-epochs 5 \
  --base_lr 1e-4 --disable_auto_lr_scaling --kl-annealing-epochs 0 \
  --no-wavlm --max-phoneme-ids 400 --c-dino 0 \
  --init-from-checkpoint /path/to/releases/zs-v1/base.ckpt \
  --train-only model_g.emb_lang.weight model_g.enc_p.emb.weight \
  --train-embedding-rows model_g.emb_lang.weight=5 \
  --train-phoneme-rows ẽ ĩ õ ũ ʎ dʒ ɐ ɐ̃ \
  --default_root_dir /path/to/output
```

`--c-dino 0` because `spk_proj` is frozen here, so the DINO loss would only move its teacher. The dataset is prepared against the base's `config.json` with `ã` mapped to `ɐ̃` and no other alias, so the other languages' id sequences stay as the base saw them (see [Phoneme aliases](#phoneme-aliases---phoneme-aliases)).


### WavLM Discriminator

WavLM Discriminator is a Microsoft WavLM-based perceptual quality discriminator.
It is **enabled by default**. This repository has no controlled MOS comparison,
so the size of any quality change is unmeasured.

**Key points:**

- WavLM is used **during training only** -- it is not included in the exported ONNX inference graph, so there is no impact on inference speed
- Adds approximately **1-2 GB GPU memory per GPU**; reduce `--batch-size` if you encounter OOM errors
- Control the discriminator loss weight with `--c-wavlm` (default: 0.5)
- To disable WavLM, use `--no-wavlm` (T4 等 VRAM 16GB GPU で推奨、 Ada/Blackwell では WavLM 有効が canonical)
- Alternatively, set `--c-wavlm 0` to zero out the WavLM loss while keeping the module loaded

**ONNX export for WavLM-trained models:**

Stochastic export (noise_scale sampling) is **enabled by default**, which is the recommended setting for WavLM-trained models. Simply run:

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
    /path/to/model.ckpt \
    /path/to/model.onnx
```

Use `--no-stochastic` only for deterministic debugging:

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
    --no-stochastic \
    /path/to/model.ckpt \
    /path/to/model.onnx
```

**Inference with WavLM-trained models:**

When running inference on a WavLM-trained model, `--noise-scale 0.5` is recommended to reduce potential clipping artifacts:

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model /path/to/model.onnx \
    --config /path/to/config.json \
    --output-dir /path/to/output \
    --text "Hello, this is a test." \
    --noise-scale 0.5
```

**Adjusting WavLM weight:**

If audio clipping occurs (high-amplitude output), try reducing `--c-wavlm`:

```sh
uv run python -m piper_train \
    --dataset-dir /path/to/training_dir/ \
    --accelerator 'gpu' \
    --devices 1 \
    --c-wavlm 0.2 \
    ...
```


### Band-split MRD (帯域分割の識別器)

`--band-split-mrd` で、帯域ごとに判定する識別器 (DAC 型の multi-resolution
spectrogram discriminator、Issue #1446) を MPD に足します。**既定は無効**で、無効のときの学習
(損失・optimizer・checkpoint の key) は何も変わりません。

- STFT 2048 / 1024 / 512 の 3 解像度を、それぞれ 5 帯域 (22.05 kHz で境界 1.1 / 2.8 / 5.5 / 8.3 kHz)
  に分け、帯域ごとの畳み込みで判定します。mel 損失や WavLM 識別器では弱い、2.8 kHz より上のざらつきを狙います。
- `--c-band-split-mrd` (既定 1.0) は、G 側の敵対損失 + feature matching 損失と、D 側の損失に掛ける係数です。
- 学習時だけ使い、ONNX には入りません (推論の速さ・入出力は変わりません)。PQMF と STFT 窓は固定で、学習で更新されません。
- 有効で学習した run を `--resume_from_checkpoint` で再開すると、自動で有効のまま (係数も引き継ぎ) になります。
  無効で学習した checkpoint に途中から足すと、識別器の重みが checkpoint に無いため、再開は weights-only
  (epoch 0、optimizer は初期化) になります。
- 品質の効果は未確認です (6 言語での比較は Issue #1446 で行う)。

```sh
uv run python -m piper_train \
    --dataset-dir /path/to/training_dir/ \
    --band-split-mrd \
    --c-band-split-mrd 1.0 \
    ...
```


### Testing

To test your voice during training, you can use test sentences from `test/fixtures/` or generate your own with the `piper-plus-g2p` package (`src/python/g2p/piper_plus_g2p/`). Run the following command to generate audio files:

```sh
# For Japanese testing
# まず ONNX に変換
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
    /path/to/training_dir/lightning_logs/version_0/checkpoints/last.ckpt \
    /path/to/training_dir/output/model.onnx

# 日本語テスト
uv run python -m piper_train.infer_onnx \
    --model /path/to/training_dir/output/model.onnx \
    --config /path/to/training_dir/config.json \
    --output-dir /path/to/training_dir/output \
    --text "こんにちは、テスト音声です。"

# 英語テスト
uv run python -m piper_train.infer_onnx \
    --model /path/to/training_dir/output/model.onnx \
    --config /path/to/training_dir/config.json \
    --output-dir /path/to/training_dir/output \
    --text "Hello, this is a test." \
    --language en
```

The input format to `piper_train.infer_onnx` is the same as `dataset.jsonl`: one line of JSON per utterance with `phoneme_ids` and `speaker_id` (multi-speaker only). For direct text-to-speech inference without pre-generating a JSONL file, use the `--text` option shown above. Alternatively, use the built-in `piper-plus-g2p` package to phonemize text programmatically (see `src/python/g2p/piper_plus_g2p/`).


#### パイプライン全体のスモークテスト (開発者向け)

`src/python/smoke_tests/test_training_smoke.py` は、前処理から推論までを CPU で通します。
テストの中で小さなデータセット (日本語の短い 6 文、合成した音声、1 話者) を作り、次を順に `python -m` で実行します。

1. `piper_train.preprocess` — `dataset.jsonl` の行数と `config.json` を確かめます。
2. `piper_train` (`--accelerator cpu --precision 32-true --no-wavlm --max_epochs 1 --limit-train-batches 2`) — checkpoint ができ、`global_step` が 4 (2 batch × generator と discriminator の 2 つの optimizer) になったことを確かめます。
3. `piper_train.export_onnx` — ONNX の入出力名を確かめます。
4. `piper_train.infer_onnx --text` — 長さが 0 でない WAV ができ、session が `CPUExecutionProvider` で動いたことを確かめます。
5. `piper_train --resume_from_checkpoint` (2 の checkpoint から 1 batch 続ける) — epoch、`global_step`、AdamW の step 数、LR scheduler、EMA の更新回数が、やり直しではなく続きになっていることと、loss が NaN / Inf で飛ばされた batch が無く重みが有限であることを確かめます。復元に失敗すると `__main__.main` は重みだけを読んで epoch 0 から学習し直し、exit 0 で終わるので、その警告が出ていないことも見ます。
6. 同じ音声を 2 話者・`--language ja-en` で前処理し直し (話者ごとに固定の 192 次元 speaker embedding を付ける)、`--seed 987` で 2 batch 学習して多話者 base を作ります。2 の checkpoint (1 話者、`gin_channels` 0、`emb_lang` も `spk_proj` も無い) からでは、FT で落とす重みも引き継ぐ条件づけも無く、`--resume-from-multispeaker-checkpoint` の経路を通らないためです。この base も 1 batch 再開し、5 の項目に加えて `spk_proj` の EMA の更新回数、DINO の teacher (checkpoint の teacher と student から 1 回分の EMA で決まる値と一致すること) と center (有限であること) が続いていることを確かめます。
7. 同じ音声を 1 話者・`ja-en` で前処理し、6 の base から `--resume-from-multispeaker-checkpoint --base_lr 2e-5 --seed 1234` で 1 batch FT します。確かめること:
   - `--freeze-dp` が自動で有効になり、Duration Predictor が base と完全に同じであること。
   - 落ちた重みが話者の条件づけ (`spk_proj` と DINO の teacher と center) だけであること。
   - ほかの重みがすべて base から 1e-3 以内にあること。base と FT の seed を変えてあり、新しく作ったモデルの重みは enc_p / dec / flow / discriminator のそれぞれ半分を超える tensor で base から 1e-2 以上離れているので (テストはこの前提も確かめます)、base を読まずに初期値のまま学習するとここで落ちます。seed が同じだと generator の 686 tensor のうち 685 が初期値の時点で base と 1e-3 以内にそろい、読まなかったことが見えません。
   - epoch 0 から始まり、optimizer は新しく作られること。EMA も base の EMA ではなく読み込んだ生の重みから始まり、更新回数はこの run の batch 数だけであること。
   - 同じ FT を、optimizer・scheduler・loop・callback の state を外した base (配布する形) からも通します。配布 base の語彙に合わせるデータセットの変換 (`scripts/prepare_single_speaker_finetune.py`) はこのテストの範囲外です。
   - export して `lid` 入力つきの ONNX で WAV を作ります。

```sh
uv run --no-sync python -m pytest src/python/smoke_tests --no-cov -v -s
```

CI では `.github/workflows/training-smoke.yml` が、`src/python/piper_train/**` などを変えたときに実行します。
PR では Python 3.13、dev への push と週 1 回の schedule では 3.13 と 3.14 で回します ([docs/ci/pr-vs-dev-matrix.md](../../ci/pr-vs-dev-matrix.md))。
音声の品質は見ていません。学習の CLI や export の経路が壊れていないかだけを確かめます。

#### GPU 機での確認 (手動、Issue #987)

CI の runner には GPU が無いので、CUDA での学習・FT・再開・export・推論は GPU 機で人が `scripts/gpu_smoke_check.sh` を回して確かめます (判定は `scripts/gpu_smoke_check.py`)。
手順 (専用の仮想環境に cu128 の torch と `onnxruntime-gpu` だけを入れる方法、Windows の Git Bash での注意) と引数はスクリプトの先頭に書いてあります。
`onnxruntime-gpu` は CUDA 12 向けの `<1.26` で、train extra が入れる CPU 版の `onnxruntime>=1.26` とは版が違います (1.26 以降の GPU 版は CUDA 13 が要るため)。

1. torch 2.11.0 / torchaudio 2.11.0 が CUDA 12.8 向けで、GPU が見えること。
2. ONNX Runtime が `onnxruntime-gpu` だけで (CPU 版と両方入っていると落とします)、小さなモデルの session が実際に `CUDAExecutionProvider` で動くこと。
3. 上のスモークテストを `PIPER_PLUS_SMOKE_DEVICE=gpu` で回します。精度は bf16 が使える GPU なら `bf16-mixed`、使えなければ `32-true` です (テストは optimizer の step 数を正確に数え、1 step で重みが動くことを見ます。`16-mixed` の GradScaler は scale を 65536 から始め、勾配があふれた step を飛ばすので、最初の数 step で誤って落ちます)。すべての学習で Lightning が GPU を使ったこと、`infer_onnx --device gpu` の session が `CUDAExecutionProvider` で始まることを確かめます (CUDA を読めないと ORT はエラーにせず CPU で動くため)。
4. 各 ONNX を CUDA で 1 回 profile 付きで合成し、node ごとの provider を `report.txt` に書きます。Conv / ConvTranspose / MatMul / Gemm などの計算の重い node が `CPUExecutionProvider` に載っていたら落とします (shape や index の計算が CPU に載るのは ORT の通常の配置です)。
5. `--model` / `--config` を渡すと、実モデルを GPU と CPU で合成します。1 話者の ONNX (例: つくよみちゃんの `releases/zs-v1`) を渡します。speaker embedding の要る zero-shot base は zero embedding で合成されるので落とします。
6. `--base-ckpt` / `--ft-dataset` を渡すと、実 checkpoint (例: `releases/zs-v1/base.ckpt`) から Template B の設定と `--precision` (T4 などでは `16-mixed`) で数 batch FT し、再開して `global_step` と EMA の更新回数が正確に続くこと、再開でも `--freeze-dp` が引き継がれ DP が base と同じであること、export、GPU / CPU の推論までを確かめます。

結果は `--out` の `report.txt` に残るので、確かめなかった範囲と一緒に issue に貼ります。

### Multilingual Inference (6言語モデル)

For multilingual models, use `--language` to specify the language combination and
`--speaker-id` to select a speaker. The hyphen-separated value is valid only when
the model's `config.json` contains the corresponding language IDs. The public
`zs-v1` base is a 6-language model (`ja-en-zh-es-fr-pt`); the runtime also has
code paths for Korean and Swedish, but that does not make them trained model
languages.

**Japanese (speaker_id=0):**

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model /path/to/multilingual-model.onnx \
    --config /path/to/config.json \
    --output-dir /path/to/output \
    --text "こんにちは、今日は良い天気ですね。" \
    --language ja-en-zh-es-fr-pt --speaker-id 0 --noise-scale 0.4
```

**English (speaker_id=20):**

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model /path/to/multilingual-model.onnx \
    --config /path/to/config.json \
    --output-dir /path/to/output \
    --text "Hello, how are you today?" \
    --language ja-en-zh-es-fr-pt --speaker-id 20 --noise-scale 0.4
```

**Chinese:**

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model /path/to/multilingual-model.onnx \
    --config /path/to/config.json \
    --output-dir /path/to/output \
    --text "你好，今天天气很好。" \
    --language ja-en-zh-es-fr-pt --speaker-id 162 --noise-scale 0.4
```

**Spanish:**

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model /path/to/multilingual-model.onnx \
    --config /path/to/config.json \
    --output-dir /path/to/output \
    --text "Hola, ¿cómo estás hoy?" \
    --language ja-en-zh-es-fr-pt --speaker-id 472 --noise-scale 0.4
```

**French:**

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model /path/to/multilingual-model.onnx \
    --config /path/to/config.json \
    --output-dir /path/to/output \
    --text "Bonjour, comment allez-vous aujourd'hui?" \
    --language ja-en-zh-es-fr-pt --speaker-id 535 --noise-scale 0.4
```

**Portuguese:**

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model /path/to/multilingual-model.onnx \
    --config /path/to/config.json \
    --output-dir /path/to/output \
    --text "Olá, como você está hoje?" \
    --language ja-en-zh-es-fr-pt --speaker-id 563 --noise-scale 0.4
```

**Single-speaker fine-tuned model (all languages use speaker_id=0):**

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.infer_onnx \
    --model /path/to/finetuned-model.onnx \
    --config /path/to/config.json \
    --output-dir /path/to/output \
    --text "こんにちは、つくよみちゃんです。" \
    --language ja-en-zh-es-fr-pt --speaker-id 0 --noise-scale 0.4
```


### Tensorboard

Check on your model's progress with tensorboard:

```sh
tensorboard --logdir /path/to/training_dir/lightning_logs
```

Click on the scalars tab and look at both `loss_disc_all` and `loss_gen_all`.
Treat a plateau as one signal only; epoch counts depend on the dataset and must
be checked with held-out and human evaluation. The older 2000/1000-epoch values
were heuristics, not a current quality target.

### Wandb (Weights & Biases)

Piper supports automatic logging to [Weights & Biases](https://wandb.ai/) for real-time monitoring of training metrics.

#### Setup

```sh
# `wandb` is included by the workspace training dependencies
uv sync

# Login with your API key
wandb login
```

#### Features

- **Automatic integration**: If wandb is installed, logging is automatically enabled
- **Parallel logging**: Works alongside TensorBoard
- **Project name**: `piper-tts`
- **Run name**: Automatically set to dataset directory name

#### Logged Metrics

- `loss_gen_all`: Generator total loss
- `loss_disc_all`: Discriminator total loss
- `loss_dur`: Duration predictor loss
- `loss_mel`: Mel spectrogram loss
- `loss_kl`: KL divergence loss
- `val_loss`: Validation loss
- `learning_rate`: Current learning rate
- `epoch`: Current epoch

#### Disabling Wandb

If wandb is installed but you want to disable logging:

```sh
# Set environment variable
export WANDB_MODE=disabled

# Or use offline mode
export WANDB_MODE=offline
```

#### Dashboard

Access your training runs at: <https://wandb.ai/your-username/piper-tts>


## Japanese Model Training

For Japanese model training, there are additional considerations:

### Data Format

LJ Speech compatible format:

```text
dataset/
├── wavs/           # Audio files (.wav, 22050Hz, mono, 16-bit PCM)
└── metadata.csv    # Single speaker: id|text / Multi speaker: id|speaker|text
```

### Preprocessing

```sh
uv run python -m piper_train.preprocess \
  --language ja \
  --input-dir /path/to/dataset \
  --output-dir /path/to/preprocessed_data \
  --dataset-format ljspeech \
  --sample-rate 22050 \
  --max-workers 45
```

Using `--language ja` enables pyopenjtalk-based phonemization via the Phonemizer registry, which handles Japanese accent and prosody.

For single-speaker datasets, add `--single-speaker`.

### License Notes

- **JVS corpus**: Free download is non-commercial only; commercial use requires separate license
- **CSS10 corpus**: Apache License 2.0, commercial use OK
- **piper-tts / pyopenjtalk**: MIT/BSD license

---

## Exporting a Model

When your model is finished training, export it to onnx with:

```sh
uv run python -m piper_train.export_onnx \
    /path/to/model.ckpt \
    /path/to/model.onnx

cp /path/to/training_dir/config.json \
   /path/to/model.onnx.json
```

### Export options

| Flag | Default | Description |
|------|---------|-------------|
| `--no-stochastic` | stochastic ON | Disable noise sampling, both `noise_scale` (prior) and `noise_w` (stochastic duration predictor): the same input always gives the same output (deterministic export, for debugging). Default is stochastic export (recommended). |
| `--no-fp16` | FP16 ON | Disable FP16 conversion. Default: FP16 enabled, reducing model size by ~50%. |
| `--unify-emb-lang` / `--no-unify-emb-lang` | auto | Unify emb_lang embeddings. Auto-enabled for single-speaker multilingual models (num_speakers <= 1 && num_languages > 1). |
| `--unify-emb-lang-source N` | 0 | Source language index for emb_lang unification. |
| `--simplify` | off | Apply ONNX model simplification after export. |
| `--debug` | off | Print DEBUG messages to the console. |
| EMA | always on | EMA weights are automatically applied when available (not a CLI flag). |

Example (default stochastic + FP16 export, recommended):

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
    /path/to/model.ckpt \
    /path/to/model.onnx
```

Example (deterministic, no FP16, for debugging):

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
    --no-stochastic --no-fp16 \
    /path/to/model.ckpt \
    /path/to/model.onnx
```

### PyTorch generator file (`export_generator` / `infer_generator`)

`python -m piper_train.export_generator CHECKPOINT.ckpt OUTPUT.pt` saves the
generator for PyTorch inference without ONNX: its state_dict, the arguments
that rebuild `SynthesizerTrn` and the checkpoint's `sample_rate` (tensors and
basic types only, read with `torch.load(weights_only=True)`). It reads the
checkpoint as `export_onnx` does (keys the model does not have are ignored,
the compatibility fixups are applied, a missing generator weight stops it, and
the PQMF bank of a `--pqmf-bank canonical` run is saved in the state_dict's
`dec.pqmf.*` buffers). Like `export_onnx`, it applies the checkpoint's EMA
weights (decoder and `spk_proj`) when the checkpoint has them; `--no-ema`
keeps the raw weights.

`python -m piper_train.infer_generator --model OUTPUT.pt --output-dir DIR`
reads JSONL lines on stdin (`phoneme_ids`, and for multi-speaker models an
optional `speaker_embedding` of 192 numbers) and writes `DIR/<line>.wav` at the
recorded sample rate (`--sample-rate` overrides it; a file written before the
sample rate was recorded falls back to 22050 Hz with a warning). A
multi-speaker generator is conditioned on a speaker embedding, not on a speaker
id, and the embedding is resolved as in `piper_train.infer_onnx`: the line's
`speaker_embedding`, else `--speaker-embedding FILE.npy`, else
`--speaker-audio WAV` (with `--speaker-encoder`, default `campplus.onnx` next
to the model), else `speaker_<id>.npy` for `--speaker-id` in `--dataset-dir`
and next to `--model`. Without any of them it uses a zero embedding and warns
(the audio is then poor). An embedding of another width stops with
`piper-plus: speaker_embedding: wrong-dim`. A single-speaker generator ignores
the speaker options with a warning.

A line's `language_id` and `prosody_features` are read by the same rules as
`piper_train.infer_onnx` (an integer >= 0; one `[a1, a2, a3]`, object or `null`
per phoneme id). A multilingual generator always gets a language id: absent or
`null` is language 0. An id outside the model's languages, or prosody features
of another length, stop before that line is synthesized with
`piper-plus: language_id: ...` / `piper-plus: prosody_features: ...`.

### TorchScript file (`export_torchscript`)

`python -m piper_train.export_torchscript CHECKPOINT.ckpt OUTPUT.ts` traces the
generator's `infer` with `torch.jit.trace`. It reads the checkpoint as
`export_onnx` does: keys the model does not have (e.g. another discriminator)
are ignored, every compatibility fixup is applied (`torch.compile`'s
`_orig_mod.`, the weight-norm key formats, the pre-FiLM decoder, HiFi-GAN
refused), a generator weight the checkpoint has no value for stops the export,
and the PQMF bank is the one `export_onnx` exports (a checkpoint of a
`--pqmf-bank canonical` run gets the canonical bank). Like `export_onnx`, it
applies the checkpoint's EMA weights (decoder and `spk_proj`) when the
checkpoint has them; `--no-ema` keeps the raw weights.

The traced model takes the inputs of the ONNX model of the same checkpoint, in
the same order: `input` (int64 `[1, phonemes]`), `input_lengths` (int64 `[1]`),
`scales` (float32 `[3]`: noise, length, noise width), then
`speaker_embedding` (float32 `[1, 192]`) for a multi-speaker model, `lid`
(int64 `[1]`) for a multilingual model and `prosody_features` (int64
`[1, phonemes, 3]`) for a prosody model. It returns `(output, durations)`. The
input names, the sample rate and the PQMF bank record are stored in the archive
as `piper_train.json` (`torch.jit.load(path, _extra_files={"piper_train.json": ""})`).
Before saving, the export runs the traced model and `infer` on inputs of
another length and speed and stops if they differ. A multi-speaker model
without `spk_proj` cannot be traced and stops with an error.

`python -m piper_train.infer_torchscript --model OUTPUT.ts --output-dir DIR`
reads JSONL lines on stdin and feeds the recorded inputs by the rules of
`infer_generator` above (`language_id`, `prosody_features`,
`speaker_embedding` of the line, the same speaker options), at the recorded
sample rate unless `--sample-rate` is given. A `.ts` written before the input
names were recorded is refused with the command that writes it again: its six
traced inputs (`sid`, `noise_scale`, `length_scale`, `noise_w`) went to the
wrong parameters of `infer` (the noise scale to the language id, the length
scale to the noise scale and the noise width to the length scale).

### Checking the PQMF bank (legacy or canonical)

The MB-iSTFT PQMF filter bank was fixed in 2026-08, but a checkpoint trained
before the fix restores its legacy coefficients, and fine-tuning from it and
exporting it keep them. Every published MB-iSTFT checkpoint and ONNX model is
legacy (issue #1444). Models saved before 2026-12-29 do not record the bank,
so read the coefficients (CPU only, read-only):

```sh
uv run python -m piper_train.tools.detect_pqmf_variant \
    /path/to/model.ckpt /path/to/model.onnx
```

It prints a JSON array with one `variant` per file: `legacy`, `canonical`,
`unknown` (PQMF-shaped tensors that match neither bank, or the
`model_g.dec.pqmf.*` and `pqmf.*` keys disagree; see `reasons`) or `absent`
(no PQMF, e.g. HiFi-GAN). The exit status is 0 when every file is
`legacy` / `canonical` / `absent`, 1 when any is `unknown` and 2 when a file
cannot be read (it gets an `error` entry instead of a `variant`). Checkpoints,
raw state dicts, `export_generator` / TorchScript files and ONNX models
(including FP16, `--simplify` and the streaming `decoder.onnx`) are accepted. A checkpoint that pickles objects other than tensors and paths
needs `--trust-checkpoint` (only for files you trust); so does an
`export_generator` file written before #1512, which pickles the whole module. The tool never replaces
a legacy bank: the decoder was trained against it, and swapping only the
synthesis filter makes the audio worse. The rules are in the `[pqmf_variant]`
table of `docs/spec/checkpoint-compat-contract.toml` (issue #1444).

Each result also has `recorded`: the bank record that checkpoints and ONNX
models saved since 2026-12-29 carry (`checkpoint["pqmf_bank"]`, ONNX metadata
`piper_plus.pqmf_bank`), or `null`. `"switched_from": "legacy"` marks a model
moved to the canonical bank with `--pqmf-bank canonical` (below);
`"switched_from": null` with `"bank": "canonical"` is one built on the
canonical bank from the start. A record that disagrees with the coefficients
makes the result `unknown`.

### Moving a legacy model to the canonical PQMF bank

By default every load keeps the checkpoint's bank (`--pqmf-bank checkpoint`).
`--pqmf-bank canonical` replaces it with the canonical bank after the load
(`--resume-from-multispeaker-checkpoint`, `--resume_from_single_speaker_checkpoint`
and `--resume_from_checkpoint` alike), logs a warning, and records the switch
in every checkpoint the run saves and in the ONNX that `export_onnx` writes from
them. The decoder was trained against the old bank, so a switched model is
only usable after its decoder is retrained against the new one.

To retrain only the decoder (everything else frozen: the posterior encoder
turns the dataset's audio into the decoder input, `spk_proj` / `emb_lang` give
the condition), use `train_decoder_only`. It reads the normal training dataset
(`dataset.jsonl` with cached audio, spectrograms and speaker embeddings),
starts from the checkpoint's EMA decoder and MPD, and trains the decoder with
the mel, MPD adversarial / feature-matching and sub-band STFT losses:

```sh
# canonical bank (the candidate) and the control (same training, legacy bank)
for bank in canonical checkpoint; do
  uv run python -m piper_train.tools.train_decoder_only train \
      --base-checkpoint /path/to/zs-v1/base.ckpt \
      --dataset-dir /path/to/dataset \
      --out runs/decoder-$bank-s0 \
      --pqmf-bank $bank --seed 0 \
      --steps 20000 --batch-size 16 --bf16
done

# a Lightning checkpoint with the run's decoder, then the usual export
uv run python -m piper_train.tools.train_decoder_only export-checkpoint \
    --base-checkpoint /path/to/zs-v1/base.ckpt \
    --run runs/decoder-canonical-s0/last.pt \
    --out decoder-canonical-s0.ckpt
CUDA_VISIBLE_DEVICES="" uv run python -m piper_train.export_onnx \
    decoder-canonical-s0.ckpt decoder-canonical-s0.onnx
uv run python -m piper_train.tools.detect_pqmf_variant decoder-canonical-s0.onnx
```

The tool reads no speaker IDs and no phoneme IDs: a multi-speaker base (such as
`zs-v1`) is conditioned on each utterance's CAM++ embedding through `spk_proj`,
as it was trained and as it synthesizes, so a dataset preprocessed with
`--single-speaker` works as is, and its `num_symbols` does not have to match
the base (no `prepare_single_speaker_finetune.py` step; that script also drops
`speaker_embedding_path`). The embeddings are required: add them with
`python -m piper_train.extract_speaker_embedding --encoder campplus.onnx
--dataset-dir /path/to/dataset --per-utterance`, otherwise `train` stops before
the first step. A single-speaker base takes its condition from `emb_lang` alone
and needs no embeddings.

`train` resumes from `<out>/last.pt` when it exists (the same base checkpoint
and settings are required) and writes `log.jsonl`, `run.json`, `last.pt` every
`--save-every` steps and `stepNNNNNNN.pt` every `--keep-every` steps.
`--pqmf-bank` has no default here: `checkpoint` is the control run that keeps
the legacy bank. The exported checkpoint keeps everything outside the decoder
and the MPD from the base checkpoint, stores the live decoder in the state
dict and its EMA in `ema_generator_state`, and records where the decoder came
from under `decoder_only`.

`train --band-split-mrd` also trains against the band-split MRD of full
training ([Band-split MRD](#band-split-mrd-帯域分割の識別器), Issue #1446): its
adversarial and feature-matching losses, times `--c-band-split-mrd` (default
1.0, finite and >= 0), join the decoder loss, and it trains with the MPD in the
discriminator optimizer (clipped together). It continues from the base
checkpoint's `model_d_bmrd.*` when the base was trained with it, and starts
fresh (seeded with `--seed`, without moving the random stream the run uses for
its batches) otherwise; the log says which, and `run.json` records it under
`band_split_mrd`. A resume needs the same setting (on/off and the
coefficient). It is off by default, and a run without it writes the same run
files, exported checkpoint and ONNX as before. It is training-only:
`export-checkpoint` keeps the base's `model_d_bmrd.*` as they were (none when
the base had none) and the ONNX does not change.

```sh
uv run python -m piper_train.tools.train_decoder_only train \
    --base-checkpoint /path/to/zs-v1/base.ckpt \
    --dataset-dir /path/to/dataset \
    --out runs/adapt-mrd \
    --pqmf-bank checkpoint --band-split-mrd \
    --steps 2000 --batch-size 4 --seed 0
```

Measured on CPU (Issue #1443): adapting `zs-v1` (it has no `model_d_bmrd`, so
the MRD starts fresh) to 60 s of each of three voices for 2,000 steps (batch 4,
seed 0, coefficient 1.0), the MRD did not undo the rise of the deviation above
2.8 kHz that the adaptation causes (-0.19 to +0.10 dB against the same run
without it, within the spread of synthesis seeds), its CAM++ normalized
transfer was 0.02-0.05 lower on all three voices, and a step took about 1.5x as
long.

### ONNX Model Optimization (New Feature)

Piper now includes built-in support for [onnx-simplifier](https://github.com/tsukumijima/onnx-simplifier-prebuilt) to optimize exported models:

```sh
# Export and simplify in one step
uv run python -m piper_train.export_onnx \
    /path/to/model.ckpt \
    /path/to/model.onnx \
    --simplify

# Simplify an existing ONNX model
uv run python -m piper_train.export_onnx \
    --simplify-only /path/to/existing_model.onnx

# For streaming models
uv run python -m piper_train.export_onnx_streaming \
    /path/to/model.ckpt \
    /path/to/output_dir/ \
    --simplify
```

The simplification process:

- Reduces model size through constant folding
- May reduce the exported graph size or runtime cost; measure the result for the
  target model and ONNX Runtime provider before making a performance claim.
- Validates the simplified model automatically, running both graphs on the
  export's sample input (zero noise scales; `--simplify-only` builds one from
  the graph's declared inputs)
- Stops with a non-zero exit status when simplification fails or
  onnxsim-prebuilt is not installed (the export itself is already written)
- Is skipped for prosody models (`prosody_dim > 0`) to preserve numerical
  accuracy

Note: `onnxsim-prebuilt` is included by the workspace training dependencies;
run `uv sync` from the repository root before using this feature.

#### Streaming export (encoder / decoder pair)

`export_onnx_streaming` writes `encoder.onnx` and `decoder.onnx` to the output
directory. The encoder takes `input`, `input_lengths` and `scales`, plus the
same optional inputs as `export_onnx` (same names, shapes and dtypes):
`speaker_embedding` (float32 `[batch, 192]`, multi-speaker models), `lid`
(int64 `[batch]`, multilingual models) and `prosody_features` (int64
`[batch, phonemes, 3]`, A1/A2/A3, models with `prosody_dim > 0`; pass zeros
when there is no prosody; languages outside the model's prosody languages are
zeroed in the graph). It outputs `z`, `y_mask` and, when the model has speaker
or language conditioning, `g`. The decoder takes `z`, `y_mask` (and `g`) and
outputs `output` (`[batch, 1, samples]`). Like `export_onnx`, it applies the
checkpoint's EMA weights and unifies `emb_lang` for single-speaker multilingual
models (`--unify-emb-lang` / `--no-unify-emb-lang` / `--unify-emb-lang-source`);
it does not convert to FP16. It also loads the checkpoint, validates the
graphs (`onnx.checker`, shape inference, an ONNX Runtime run) and handles
`--no-stochastic` and `--simplify` as `export_onnx` does: keys the model does
not have are ignored, a generator weight missing from the checkpoint stops the
export, `--no-stochastic` removes the noise of both `noise_scale` and
`noise_w`, and `--simplify` simplifies both graphs (not the encoder of a
prosody model) and exits non-zero when it fails.

The piper-plus runtimes do not load this pair; they load the single model from
`export_onnx`. `python -m piper_train.infer_onnx_streaming --encoder ... --decoder ...`
reads it: JSONL lines on stdin with the fields of `piper_train.infer_onnx`
(`phoneme_ids`, `language_id`, `prosody_features`, `speaker_embedding`; a
missing `speaker_embedding` is fed as zeros of the encoder's width, and
`speaker_id` / `language_id` must be JSON integers >= 0 or the line stops
with one `piper-plus: <key>: wrong-dtype|out-of-range` line), raw int16 PCM
on stdout, decoded in
chunks of `--chunk-size` frames. Samples are written with one fixed scale
(`clip(audio * 32767)`), not peak-normalised like `infer_onnx` and the
runtimes, which normalise each inference to its own peak: that needs the whole
utterance before the first sample can be written. All chunks therefore keep
the level of the utterance decoded at once, and the output is quieter than
the peak-normalised `infer_onnx` output by the utterance's peak.

If the export is successful, you can now use your voice with Piper:

```sh
echo 'This is a test.' | \
  piper-plus -m /path/to/model.onnx --output_file test.wav
```

### CLI Options Reference

Summary of key CLI options for `piper_train`:

| Option | Default | Description |
|--------|---------|-------------|
| `--freeze-dp` / `--no-freeze-dp` | off (auto-enabled with `--resume-from-multispeaker-checkpoint`; the resumed run's value with `--resume_from_checkpoint`) | Freeze Duration Predictor parameters to prevent catastrophic forgetting during fine-tuning. The prosody projection (`prosody_proj`) is kept fixed too: it stays in the optimizer (so existing fine-tune checkpoints resume with their optimizer state) but gets no gradient. Automatically enabled when using `--resume-from-multispeaker-checkpoint`; `--no-freeze-dp` trains the DP there too (for a voice used in the data's language only, Issue #1447). A flag that contradicts the run resumed with `--resume_from_checkpoint` is refused while its checkpoint holds an optimizer state. |
| `--resume-from-multispeaker-checkpoint <path>` | - | Transfer learning from a multi-speaker model to single-speaker. Automatically removes `emb_g`, corrects `emb_lang`, and enables `--freeze-dp` (unless `--no-freeze-dp`). |
| `--init-from-checkpoint <path>` | - | Start a new run from a checkpoint's weights (generator, discriminators, DINO teacher/center) and its EMA state: epoch 0, new optimizer, every key and shape must match. Not combinable with the resume options. See [Continuing a published base](#continuing-a-published-base---init-from-checkpoint). |
| `--init-allow-missing` / `--init-allow-unexpected PATTERN [...]` | - | With `--init-from-checkpoint`: model keys that may be missing from the checkpoint / checkpoint keys the model does not have (glob or module prefix). |
| `--init-reset-ema` | off (the checkpoint's EMA state is loaded) | With `--init-from-checkpoint`: do not load the checkpoint's EMA state; the EMA starts from the loaded weights (`num_updates` 0). Not combinable with `--no-ema`. |
| `--train-only PATTERN [...]` | off (train everything) | Train only the matching generator parameters; the rest of the generator is frozen. The discriminators are not restricted. |
| `--train-embedding-rows NAME=ROWS` / `--train-phoneme-rows SYMBOL [...]` | off | Train only the chosen rows of an embedding (by row id, or by phoneme symbol for `model_g.enc_p.emb.weight`). Other rows get a zero gradient and no weight decay, so they stay bit-identical. |
| `--language-balanced-sampling` | auto (enabled when speaker ratio >= 3:1) | Force language-balanced batch sampling. Ensures equal representation across language groups. Automatically enabled when speaker count ratio between languages exceeds 3:1. |
| `--no-wavlm` | WavLM ON | Disable WavLM discriminator. T4 (VRAM 16GB) で推奨 (~1-2GB 節約)、 Ada 6000 / RTX 5090 (32-48GB) では WavLM 有効が canonical。 |
| `--audio-log-epochs N` | 1 | Interval (in epochs) for logging audio samples to WandB. Set to 0 to disable. For DDP, `5` is recommended. For fine-tuning, match `--val-every-n-epochs`. |
| `--no-fp16` | FP16 ON (export only) | Disable FP16 conversion during ONNX export. Default exports FP16 models (~50% size reduction). |
| `--prosody-dim N` | 16 | Dimension for A1/A2/A3 prosody features fed to Duration Predictor. Set to 0 to disable. |
| `--ema-decay` | 0.9995 | EMA decay rate for decoder weights. |
| `--max-phoneme-ids N` | no limit | Drop utterances with more than N phoneme IDs. Recommended: 400. |
| `--max-spec-length N` | no limit | Drop utterances whose spectrogram cache has more than N frames (22050 Hz, hop 256: 700 frames ≈ 8.1 s). Must be positive. The excluded count is logged. Before #1040 this option was accepted but not applied. |
| `--samples-per-speaker N` | - | Activate `SpeakerBalancedBatchSampler` with N samples per speaker per batch. |
| `--c-wavlm` | 0.5 | WavLM discriminator loss weight. Reduce if audio clipping occurs. |
| `--band-split-mrd` | off | Add the band-split multi-resolution spectrogram discriminator (Issue #1446). Training only; the exported ONNX is unchanged. Stays on when `--resume_from_checkpoint` resumes a run trained with it. See [Band-split MRD](#band-split-mrd-帯域分割の識別器). |
| `--c-band-split-mrd` | 1.0 (or the resumed run's value) | Weight of the band-split MRD losses (G: adversarial + feature matching, D: discriminator loss). Finite and >= 0. No effect without `--band-split-mrd`. |
| `--num-test-examples N` | 2 | Number of test audio examples to generate during validation. |
| `--c-sub-stft` | `1.0` | Weight for sub-band STFT loss (MB-iSTFT decoder). |
| `--aux-f0` / `--aux-vuv` / `--aux-energy` | off | Training-only F0 / voicing / energy heads on the expanded prior; F0 and V/UV need `preprocess --extract-f0`. Not exported. See [Auxiliary prosody heads](#auxiliary-prosody-heads---aux-f0----aux-vuv----aux-energy). |
| `--c-aux-f0` / `--c-aux-vuv` / `--c-aux-energy` | `1.0` | Weights of the auxiliary head losses. |

The sub-band STFT loss resolutions are not CLI options. They are `VitsModel`
hyperparameters in `src/python/piper_train/vits/lightning.py`:
`sub_stft_fft_sizes=(171, 384, 683)`, `sub_stft_hop_sizes=(10, 30, 60)`, and
`sub_stft_win_sizes=(60, 150, 300)` (3 resolutions).

### DataLoader ワーカー数 (`--num-workers`)

`DataLoader` が使用するワーカー数はデフォルトで `2` に設定されています。
必要に応じて学習コマンドに `--num-workers <N>` を追加することで変更できます。

```sh
uv run python -m piper_train \
  --dataset-dir /path/to/training_dir/ \
  --accelerator 'gpu' \
  --devices 1 \
  --batch-size 32 \
  --num-workers 48   # 例: 48 スレッドを使用
```

ワーカー数を増やしすぎると、ディスク I/O や CPU ボトルネックによって逆に遅くなることがあります。マシンのコア数や負荷を確認しながら調整してください。

### Validation制御

Validation頻度とバッチ数を制御することで学習スループットを向上できます。

| 引数 | デフォルト | 説明 |
|------|-----------|------|
| `--val-every-n-epochs N` | 5 | N エポックごとにValidationを実行 |
| `--limit-val-batches N` | 50 | Validation時の最大バッチ数 |

```sh
# 10エポックごとにValidation
python3 -m piper_train \
  --dataset-dir /path/to/training_dir/ \
  --val-every-n-epochs 10 \
  --limit-val-batches 20       # Validationを20バッチに制限
```

### チェックポイント保存個数 (`--save-top-k`)

PyTorch Lightning の `ModelCheckpoint` コールバックはデフォルトで **検証損失が最も良かったチェックポイント 1 個のみ** を保持します。

`piper_train` ではコマンドライン引数 `--save-top-k`（デフォルト **-1**）を追加しており、
この値を変更することで保存しておきたいチェックポイントの個数を簡単に調整できます。

- `--save-top-k -1` : 評価指標に関わらず、保存タイミングが来たすべてのチェックポイントを残す
- `--save-top-k 3` : 評価指標が良い上位 3 個のチェックポイントのみを保持（それ以外は自動削除）
- `--save-top-k 1` : 従来どおり最良 1 個のみを保持

例）10 エポックごとにチェックポイントを**すべて**残す場合:

```sh
uv run python -m piper_train \
  --dataset-dir /path/to/training_dir/ \
  --accelerator 'gpu' \
  --devices 1 \
  --batch-size 32 \
  --checkpoint-epochs 10 \
  --save-top-k -1 \
  --max_epochs 10000
```

学習結果を長期的に比較したい場合や、後から特定エポックに戻って再開したい場合に便利です。
