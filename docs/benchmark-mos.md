# MOS Benchmark

## Overview

`tools/benchmark/` contains tooling for running **MOS (Mean Opinion Score)**
listening evaluations of piper-plus models against external TTS systems. The
pipeline has three stages:

1. **Generate audio samples** from each model x language x test sentence
   combination, recording RTF (Real-Time Factor) per utterance.
2. **Compute objective audio metrics** (RMS dB, peak dB, silence ratio,
   sample-rate sanity check) and, optionally, **UTMOS** automatic quality
   scores.
3. **Generate a self-contained HTML survey** that human evaluators can open
   directly in a browser to give 1-5 ratings, with results exportable as
   CSV / JSON.

MOS itself is collected from human evaluators via the HTML survey; the
objective metrics are sanity checks, not a substitute for MOS.

## Audio MOS Proxy CI

`Audio MOS Proxy` runs inexpensive contract tests on pull requests and pushes.
A real report is started with `workflow_dispatch` because it downloads a fixed
voice and Whisper model and performs CPU inference. The manual run checks out
the trusted baseline (default `dev`) and the candidate ref on the same Ubuntu
runner, then invokes the candidate evaluator with the baseline and candidate
runtimes separately. It compares fresh same-run metrics instead of using the
empty local fixture as a release baseline.

The manual report uses the pinned `tsukuyomi-zs-v1` model at revision
`93c1fb6d67c29accc9ddf52326bb4582b1b52a3d`. The ONNX and config SHA-256 values
come from [`docs/spec/model-sha256-manifest.toml`](spec/model-sha256-manifest.toml).
It builds `whisper.cpp` at commit
`96ec4d9823e9d0211944172da35f9f29134af990` and verifies the pinned
`ggml-base-q5_1.bin` at revision
`f281eb45af861ab5e5297d23694b7d46e090c02c` before transcription. The generated voice is the
unofficial Tsukuyomi-chan model. Audio use requires the credit
`Piper Plus:つくよみちゃん` and the [model terms](https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan).

The job uploads metrics JSON, Bencher-compatible JSON, Markdown, and provenance
only. Generated WAV directories remain on the runner and are not published as
workflow artifacts. Runtime failures fail the manual job. Metric regressions
are included in the report for review and do not turn the informational report
into an automatic release gate.

The recognizer error rate is scored per language: Japanese, Chinese and Korean
use the character error rate (`asr.cer`, spaces and punctuation removed) and
the space-delimited languages (English, Spanish, French, Portuguese, Swedish)
use the word error rate (`metrics.wer`). For the error-rate unit and the
language passed to whisper.cpp, a region tag such as `zh-CN` uses its base
language (`zh`); manifest language selection still matches the code exactly.
A manifest text that is empty after normalization is rejected
instead of being scored against a denominator of one.

`diff` never counts a missing value as a pass. A value the baseline measured
and the candidate did not (a failed recognition, unreadable audio), and every
baseline sample absent from the candidate, is reported as `missing` and counted
as a regression. Every metric is compared even when the candidate row has no
`quality` block, and a NaN, infinite or boolean value counts as missing. The
summary line gives the number of missing values and lists the absent samples.
A stub baseline is treated like an empty one (the first-measurement path). `diff` refuses to compare runs whose synthesis metadata
names a different model SHA-256, config SHA-256, manifest SHA-256 or
deterministic inference settings, and refuses a sample whose error rate changed
unit between the two runs (for example a Chinese WER from an older evaluator
against a Chinese CER); recompute both sides with the same evaluator.
`synthesize-stubs` writes `null` for every metric (and `"stub": true`), so a
stub is never read as a perfect score.

To start the real report from the command line, use the candidate branch as the
workflow ref and provide the trusted baseline explicitly:

```bash
gh workflow run audio-mos-proxy.yml \
  --ref dev \
  -f candidate_ref=dev \
  -f baseline_ref=dev
```

For a candidate branch, replace both `--ref` and `candidate_ref` with its
durable branch or tag name.

The workflow records both resolved Git commits in its provenance artifact, so a
later report can be reproduced even when either branch has moved.

The evaluator commands used by the manual job can also be run locally after
placing the pinned model, config, Whisper CLI, and Whisper model in the paths
shown below:

```bash
export PIPER_PLUS_DISABLE_CACHE=1
export BASELINE_SHA="$(git -C baseline rev-parse HEAD)"
export CANDIDATE_SHA="$(git rev-parse HEAD)"

PYTHONPATH="$PWD/baseline/src/python_run" python scripts/audio_quality_metrics.py synthesize \
  --manifest tests/fixtures/audio-corpus/manifest.json \
  --model /tmp/piper-plus-audio-mos-model/tsukuyomi.onnx \
  --config /tmp/piper-plus-audio-mos-model/tsukuyomi.onnx.json \
  --output-dir /tmp/audio-mos-baseline --runtime-revision "$BASELINE_SHA" --languages ja,en

PYTHONPATH="$PWD/src/python_run" python scripts/audio_quality_metrics.py synthesize \
  --manifest tests/fixtures/audio-corpus/manifest.json \
  --model /tmp/piper-plus-audio-mos-model/tsukuyomi.onnx \
  --config /tmp/piper-plus-audio-mos-model/tsukuyomi.onnx.json \
  --output-dir /tmp/audio-mos-candidate --runtime-revision "$CANDIDATE_SHA" --languages ja,en

python scripts/audio_quality_metrics.py compute \
  --manifest tests/fixtures/audio-corpus/manifest.json \
  --synthesized /tmp/audio-mos-baseline \
  --output /tmp/audio-mos-baseline.json \
  --runtime-revision "$BASELINE_SHA" \
  --whisper-cli /tmp/whisper-build/bin/whisper-cli \
  --whisper-model /tmp/whisper-base-q5_1.bin \
  --whisper-revision 96ec4d9823e9d0211944172da35f9f29134af990 \
  --languages ja,en --bencher-json /tmp/audio-mos-baseline-bencher.json

python scripts/audio_quality_metrics.py compute \
  --manifest tests/fixtures/audio-corpus/manifest.json \
  --synthesized /tmp/audio-mos-candidate \
  --output /tmp/audio-mos-candidate.json \
  --runtime-revision "$CANDIDATE_SHA" \
  --whisper-cli /tmp/whisper-build/bin/whisper-cli \
  --whisper-model /tmp/whisper-base-q5_1.bin \
  --whisper-revision 96ec4d9823e9d0211944172da35f9f29134af990 \
  --languages ja,en --bencher-json /tmp/audio-mos-candidate-bencher.json

python scripts/audio_quality_metrics.py diff \
  --metrics /tmp/audio-mos-candidate.json \
  --baseline /tmp/audio-mos-baseline.json \
  --output /tmp/audio-mos-diff.md
```

## Components

### `generate_samples.py`

Reads a `models.yaml` definition file and synthesises one WAV per
`{model, language, sentence}` triple under
`{samples_dir}/{model_name}/{lang}/{text_id}.wav`.

- Supports two model types:
  - `piper-plus`: in-process ONNX inference. When `piper_train.ort_utils` is
    importable, the generator calls `create_session_with_cache` and the
    standard warmup; standalone benchmark installs fall back to a default
    `onnxruntime.InferenceSession`. The fallback is intentional, so a run
    must not be described as using the training cache unless the optional
    import was available.
  - `external`: arbitrary TTS systems invoked as a subprocess via a
    `command` template (e.g. `edge-tts --voice {voice} --text '{text}'
    --write-media {output}`, `gtts-cli '{text}' -l {lang} -o {output}`).
- `${MODELS_DIR}` and other `${VAR}` references in `path` / `config` /
  `command` are expanded from `os.environ` at load time so the same config
  file works on different hosts.
- Records wall-clock inference seconds and audio duration to derive RTF, and
  writes the aggregated `generation_results.json` next to the samples.

### `compute_metrics.py`

Walks `{samples_dir}/{model}/{lang}/*.wav` and emits a `metrics.json` with:

- `duration_sec` — derived from WAV header.
- `file_size_bytes`.
- `sample_rate`, `sample_rate_ok` — flags WAVs whose rate differs from the
  expected `22050 Hz`.
- `rms_db` — `20 * log10(RMS)` of the int16-decoded float32 audio.
- `peak_db` — `20 * log10(max(|x|))`.
- `silence_ratio` — fraction of 10 ms frames whose RMS falls below `-40 dB`.
- A zero-length clip gets `null` for `rms_db` / `peak_db` (and a clip shorter
  than one 10 ms frame for `silence_ratio`); the aggregate then reports
  `<metric>_missing`.
- `rtf` — pulled from `generation_results.json` if present. A sample with no
  measured RTF (absent from the file, `null`, or a legacy `-1` / `0` sentinel)
  gets `"rtf": null`; it is left out of the aggregate, which reports the number
  of values used (`rtf_n`) and missing (`rtf_missing`). `generate_samples.py`
  writes `null` instead of `0.0` for a clip with no duration.
- `utmos` (optional, `--utmos`) — UTMOS automatic naturalness score from
  `tarepan/SpeechMOS:v1.2.0 / utmos22_strong` via `torch.hub`. Audio is
  read with `soundfile`, reduced to its first channel, and resampled to 16 kHz
  with `soxr`; requires `torch`, `soundfile`, and `soxr`. A file whose scoring
  failed gets `"utmos": null` and is counted in `utmos_missing` instead of the
  mean; the command fails when every UTMOS file fails.

A per-`(model, language)` aggregate (`n_samples`, and mean / std / min / max
of the measured values) is emitted alongside the per-file rows.

### `generate_mos_survey.py`

Produces a single-file `survey.html` containing all audio embedded as
`data:audio/wav;base64,...` URIs, so it can be opened offline without any
CDN, server, or network access.

- `--randomize` shuffles the sample order (use `--seed` for reproducible
  shuffles).
- Default mode is **blind** (model and language hidden); pass `--no-blind`
  to reveal them in the rendered card.
- Per-sample rating widget: 1 (Bad) / 2 (Poor) / 3 (Fair) / 4 (Good) /
  5 (Excellent), plus an optional free-text comment.
- "Download Results" buttons emit either CSV
  (`evaluator_id, sample_id, display_id, model, language, text_id, text,
  rating, comment`) or JSON, with the evaluator's chosen ID baked into the
  filename.

## Model scope

The checked-in `models.yaml` fixtures are legacy reproducibility targets. The
`piper-plus-6lang-base` entry points at the 75-epoch, 571-speaker ONNX model
and the Tsukuyomi entry points at its legacy fixed voice/config. They preserve
the current benchmark's `input`, `input_lengths`, `scales`, and optional
`sid`/`lid`/`prosody_features` feed contract.

The public `ayousanz/piper-plus-base/releases/zs-v1/base.onnx` is a different
experimental conditioning contract: it requires a 192-dimensional CAM++
speaker embedding and the companion `campplus.onnx` plus reference-audio
embedding extraction. The current generator does not extract or feed
`speaker_embedding`, so `base.onnx` is not a drop-in benchmark target and must
not be substituted into the legacy entry. If a fixed `releases/zs-v1/tsukuyomi.onnx`
voice is benchmarked separately, add an explicit model entry, inspect its
declared ONNX inputs, and record the exact config and revision.

The objective outputs remain RMS, peak, silence ratio, sample-rate sanity,
and RTF, with optional UTMOS. They are useful machine metrics; human MOS
still comes only from the listening survey.

## Usage

The default fixtures cover **6 languages x 10 sentences each** under
`tools/benchmark/texts/{ja,en,zh,es,fr,pt}.txt`.

### 1. Configure `models.yaml`

```yaml
models:
  - name: piper-plus-6lang-base
    path: "${MODELS_DIR}/multilingual-6lang-75epoch.onnx"
    config: "${MODELS_DIR}/config.json"
    type: piper-plus
    description: "legacy 6-language base model (75 epoch, 571 speakers)"
    speaker_ids:
      ja: 0
      en: 20
      zh: 20
      es: 20
      fr: 20
      pt: 20

  - name: edge-tts
    type: external
    command: "edge-tts --voice {voice} --text '{text}' --write-media {output}"
    voices:
      ja: "ja-JP-NanamiNeural"
      en: "en-US-JennyNeural"
      zh: "zh-CN-XiaoxiaoNeural"
      es: "es-ES-ElviraNeural"
      fr: "fr-FR-DeniseNeural"
      pt: "pt-BR-FranciscaNeural"
```

### 2. Generate samples

```bash
export MODELS_DIR=/data/piper/output-multilingual-6lang
uv run python tools/benchmark/generate_samples.py \
    --models-config tools/benchmark/models.yaml \
    --texts-dir tools/benchmark/texts/ \
    --output-dir /tmp/mos_samples/ \
    --languages ja,en,zh,es,fr,pt \
    --speaker-ids "0,20"
```

### 3. Compute objective metrics

```bash
uv run python tools/benchmark/compute_metrics.py \
    --samples-dir /tmp/mos_samples/ \
    --output metrics.json

# Optional: UTMOS automatic naturalness score
uv run python tools/benchmark/compute_metrics.py \
    --samples-dir /tmp/mos_samples/ \
    --output metrics.json \
    --utmos
```

### 4. Generate the listening survey

```bash
uv run python tools/benchmark/generate_mos_survey.py \
    --samples-dir /tmp/mos_samples/ \
    --output survey.html \
    --evaluators 20 \
    --randomize
```

Open `survey.html` in any modern browser, rate each clip 1-5, then click
"Download Results (CSV)" to save the evaluator's responses.

### Example HTML output structure

```text
<!DOCTYPE html>
<html>
  <head> ... inline <style> ... </head>
  <body>
    <div class="evaluator-section">Evaluator ID: [____]</div>
    <div class="sample-card" id="card-1">
      <h3>Sample 1</h3>                       <!-- model/lang hidden when blind -->
      <p class="sample-text">こんにちは、...</p>
      <audio controls preload="none">
        <source src="data:audio/wav;base64,UklGR..." type="audio/wav">
      </audio>
      <div class="rating-group"> 1 / 2 / 3 / 4 / 5 </div>
      <textarea class="comment-box"></textarea>
    </div>
    ...
    <button onclick="validateAndDownload()">Download Results (CSV)</button>
  </body>
</html>
```

## Known Limitations

- **No PESQ implementation.** Despite earlier docs referring to "PESQ/STOI",
  the current `compute_metrics.py` does not implement PESQ. Adding it is
  tracked as future work.
- **No STOI implementation.** STOI is similarly not wired up; only the basic
  level / silence / sample-rate checks plus optional UTMOS are produced.
- **UTMOS is optional and not a substitute for MOS.** UTMOS requires `torch`,
  `soundfile`, and `soxr`, downloads a model on first use, and is a learned proxy
  for naturalness — it should be reported alongside, not in place of, human
  MOS scores.
- **External TTS systems must be installed separately.** The `external`
  model type assumes binaries like `edge-tts` or `gtts-cli` are available on
  `$PATH`; this tooling does not vendor them.
- **Sample rate is hard-coded to 22050 Hz.** Files at other rates are still
  measured but flagged via `sample_rate_ok = false`.

## Related

- [`CONTRIBUTING_MODELS.md`](../CONTRIBUTING_MODELS.md) — guide for
  contributing new models that may then be benchmarked here.
- `tools/benchmark/test_benchmark.py` — pytest suite that exercises the
  three scripts with mock WAVs (no real TTS models required); run via
  `uv run python -m pytest tools/benchmark/test_benchmark.py -v`.
- `tools/benchmark/models.yaml` — current list of evaluation targets.
- `tools/benchmark/texts/{ja,en,zh,es,fr,pt}.txt` — 10-sentence fixtures
  per language (60 sentences total).
