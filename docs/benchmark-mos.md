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

## Per-language evaluation (#1441)

### Manifest schema v2

`tests/fixtures/audio-corpus/manifest.json` is schema v2. Every language in
`languages` (ja, en, zh, es, fr, pt) has at least one sample of every
`required_categories` entry: `short`, `long`, `question`, `number`,
`proper_noun` and `mixed` (code-switching). `ssml` and `pua` are
`optional_categories` kept for EOS trim, SSML break and PUA regressions. The
schema v1 sample IDs are unchanged, so metrics of older runs still line up by
ID. Every sample states three fields explicitly, with `null` or `unchecked`
when the value is not known:

| Field | Values | Used for |
|---|---|---|
| `training_overlap` | `none` / `present` / `unchecked` | whether the text is in the training data. Every checked-in sample is `unchecked`: the training transcripts are not available to CI |
| `expected_phonemes` | `null`, a list of phoneme strings, or a space-separated string | PER. Only a reviewed reading belongs here. The checked-in corpus has none yet |
| `reference_audio` | `null` or `{"path": <relative to the manifest>, "sha256", "speaker"}` | reference-based metrics. `compute --reference-dir DIR` uses `DIR/<id>.wav` first |

A v1 manifest still loads: its samples get `unchecked` / `null` for the three
fields. The reason is that the metrics JSON and the older evaluator only key on
sample IDs, and a v1 copy outside this repository keeps working. A v1 manifest
cannot pass the coverage check, because it declares no required categories. An
unknown `schema_version` is rejected. To check a manifest (schema, the enum
values, declared categories and languages, and the language x category
coverage):

```bash
python scripts/audio_quality_metrics.py check-manifest \
  --manifest tests/fixtures/audio-corpus/manifest.json
```

### Metrics

`compute` writes a `signal` block for every sample, next to `quality` and
`asr`. `signal.metrics` always has every key. A value that could not be
measured is `null`, and `signal.na_reasons` gives the reason. It is never 0.

| Metric | Needs | Method |
|---|---|---|
| `per` | `expected_phonemes` and the front-end phonemes that `synthesize` records per sample | Levenshtein distance over phoneme tokens divided by the reference length. `per_source` is `synthesis_frontend_phonemes`: this is a front-end (G2P) PER, not a phoneme recognizer |
| `speech_span_sec`, `leading_silence_sec`, `trailing_silence_sec`, `pause_count`, `pause_total_sec`, `pause_max_sec` | audio | 10 ms frames, -40 dBFS threshold. An internal silence of at least 150 ms counts as a pause |
| `f0_mean_hz`, `f0_std_hz`, `f0_median_hz`, `voiced_ratio` | audio | normalized autocorrelation, 60-500 Hz, 40 ms frames, 10 ms hop |
| `f0_rmse_cents`, `vuv_error_rate`, `high_band_lsd_db` | a reference recording at the same sample rate | the frames are aligned first. The method goes in `signal.alignment`: `dtw` on log-magnitude spectra (euclidean distance, symmetric steps), or `linear` with `dtw_skipped_reason` when the DTW matrix would exceed 2,250,000 cells. The high band is 4 kHz and up, over reference frames above the silence threshold |
| `speaker_similarity` | `--speaker-embeddings FILE` (`{"embeddings": {id: {"reference": [...], "synthesized": [...]}}}`) | cosine similarity. The evaluator does not run a speaker encoder |

The fixed analysis settings are recorded in `provenance.signal_config`. The
signal metrics need numpy (already a runtime dependency, no new package).
Without numpy every signal value is `null` with the reason `numpy_unavailable`.
PER is pure Python and is still computed.

A `null` is counted as one of two kinds. Neither kind is averaged or turned
into 0:

- not applicable: the input the metric needs does not exist by design
  (`no_reference_audio`, `no_expected_phonemes`, `no_speaker_embedding`,
  `synthesis_mode_not_applicable`, or a mode N/A reason).
- missing: everything else, such as `missing_audio`, `audio_error`,
  `no_hypothesis_phonemes`, `reference_audio_unreadable`,
  `no_voiced_frames` or `numpy_unavailable`.

### Synthesis modes

`synthesize --mode` takes `inference` (the default), `posterior_reconstruction`
or `mas_aligned_prior`. The last two need a training checkpoint
(`--checkpoint`) and a recording of the text. Until they are implemented they
write a per-sample N/A to `synthesis.json` and do not load a voice. The reason
is `requires_training_checkpoint`, `requires_reference_recording` or
`not_implemented`. `compute` turns those samples into rows with `mode_status`
and the status `not_applicable`, and does not treat them as audio failures.
`diff` and `language-report` refuse to compare runs of different modes. A
`synthesis.json` written before the mode existed counts as `inference`.

### Per-language JSON and comparison table

```bash
python scripts/audio_quality_metrics.py language-report \
  --metrics /tmp/audio-mos-candidate.json \
  --baseline /tmp/audio-mos-baseline.json \
  --output-json /tmp/audio-mos-language-report.json \
  --output-md /tmp/audio-mos-language-report.md
```

The JSON (`kind: audio_language_report`) has, for every language and metric,
`n`, `missing`, `not_applicable`, `mean`, `min` and `max`, and the missing
reasons. A language reports only the error-rate unit it uses (CER for ja, zh
and ko, WER for the others). With `--baseline` it also has these fields:

- `comparison.languages.<lang>.<metric>`: the baseline and candidate means,
  `delta`, the threshold and `missing_increase`, the number of values the
  baseline measured and the candidate did not, or samples that are gone. A
  metric is `regressed` when the change passes the threshold or any value went
  missing. `regressed_languages` therefore names a language that got worse on
  its own even when the mean over all languages did not move.
  `missing_languages` and `missing_samples` list what disappeared.
- `input_mismatch`: a different manifest SHA-256, synthesis model, config,
  manifest, inference settings or mode, `signal_config`, or whisper.cpp model
  or revision. Also a candidate sample the baseline does not have
  (`sample_set`), a sample whose language changed, or a sample whose
  error-rate unit changed. A mismatch makes the command exit with 2, after it
  writes the report. `--allow-input-mismatch` reports the mismatch without
  failing.

The default thresholds, in the bad direction, are CER, WER and PER +0.05,
`f0_rmse_cents` +50, `vuv_error_rate` +0.05, `high_band_lsd_db` +1.0,
`speaker_similarity` -0.05, `silence_ratio` +0.05, `pcm_saturation_fraction`
+0.001, `pause_total_sec` +0.25 s, and `duration_sec` ±15 % relative.
`--threshold METRIC=VALUE` overrides one of them. `--fail-on-regression` exits
with 1 when a language regressed. The JSON records `argv` and the SHA-256 of
both inputs, with sorted keys and no timestamps, so the same inputs give the
same file. The manual Audio MOS Proxy run writes and uploads this report.

### Comparing two models under the same conditions (#1450)

`diff` and `language-report` normally compare two runtime revisions of one
model, so they refuse runs whose model or config SHA-256 differ. To compare
two models, use `--compare-models`. An example is two ONNX files exported from
checkpoints trained with and without data filtering. The flag skips only the
model and config SHA-256 check. Everything else must still match: the
manifest, the inference settings and mode, the speaker embedding of every
sample, the sample set and error units, and the whisper.cpp model and
revision. Both metrics files must carry the synthesis provenance
(`synthesis.json`). Without it, `diff` stops and `language-report` reports a
`synthesis` input mismatch.

A zero-shot model reads a speaker embedding. Without one, `synthesize` feeds
zeros. Pass the same `.npy` files to both models:
`--speaker-embedding FILE` is used for every sample, and
`--speaker-embedding-dir DIR` uses `DIR/<id>.npy` first. A sample left without
an embedding, or a model without a `speaker_embedding` input, is an error.
`synthesis.json` records the path and SHA-256 per sample, and a comparison
refuses samples fed different embeddings. The evaluator does not compute
embeddings from recordings; extract them with the speaker encoder first.
The options are arguments, not manifest fields. The reason is that the
manifest is shared by every model, and an embedding depends on the speaker
encoder of the model family.

```bash
for name in unfiltered filtered; do
  python scripts/audio_quality_metrics.py synthesize \
    --manifest tests/fixtures/audio-corpus/manifest.json \
    --model "/tmp/q01/$name.onnx" --config "/tmp/q01/$name.onnx.json" \
    --speaker-embedding-dir /tmp/q01/embeddings \
    --output-dir "/tmp/q01/wav-$name" --languages ja,en,zh,es,fr,pt
  python scripts/audio_quality_metrics.py compute \
    --manifest tests/fixtures/audio-corpus/manifest.json \
    --synthesized "/tmp/q01/wav-$name" --output "/tmp/q01/metrics-$name.json" \
    --whisper-cli /tmp/whisper-build/bin/whisper-cli \
    --whisper-model /tmp/whisper-base-q5_1.bin \
    --whisper-revision 96ec4d9823e9d0211944172da35f9f29134af990 \
    --languages ja,en,zh,es,fr,pt
done

python scripts/audio_quality_metrics.py language-report \
  --metrics /tmp/q01/metrics-filtered.json \
  --baseline /tmp/q01/metrics-unfiltered.json \
  --compare-models --paired-stats --paired-metrics cer,wer,per \
  --cap-error 1.0 --hallucination-compression-ratio 2.4 \
  --output-json /tmp/q01/report.json --output-md /tmp/q01/report.md
```

`--paired-stats` (needs `--baseline`) adds `comparison.paired` to the JSON and
a table to the Markdown. For every language and metric it gives the following
values:

- `n_pairs`: samples measured in both runs. `unpaired` counts the samples
  measured on one side only or missing on both; N/A on both sides is not
  counted.
- `mean_difference`: the mean of candidate - baseline over the pairs.
- `ci95`: a percentile bootstrap 95 % CI of that mean. Pairs are resampled
  with replacement. `--bootstrap-resamples` (default 2000) and
  `--bootstrap-seed` (default 1234) are recorded in `method`, and every cell
  starts its own generator from the seed.
- `p_value`: the two-sided Wilcoxon signed-rank test. Zero differences are
  dropped and ties get mid-ranks. Up to 50 pairs the p-value is exact (the
  same as `scipy.stats.wilcoxon` with its defaults when no difference is
  zero), and above that it uses the normal approximation with the tie
  correction. It is pure Python, so scipy is not needed.
- `p_holm`: Holm-adjusted over the family of every language x metric cell
  with at least one pair. `--paired-metrics` chooses the metrics, and so the
  family. The default is every report metric.

Two opt-in rules for recognizer output apply to both runs, in `diff` and
`language-report`. Neither changes the metrics files.

- `--cap-error X` cuts a per-sample CER or WER above `X` to `X`. The value
  before is kept in `asr.error_rate_uncapped`. A recognizer that inserts many
  words can give a rate far above 1, and one sample would then dominate the
  mean.
- `--hallucination-compression-ratio R` treats a transcript whose UTF-8
  length divided by its zlib-compressed length is at least `R` as a
  recognizer loop (Whisper's own threshold is 2.4). Its CER and WER become
  missing with the status `hallucination`. In a comparison, a value the
  baseline has and the candidate lost still counts as missing.

The applied values go in `asr_policy` in the JSON and in a line of the
Markdown. Without the new options the outputs keep their earlier keys and
lines.

### Speaker transfer, high-band deviation and CER of an evaluation set (#1443)

Three tools in `piper_train.tools` score synthesized wav files against real
recordings of the same voices. They port the definitions the research branch
`feat/zero-shot-speaker-identity` used for its record and for the #1443
baselines, and they only read wav files, so any ONNX model and runtime can
produce the input. They live in the training package, not in
`scripts/audio_quality_metrics.py`: the speaker similarity runs the CAM++
front end (torchaudio fbank and an ONNX encoder) of
`piper_train.extract_speaker_embedding`, and every package they import
(scipy, soxr, torchaudio, onnxruntime, transformers) is already in the
`train` extra. They are for evaluation only; do not train on them.

An evaluation set is laid out as follows. Synthesized clips go in
`<synth-root>/<group>/*.wav`, one directory per group.

```text
set/set.json                     {"groups": {"<group>": {"references": ["ref0.wav", ...]}}}
set/groups/<group>/speaker/*.wav real utterances of the voice, the references included
set/groups/<group>/floor/*.wav   other speakers' utterances
```

`eval_zs_secs` gives the normalized speaker transfer per group,
`(cross - floor) / (ceiling - floor)`:

- `cross` is the mean cosine of every synthesized clip with every real
  utterance of the speaker. The references used to condition the synthesis
  are removed first, by path and by sha256, and the removed files are listed
  in `files.excluded_references`.
- `ceiling` is the mean over the upper triangle of the remaining utterances
  with each other. At least 2 must remain.
- `floor` is the mean cosine of the remaining utterances with the floor
  utterances.

`normalized_transfer` is `null` when `ceiling <= floor`. `above_ceiling_flag`
marks `cross > ceiling`: the clips are closer to the speaker than the
speaker's own recordings are to each other, which points at copied recording
conditions. Do not report such a value as an improvement. A synthesized file
with the bytes of a real one stops the run.

`--encoder` takes the CAM++ ONNX of zs-v1 (`releases/zs-v1/campplus.onnx` in
`ayousanz/piper-plus-base`). `--encoder2` adds a second encoder with the same
`[1, T, 80]` fbank input, for example an ECAPA exported from SpeechBrain;
none is bundled. `--resampler` chooses the 16 kHz conversion before the fbank
and the report records it in `frontend.resampler`:

- `soxr-hq` (the default) is what the research branch and the #1443 baselines
  used.
- `torchaudio-kaiser-best` is the filter that the runtimes and
  `extract_speaker_embedding` use for CAM++ (#1522).

The two give different values. Compare only values measured with the same
resampler.

The floor moves the value a lot. On the tsukuyomi group of #1443, two
choices of floor speakers gave 0.00 and 0.31 for the same model. Pin the set
(the report lists every file with its sha256), and compare only runs on the
same set.

`measure_highband_deviation` gives the deviation above 2.8 kHz. For each
file, it takes the Welch power (`nperseg=1024`), sums it per 500 Hz band
(`low <= f < high`) from 2750 to 10250 Hz, and divides it by the file's total
power, in dB. Each side is averaged over its files in dB. `abs_mean_db` is
the mean over the bands of |synthesized - real|, and `signed_mean_db` is the
signed mean (> 0: more high-band energy than the recordings). The real
recordings, all files of `speaker/`, are resampled to the synthesized rate
with `--resampler`. A silent file is an error. A band without power is
floored at -200 dB.

`eval_cer` takes `<id>.wav` clips and a reference file of `id<TAB>text`
lines. It applies NFKC to both texts and removes the Unicode categories P, Z
and S (punctuation, spaces and symbols). The CER of a clip is the character
Levenshtein distance divided by the normalized reference length, not capped
at 1. The report gives the value of every clip and the median. The default
recognizer is `transformers` Whisper `openai/whisper-small` (`--language ja`,
on the CPU), as on the research branch; pin `--asr-revision` to compare runs.
`--transcripts FILE` scores precomputed `id<TAB>text` transcripts from any
recognizer instead. `audio_quality_metrics.py` keeps its own whisper.cpp CER
for the CI corpus.

```bash
uv run --no-sync python -m piper_train.tools.eval_zs_secs \
    --set-dir set --synth-root synth/base \
    --encoder campplus.onnx --encoder2 ecapa.onnx --json-out secs-base.json
uv run --no-sync python -m piper_train.tools.measure_highband_deviation \
    --set-dir set --synth-root synth/base --out highband-base.json
uv run --no-sync python -m piper_train.tools.eval_cer \
    --clips-dir synth/base/ja_11b1eb07 --texts texts.tsv --json-out cer-base.json
```

Single-group forms are also available: `eval_zs_secs --synth-dir --speaker-utts
--exclude-ref --floor-refs`, and `measure_highband_deviation --test --real`.
The set mode prints every group and `mean`, the plain average over the
groups. Average a subset (such as the Japanese groups) from the per-group
values in the JSON.

### Performance under fixed conditions

`tools/benchmark/generate_samples.py` measures every sentence under fixed
conditions. `--warmup N` (default 2) sets the unmeasured runs, `--repeats N`
(default 1) the measured runs, and `--intra-op-threads N` /
`--inter-op-threads N` (default 1) the ONNX Runtime threads for piper-plus
models. The session reads its thread counts back and stops if they differ
from the request (for example when `PIPER_PLUS_INTRA_THREADS` overrides
them), so the record matches what ran.

`generation_results.json` records the following:

- `measurement_conditions`: `warmup`, `repeats`, the two thread counts,
  `device`, `onnxruntime_version`, `providers`, `platform`, `machine`,
  `processor`, `cpu_count`, `python_version`, `percentile_method` (linear
  interpolation) and `rtf_definition`.
- per model: `model_size_bytes`, `threads_controlled` (false for external
  commands), `peak_rss_bytes` and `peak_rss_scope`. `peak_rss_bytes` is the
  peak of the whole process, and `null` with `peak_rss_reason` where
  `resource` is not available.
- per sample: `latency_sec` (one entry per repeat), `rtf` (= `rtf_p50`),
  `rtf_p95`, `input_chars` and `input_phonemes`.

External commands are run warmup + repeats times as well; pass `--warmup 0`
for a network service that should be called once.

`compute_metrics.py` adds `rtf_p50`, `rtf_p95`, `latency_sec_p50`,
`latency_sec_p95`, `latency_sec_n` and `latency_sec_missing` to the
per-model, per-language aggregate. It also carries
`measurement_conditions` and the model records into `metrics.json`. To compare
two runs (or `--baseline-model` / `--candidate-model` within one run) per
model and language, use the following command:

```bash
uv run python tools/benchmark/compute_metrics.py \
    --compare-baseline baseline/metrics.json \
    --compare-candidate candidate/metrics.json \
    --compare-output comparison.json \
    --compare-markdown comparison.md
```

`comparison.json` (`kind: benchmark_language_comparison`) flags a regressed
language even when the average over languages hides it. The default
thresholds are RTF and latency p50/p95 +10 % relative, `utmos_mean` -0.10,
`silence_ratio_mean` +0.05, `rms_db_mean` ±3 dB and `duration_sec_mean` ±15 %
relative. A language, sample or value the baseline had and the candidate lacks
counts as missing and as a regression. The comparison also lists input
mismatches: different warmup, repeats, threads or ONNX Runtime version, a
different sample set, or a different text for a `text_id`. The command exits
with 2 on an input mismatch unless `--allow-input-mismatch` is given, and with
1 under `--fail-on-regression`.

### Size and speed of untrained variants (#1451)

`piper_train.tools.measure_variant_cost` compares lighter decoders and
acoustic models before any of them is trained. Size, speed and memory do not
depend on the trained values, so each variant is the dev `SynthesizerTrn`
(6-language zero-shot, `--quality medium`) with random weights from `--seed`,
exported through the same function as `piper_train.export_onnx` (stochastic,
FP16) and timed with ONNX Runtime on the CPU with the runtimes' session
options. The duration predictor is set so that every phoneme lasts
`--frames-per-phoneme` frames (default 7), so the output length does not
depend on the random weights.

```bash
uv run --no-sync python -m piper_train.tools.measure_variant_cost \
    --out-dir variant-cost --threads 4 \
    --variants baseline,flow-3,dec-nfft32+flow-3,fullband-256+flow-2
```

Variants are listed by `--help`; `a+b` composes them (decoder `dec-*`,
cost-only full-band iSTFT prototype `fullband-*`, flow `flow-*`, text encoder
`enc-*`). `--extra-onnx NAME=PATH` also times an existing ONNX in the same
round. `report.json` and `report.md` record per variant the FP16 / FP32 size,
parameters per part, operators outside the standard ONNX domain, p50 / p95 /
mean latency and RTF per phoneme count (`--phoneme-lengths`, default
25,100,200), and the peak memory a fresh process adds when it loads the model
and runs it (`--memory-repeats`, median). The conditions (threads, warmup,
runs, seed, scales, ONNX Runtime / torch / onnx versions, platform, commit) go
in `conditions`. Compare only variants measured in the same run.

The tool covers the CPU build of ONNX Runtime. For the WASM build, load the
written `<variant>.onnx` files with `onnxruntime-web` (the devDependency of
`src/wasm/openjtalk-web`) in Node, set `ort.env.wasm.numThreads` explicitly,
and feed the same inputs (`speaker_embedding` 192 floats, `lid`,
`prosody_features` zeros). In CI, the `wasm` cell of the `benchmark` job in
`multi-runtime-rtf.yml` already installs that package on dev pushes and on the
weekly schedule.

### Randomized A/B listening test

The A/B preference test is collected and aggregated separately from the
metrics above. Its output (`kind: ab_summary`) is never merged into a metrics
file.

1. Generate both systems into one samples directory
   (`{samples_dir}/{system}/{lang}/{text_id}.wav`).
2. Assign trials. The order of the trials and which side plays A are
   randomized per rater, and the same `--seed` gives the same plan. Within each
   language A is on the left in half of a rater's trials:

   ```bash
   uv run python tools/benchmark/ab_test.py assign \
       --samples-dir /tmp/mos_samples --system-a candidate --system-b baseline \
       --raters 20 --seed 1441 --output ab_plan.json \
       --response-template ab_responses.csv
   ```

   An item that only one system has goes to `unpaired_items` in the plan
   instead of being dropped.
3. Give each rater their rows of `ab_responses.csv` (`rater_id`, `trial_id`,
   `left_path`, `right_path`, `choice`). The rater plays left then right, and
   writes `left`, `right` or `tie` in `choice` without seeing the system names.
4. Aggregate the returned CSV or JSON files:

   ```bash
   uv run python tools/benchmark/ab_test.py aggregate \
       --plan ab_plan.json --responses rater-01.csv rater-02.csv \
       --output ab_summary.json
   ```

   The summary maps the sides back to systems. For the whole test and for each
   language it gives `wins_a`, `wins_b`, `ties`, `preference_a` (ties
   excluded) and an exact two-sided sign-test `p_value`. A trial with no answer
   is `missing`. An unknown choice, a trial that is not in the plan, the wrong
   rater, or several answers to one trial is `invalid`. Neither is counted as a
   tie or a loss. With no decided trial, `preference_a` and `p_value` are
   `null`.

Record the seed, the plan file and the two system revisions with the summary.

### CI fixtures versus real-audio evaluation

The tests (`tests/scripts/test_audio_quality_metrics.py`,
`tests/scripts/test_audio_signal_metrics.py`,
`tests/scripts/test_audio_mos_proxy_workflow.py`,
`tools/benchmark/test_benchmark.py` and `tools/benchmark/test_ab_test.py`)
use generated tones, fake sessions and fake recognizers. They check the
computation and the detection of regressions, missing values and input
mismatches, not the quality of a model. No real-audio result has been produced
by this change. To resume a real evaluation, use these steps:

1. Run the manual Audio MOS Proxy (`gh workflow run audio-mos-proxy.yml ...`,
   above) and keep its artifact: metrics, the per-language report and
   provenance. Extend `--languages` beyond `ja,en` in the workflow when the
   other languages should be scored by whisper.cpp.
2. For PER, add reviewed readings to `expected_phonemes`. For reference-based
   metrics, record the manifest texts, place them as `DIR/<id>.wav`, and pass
   `--reference-dir DIR` to `compute`. Fill in `training_overlap` after
   comparing the texts with the training transcripts.
3. For speaker similarity, extract embeddings of the reference and the
   synthesized audio with the speaker encoder of the model under test, and pass
   them with `--speaker-embeddings`.
4. Posterior reconstruction and MAS-aligned prior synthesis need an
   implementation that loads the training checkpoint (piper_train). Until then
   `--mode` records the N/A reason.
5. Run the A/B test above with human raters. Record the model revisions and
   SHA-256 values, the seed, the data split and the commands with the results.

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
  writes the aggregated `generation_results.json` next to the samples. The
  warmup, repeat and thread settings and the recorded conditions are described
  in [Performance under fixed conditions](#performance-under-fixed-conditions).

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
- `tools/benchmark/test_benchmark.py` and `tools/benchmark/test_ab_test.py` —
  pytest suites that exercise the scripts with mock WAVs and fake sessions (no
  real TTS models required); run via
  `uv run python -m pytest tools/benchmark/ -v`.
- `tools/benchmark/models.yaml` — current list of evaluation targets.
- `tools/benchmark/texts/{ja,en,zh,es,fr,pt}.txt` — 10-sentence fixtures
  per language (60 sentences total).
