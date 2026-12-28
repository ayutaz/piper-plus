# piper-plus-cli

Rust command-line inference for piper-plus. The binary is named
`piper-plus-cli` in a Cargo checkout; release archives may provide a renamed
`piper-plus` executable.

Building the CLI and its ONNX Runtime-backed `piper-plus` dependency requires
Rust 1.92 or newer.

## Build

From the repository root:

```bash
cargo build --release -p piper-plus-cli
```

The CLI needs ONNX Runtime as configured by the workspace build. Run
`piper-plus-cli --help` for the complete option list.

## Synthesize from a local model

```bash
printf 'こんにちは。\n' | \
  cargo run --release -p piper-plus-cli -- \
  --model models/tsukuyomi-chan-6lang-fp16.onnx \
  --config models/config.json \
  --output-file output.wav
```

Useful alternatives are `--text` for direct input, `--output-dir` for JSONL
batch output, `--speaker`, `--language`, `--device`, `--streaming`, `--timing
json|tsv|srt`, `--output-raw`, and `--test-mode`. `--streaming` synthesizes
one unit at a time and writes it before the next one is synthesized: raw PCM
int16 (little-endian, mono, no WAV header) to stdout, each chunk followed by
`--sentence-silence` (default 0.2 s, the last chunk too). `--text`, every
`--batch` line and every JSONL `text` line are split into sentences; a JSONL
`phoneme_ids` line is one chunk; a `<speak>` envelope is one chunk on the same
SSML path as without `--streaming`. Whitespace-only input writes nothing and
exits 0. `--output-raw` may be given too. `--output-file`, `--output-dir`,
`--output-timing`, `--timing` and `--test-mode` are refused with
`--streaming cannot be combined with --<flag>` before the model loads.
`--speaker-embedding` / `--reference-audio` apply to the streamed synthesis.
`--stream` is a deprecated alias of `--streaming` and prints a warning on
stderr. Without `--streaming`, `--text` and every `--batch` line are also
synthesized sentence by sentence (one inference per sentence) and joined into
one WAV, each sentence followed by `--sentence-silence` (the last one too; `0`
joins them as they are). `--output-timing` / `--timing` entries are shifted by
the samples written before their sentence. A `<speak>` envelope stays one
unit, and a JSONL `phoneme_ids` line is one utterance. `--list-devices` and
`--list-models` do not require a model. `--download-model NAME` uses the
built-in name registry; use `--list-models` to see names available in the
binary.

The CLI resolves a config beside the model when `--config` is omitted. A
`PIPER_PLUS_DEFAULT_MODEL`, `PIPER_PLUS_DEFAULT_CONFIG`, or
`PIPER_PLUS_MODEL_DIR` environment variable can provide the corresponding
default.

## Public `zs-v1` bundle

For the experimental v7 epoch32 reference-conditioned bundle, download the
matching files from the pinned revision and keep the nested bundle together:

```bash
ZS_REV=3620ed788667cb76f08bd6cf2db8152c1f4c8bd1
ZS_URL="https://huggingface.co/ayousanz/piper-plus-base/resolve/${ZS_REV}/releases/zs-v1"
mkdir -p models/zs-v1
curl -L "${ZS_URL}/base.onnx" -o models/zs-v1/base.onnx
curl -L "${ZS_URL}/base.onnx.json" -o models/zs-v1/base.onnx.json
curl -L "${ZS_URL}/config.json" -o models/zs-v1/config.json
curl -L "${ZS_URL}/campplus.onnx" -o models/zs-v1/campplus.onnx
```

The public bundle uses a CAM++ 192-dimensional embedding. Follow the
[published `zs-v1` README](https://huggingface.co/ayousanz/piper-plus-base/blob/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/README.md)
for reference-audio preprocessing and embedding generation, then pass the
resulting raw float32 file:

```bash
piper-plus-cli --model models/zs-v1/base.onnx \
  --config models/zs-v1/base.onnx.json \
  --speaker-embedding embedding.bin \
  --text "Reference-conditioned example." \
  --output-file cloned.wav
```

`--reference-audio` additionally requires `--speaker-encoder-model` and lets
the CLI compute the embedding. The embedding width is decided when the model
loads: the width of the model's `speaker_embedding` input, or, when that axis
is dynamic, the top-level `speaker_embedding_dim` of config.json (no width is
assumed). A dynamic axis without `speaker_embedding_dim` stops the CLI with
`piper-plus: speaker_embedding: dim-unknown`; a config value that differs
from a fixed model width with `piper-plus: speaker_embedding:
config-dim-mismatch`; a value that is not a positive integer with
`piper-plus: speaker_embedding: invalid-config-dim`. Legacy models may use a
different encoder. A zero-shot model (a `speaker_embedding` input without
`speaker_embedding_mask`) gets a `--speaker-embedding` file padded or
truncated to that width with a warning. Any other embedding whose size is
not that width stops the CLI before inference with
`piper-plus: speaker_embedding: wrong-dim`. A `--speaker-embedding` file that
does not exist stops it with `piper-plus: speaker_embedding: file-not-found`;
one that cannot be read (a directory, a broken `.npy`, raw float32 data whose
length is not a multiple of 4, a file with no values) with
`piper-plus: speaker_embedding: unreadable`.

With a 192-dimensional encoder such as `campplus.onnx`, the CLI computes the
embedding with the zs-v1 recipe (Kaiser resampling, Kaldi fbank, L2
normalization) and matches the Python embedding (cosine ≥ 0.9999 in CI).
Releases up to 0.5.3 used the legacy mel front end for every encoder, which
gives a different embedding for `campplus.onnx` (cosine 0.18); with those,
pass a precomputed `--speaker-embedding` instead.

The published reference-conditioned example was verified with PyPI
`piper-plus==2.0.0`. CI run `38189966578` reports six-runtime inference from
shared Python phoneme IDs; native G2P and listening quality were excluded, and
quality approval remains false. These checks do not constitute approval of
audio quality.

## JSONL and batch input

Without `--text`, the CLI reads JSONL from stdin. Each record requires `phoneme_ids` (an integer array). Optional fields are
`speaker_id`, `language_id`, `speaker_embedding`, `prosody_features`, and
`output_file`; `text`, `speaker`, and `language` are not JSONL input fields.
Use `--text` for direct text input. For example:

```json
{"phoneme_ids":[1,0,10,0,11,0,2],"speaker_id":0,"language_id":0,"output_file":"sample.wav"}
```

`prosody_features` carries one A1/A2/A3 element per phoneme id. Each element
may be an object `{"a1":-2,"a2":1,"a3":5}` (other keys are ignored), an array
`[-2,1,5]` of exactly three integers, or `null` (the same as `[0,0,0]`); the
forms may be mixed within one line. A missing field or `null` means no
prosody (zeros are fed when the model has the input). The CLI rejects the
line when the element count differs from `phoneme_ids` or an element is
malformed; the message contains `piper-plus: prosody_features:` and a code
from `docs/spec/inference-input-contract.toml`.

`speaker_id` and `language_id` are JSON integers >= 0; `null` or a missing
key means not given (0 is fed when the model has the input). A string such
as `"1"`, a float or a boolean stops the CLI with
`piper-plus: speaker_id: wrong-dtype`, a negative number with
`piper-plus: speaker_id: out-of-range` (`language_id` alike). A
`speaker_embedding` whose size is not the model's width stops it with
`piper-plus: speaker_embedding: wrong-dim`.

A run that fails exits non-zero with one stderr line starting with
`piper-plus:` and a space (no backtrace), for example
`piper-plus: output: wrong-dtype` for a model whose audio output is not
float32 or `piper-plus: output: missing` for one without an output named
`output`. The failed synthesis writes no output file and does not truncate an
existing one. A `durations` output that is not float32 only logs
`piper-plus: durations: wrong-dtype`: the audio is written without phoneme
timing. With `--output-timing FILE` (or the deprecated `--timing`) and no
usable durations, the audio is still written, no timing file is created (an
existing one is left as it is), the exit status is 0 and stderr has one line,
also with `--quiet`: `piper-plus: durations: <code> (...); no timing written
to FILE` (`... to stderr` for `--timing`). The code is `wrong-dtype` (the
`durations` output is not float32), `missing` (the model has no `durations`
output) or `unavailable` (float32 durations, but this synthesis has no
aligned durations, as with SSML).

Choose IDs from the model configuration. Use `--batch FILE` for one utterance per line.
`--output-timing FILE` with `--timing-format json|tsv|srt` writes the phoneme timing of a `--text`
synthesis when the loaded model exposes float32 duration data (`--timing FORMAT`, which prints it to
stderr, is deprecated). `--json-input` is accepted for compatibility with the other CLIs and changes
nothing: stdin is read as JSONL whenever neither `--text` nor `--batch` is given.

## Language and dictionary behavior

The current CLI supports `ja`, `en`, `zh`, `ko`, `es`, `fr`, `pt`, and `sv`.
Use `--language` to override detection. Japanese requires the OpenJTalk
dictionary available to the workspace or release archive; custom entries can
be loaded with one or more `--custom-dict PATH` options.
