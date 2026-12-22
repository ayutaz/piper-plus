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
stderr. `--list-devices` and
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
the CLI compute the embedding. The model's ONNX metadata determines the
required dimension; legacy models may use a different encoder.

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

Choose IDs from the model configuration. Use `--batch FILE` for one utterance per line.
`--output-timing FILE` with `--timing-format json|tsv|srt` writes the phoneme timing of a `--text`
synthesis when the loaded model exposes duration data (`--timing FORMAT`, which prints it to
stderr, is deprecated). `--json-input` is accepted for compatibility with the other CLIs and changes
nothing: stdin is read as JSONL whenever neither `--text` nor `--batch` is given.

## Language and dictionary behavior

The current CLI supports `ja`, `en`, `zh`, `ko`, `es`, `fr`, `pt`, and `sv`.
Use `--language` to override detection. Japanese requires the OpenJTalk
dictionary available to the workspace or release archive; custom entries can
be loaded with one or more `--custom-dict PATH` options.
