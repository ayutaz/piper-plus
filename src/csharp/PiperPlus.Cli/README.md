# PiperPlus.Cli

[![NuGet](https://img.shields.io/nuget/v/PiperPlus.Cli.svg)](https://www.nuget.org/packages/PiperPlus.Cli/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> 日本語の概要は [リポジトリ ルート README (日本語)](https://github.com/ayutaz/piper-plus/blob/dev/README.md) と [`CLAUDE.md`](https://github.com/ayutaz/piper-plus/blob/dev/CLAUDE.md) を参照してください。

`piper-plus` is a fast, high-quality neural text-to-speech engine based on the VITS architecture. **PiperPlus.Cli** is the cross-platform .NET command-line tool, packaged as a [`dotnet tool`](https://learn.microsoft.com/dotnet/core/tools/global-tools). It exposes the full Piper Plus pipeline (8-language phonemization + ONNX inference) without any espeak-ng / GPL dependencies.

## Install

```bash
dotnet tool install -g PiperPlus.Cli
```

Requires the [.NET 10 runtime](https://dotnet.microsoft.com/download). The installed binary is named `piper-plus`.

## Quick start

```bash
# 1. List available models
piper-plus --list-models
piper-plus --list-models ja

# 2. Auto-download a model (resolved via alias)
piper-plus --download-model tsukuyomi

# 3. Synthesize Japanese speech
piper-plus --model tsukuyomi \
           --text "こんにちは、今日は良い天気ですね。" \
           --output_file hello.wav

# 4. Synthesize multilingual text (auto language detection per segment)
piper-plus --model tsukuyomi \
           --language ja-en-zh-ko-es-fr-pt-sv \
           --text "Hello, 世界。" \
           --output_file mixed.wav
```

`--model` accepts either a file path (`models/tsukuyomi.onnx`) or a model name / alias (`tsukuyomi`); aliases are resolved against the bundled voice catalog and downloaded on demand. Set `PIPER_PLUS_DEFAULT_MODEL` / `PIPER_PLUS_MODEL_DIR` to override defaults.

## Common options

| Flag | Description |
|------|-------------|
| `--model`, `-m` | Path to `.onnx` model **or** name / alias for auto-download |
| `--config`, `-c` | Explicit `config.json` path (otherwise auto-detected) |
| `--text`, `-t` | Text to synthesize (alternative to JSONL stdin) |
| `--language` | Language code: `ja`, `en`, `zh`, `ko`, `es`, `fr`, `pt`, `sv`, or combined (e.g. `ja-en-zh-ko-es-fr-pt-sv`) |
| `--speaker`, `-s` | Speaker ID for multi-speaker models (default: `0`) |
| `--output_file`, `-f` | Output WAV path (`-` for stdout) |
| `--output_dir`, `-d` | Output directory (default: cwd) |
| `--output_raw` | Raw 16-bit PCM stdout (no WAV header) |
| `--streaming` | Sentence-level streaming raw PCM to stdout (not with `-f` / `-d` / `--output-timing` / `--test-mode`) |
| `--noise_scale` / `--length_scale` / `--noise_w` | Synthesis params. Unset: the config.json `inference` section (`noise_w` falls back to the legacy `noise_scale_w`), else `0.4 / 1.0 / 0.5`. Ranges: noise scale and noise w `[0, 5]`, length scale `(0, 5]`; out of range, NaN or infinity exits 1 with `piper-plus: scales: <code> (...)` |
| `--sentence_silence` | Silence after each sentence of `--text` / a JSONL `text` line, the last included, with or without `--streaming`; once after a `--raw-phonemes` / `phoneme_ids` line and after an SSML document (default: `0.2` s) |
| `--phoneme_silence` | Insert silence after specific phonemes (`"<phoneme> <seconds>"`): each sentence is split into phrases there; the sentence silence still follows the sentence once |
| `--custom-dict` | Comma-separated custom dictionary files (JSON v1.0/v2.0 + TSV) |
| `--raw-phonemes` | Treat each stdin line as space-separated phonemes; BOS/EOS (and PAD for multilingual models) are added as for text |
| `--reference-audio` | Reference WAV for voice cloning |
| `--speaker-encoder-model` | Speaker encoder ONNX (required with `--reference-audio`) |
| `--speaker-embedding` | Pre-computed speaker embedding (`.npy` float32 / float64, or raw float32 little-endian) |
| `--use-cuda` / `--gpu-device-id` | Enable CUDA execution provider |
| `--no-warmup` | Skip ORT warmup (dummy inference at startup) |
| `--list-models [LANG]` / `--download-model NAME` | Catalog management |
| `--debug` / `--quiet` / `--version` | Misc. controls (`--debug` also prints the inputs fed to each ONNX run: `[DBG] ONNX feed: ...`) |

Run `piper-plus --help` for the full set (model resolution, JSONL stdin, `--test-mode`, etc.).

A model the CLI cannot synthesize with ends with one stderr line that starts with `piper-plus:` and a space (`piper-plus: output: wrong-dtype`, `piper-plus: output: missing`, `piper-plus: speaker_embedding: wrong-dim` for an embedding of another width than the model's, `piper-plus: speaker_embedding: file-not-found` / `unreadable` for a `--speaker-embedding` file that does not exist or cannot be read or holds no values, JSONL `piper-plus: speaker_id: wrong-dtype` / `out-of-range` and the same for `language_id`), no stack trace, exit code 1, and no output file for the input that failed (an existing one is left as it was; files of earlier JSONL lines stay). With `--output-timing` and no usable durations, the audio is written, no timing file is created (an existing one is left as it was), the exit code is 0, and stderr gets exactly one line per timing file not written, also with `--quiet`: `piper-plus: durations: <code> (<reason>); no timing written to <path>`, where `<code>` is `missing` (no `durations` output), `wrong-dtype` (not float32; the per-synthesis wrong-dtype warning is not printed besides it) or `unavailable` (float32 durations, but none aligned with this synthesis: SSML input, which is synthesized segment by segment). A model whose `speaker_embedding` width cannot be resolved at load (dynamic axis and no `speaker_embedding_dim` in config.json, or a `speaker_embedding_dim` that differs from the graph or is not a positive integer) ends with one `piper-plus: speaker_embedding: dim-unknown` / `config-dim-mismatch` / `invalid-config-dim` line and exit code 1. A JSONL line may carry both `speaker_id` and `speaker_embedding`; a model that declares `sid` gets both (the `--speaker` flag is still refused together with `--speaker-embedding` / `--reference-audio`). In JSONL, `speaker_id` / `language_id` must be JSON integers >= 0; `null` or a missing key means "not given". Rule: `docs/spec/onnx-io-signature.toml` `[runtime_feed.cli]` / `[runtime_feed.jsonl_ids]`.

## Voice cloning (Speaker Encoder)

The CLI accepts a pre-computed `speaker_embedding`. For the public `zs-v1`
bundle, use the matching `base.onnx` and `base.onnx.json` from the pinned release
directory, and use its bundled `campplus.onnx` for CAM++ 192-dim embeddings.
The canonical reference-audio precomputation example is maintained in the
[published zs-v1 README](https://huggingface.co/ayousanz/piper-plus-base/blob/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/README.md).

```bash
piper-plus --model models/zs-v1/base.onnx \
           --config models/zs-v1/base.onnx.json \
           --speaker-embedding embedding.bin \
           --text "Cloned voice example." \
           --output_file cloned.wav
```

The embedding dimension is declared by the loaded ONNX model. The public
zs-v1 model uses a 192-dim L2-normalized CAM++ embedding; legacy models may
use a 256-dim ECAPA-TDNN embedding. A model whose `speaker_embedding` width is
dynamic needs `speaker_embedding_dim` in config.json. That value must be a
positive JSON integer: a fraction, a string such as `"192"` or a boolean fails
the load with `piper-plus: speaker_embedding: invalid-config-dim`. For a
zero-shot model (a `speaker_embedding` input and no `speaker_embedding_mask`),
a `--speaker-embedding` file of another width is zero-padded or cut to the
model's width, with the warning `Speaker embedding has N values, expected D;
padding/truncating`. A model with `speaker_embedding_mask`, a JSONL
`speaker_embedding` and an encoded `--reference-audio` embedding of another
width fail with `piper-plus: speaker_embedding: wrong-dim`.

The model fails to load when config.json's `phoneme_type` is not the string
`openjtalk`, `bilingual` or `multilingual`, with
`piper-plus: config: unsupported-phoneme-type`. Only an absent key means
`multilingual`; `"phoneme_type": null` and numbers fail too.

With a 192-dimensional encoder such as `campplus.onnx`, `--reference-audio`
computes the embedding with the zs-v1 recipe (Kaiser resampling, Kaldi fbank,
L2 normalization) and matches the Python embedding (cosine ≥ 0.9999 in CI).
Releases up to 0.5.1 used the legacy mel front end for every encoder, which
gives a different embedding for `campplus.onnx` (cosine 0.18); with those,
pass a precomputed `--speaker-embedding` instead.

The published reference-conditioned
example was functionally verified with PyPI `piper-plus==2.0.0`. CI run
`38189966578` also reports six-runtime inference from shared Python phoneme
IDs; native G2P and listening quality were excluded, and quality approval
remains false. These checks do not establish .NET-specific G2P or listening
quality approval.

## Streaming + sentence splitting

```bash
piper-plus --model tsukuyomi --streaming \
           --text "First sentence. Second sentence! 三つ目の文。" \
           > stream.pcm
```

Multi-sentence text is split via `TextSplitter.SplitSentences` and synthesized one sentence at a time, each written as soon as its inference finishes; the whole input is not synthesized first, so time-to-first-audio is one sentence's inference. Streaming output is raw 16-bit PCM (little-endian, mono, no WAV header) on stdout, each sentence followed by `--sentence-silence` (default `0.2` s). Whitespace-only text is no chunk (no inference); an SSML input (`<speak>...`) is one chunk, as without `--streaming`. Stdin JSONL `text` lines are streamed sentence by sentence; `phoneme_ids` lines and `--raw-phonemes` lines are one chunk each. `--output-raw` is accepted (`--streaming` wins); an explicit `-f/--output-file`, `-d/--output-dir`, `--output-timing` or `--test-mode` is refused before the model is loaded (`--streaming cannot be combined with --<flag>`). Library callers get the same loop from `PiperSession.SynthesizeStreamAsync` (`IAsyncEnumerable<SentenceAudio>`) in PiperPlus.Core.

Without `--streaming` (a WAV file, `--output-raw`, a JSONL `text` line) plain text is synthesized the same way, one inference per sentence, and the chunks are joined: the output is the `--streaming` output in one piece (Strategy C, the short-text silence, is decided once on the whole input and surrounds every sentence). `--output-timing` shifts each sentence's entries by the audio and silence written before it (`docs/spec/phoneme-timing-contract.toml` `[concatenation]`).

## Custom dictionaries / inline phonemes

```bash
# JSON v1.0/v2.0 (C++/Rust互換) and TSV are supported
piper-plus --model tsukuyomi --custom-dict mydict.json,extras.tsv \
           --text "TTS と AGI を発音します。" \
           --output_file out.wav

# Inline phoneme notation: [[ ... ]]
piper-plus --model tsukuyomi \
           --text "通常テキスト [[ k o N n i ch i w a ]] 通常テキスト。" \
           --output_file inline.wav
```

The CLI ships with the same default dictionaries as the C++ / Rust runtimes; explicit `--custom-dict` files are layered on top via the priority system.

## Supported languages

| Code | Language | G2P backend |
|------|----------|-------------|
| `ja` | Japanese | DotNetG2P + DotNetG2P.MeCab (OpenJTalk-compatible, dictionary auto-download) |
| `en` | English | Bundled CMU dictionary with the normalization of the Python G2P (`EnglishG2PEngine`: numbers, accents, `e.g.`, words missing from the dictionary; same as the other runtimes) |
| `zh` | Chinese | Bundled numeric-tone pinyin dictionaries (same as the other runtimes) |
| `ko` | Korean | Built-in rule-based engine |
| `es` | Spanish | Built-in rule-based engine (`SpanishG2PEngine`, the rules of the Python G2P) |
| `fr` | French | Built-in rule-based engine (`FrenchG2PEngine`, the rules of the Python G2P) |
| `pt` | Portuguese | Built-in rule-based engine (`PortugueseG2PEngine`, the Brazilian rules of the Python G2P) |
| `sv` | Swedish | Built-in rule-based engine |

Combined codes (e.g. `ja-en-zh-es-fr-pt`) instantiate a `MultilingualPhonemizer` that selects per-segment language by Unicode block detection.

## Platforms

- **TFM:** `net10.0` (built with `Microsoft.NET.Sdk` + `PublishReadyToRun=true`)
- **OS:** Windows / Linux / macOS — CI runs on all three (`csharp-ci.yml`)
- **Hardware:** CPU by default; CUDA via `--use-cuda` (requires the matching `Microsoft.ML.OnnxRuntime` GPU runtime)

## Build from source

```bash
git clone https://github.com/ayutaz/piper-plus.git
cd piper-plus
dotnet build src/csharp/PiperPlus.sln -c Release
dotnet run --project src/csharp/PiperPlus.Cli -- --help
```

The solution also contains `PiperPlus.Core` (library), `PiperPlus.Core.Tests` (about 1,240 xUnit v3 test methods), and `PiperPlus.Cli.Tests`.

## Related packages

- [`PiperPlus.Core`](https://www.nuget.org/packages/PiperPlus.Core/) — library used by this CLI; embed it directly to drive synthesis from C# code.
- Repository: <https://github.com/ayutaz/piper-plus>

## License

MIT. See [LICENSE](https://github.com/ayutaz/piper-plus/blob/dev/LICENSE.md).
