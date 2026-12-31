# PiperPlus.Core

[![NuGet](https://img.shields.io/nuget/v/PiperPlus.Core.svg)](https://www.nuget.org/packages/PiperPlus.Core/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> 日本語の概要は [リポジトリ ルート README (日本語)](https://github.com/ayutaz/piper-plus/blob/dev/README.md) と [`CLAUDE.md`](https://github.com/ayutaz/piper-plus/blob/dev/CLAUDE.md) を参照してください。

`PiperPlus.Core` is the .NET library that powers [Piper Plus](https://github.com/ayutaz/piper-plus) — a fast, high-quality neural text-to-speech engine based on the VITS architecture. It bundles ONNX inference, 8-language phonemization, dictionary management, SSML parsing, and streaming text splitting in a single library targeting `net10.0`.

Use this package when you want to embed Piper Plus directly in a .NET application; for a ready-to-run command-line tool, see [`PiperPlus.Cli`](https://www.nuget.org/packages/PiperPlus.Cli/).

## Install

```bash
dotnet add package PiperPlus.Core
```

You also need to register a G2P engine for each language you intend to phonemize (e.g. [`DotNetG2P`](https://www.nuget.org/packages/DotNetG2P/) and [`DotNetG2P.MeCab`](https://www.nuget.org/packages/DotNetG2P.MeCab/) for Japanese, both at v1.8.0). Spanish, French and Portuguese need no package: `SpanishG2PEngine`, `FrenchG2PEngine` and `PortugueseG2PEngine` port the rules of the Python G2P. For English, `EnglishG2PEngine.FromJson` takes the shared CMU dictionary `cmudict_data.json`, and for Chinese, `PinyinDictionaryChineseG2PEngine.FromJson` takes the shared `pinyin_single.json` / `pinyin_phrases.json` (all from `src/rust/piper-plus-g2p/data`); both match the Python output. The CLI project shows a complete example of wiring them up.

## Quick start

```csharp
using Microsoft.ML.OnnxRuntime;
using PiperPlus.Core.Config;
using PiperPlus.Core.Inference;
using PiperPlus.Core.Phonemize;

// 1. Load model + config
PiperConfig config = PiperConfig.LoadFromFile("models/tsukuyomi.onnx.json");
InferenceSession session = SessionFactory.Create("models/tsukuyomi.onnx");
using var model = new PiperModel(session, config);

// 2. Phonemize text. JapanesePhonemizer requires an IJapaneseG2PEngine
//    implementation that wraps the DotNetG2P NuGet packages
//    (DotNetG2P + DotNetG2P.MeCab + DotNetG2P.Engine — bring your own
//    adapter, or copy the one in PiperPlus.Cli/DotNetG2PEngine.cs which is
//    internal). The same pattern applies to EnglishPhonemizer / ChinesePhonemizer.
IJapaneseG2PEngine g2pEngine = /* your IJapaneseG2PEngine implementation */;
IPhonemizer phonemizer = new JapanesePhonemizer(g2pEngine);
var phonemeIdMap = phonemizer.GetPhonemeIdMap() ?? config.PhonemeIdMap;
var (phonemeIds, prosody) = PhonemeEncoder.EncodeDirect(
    phonemizer, "こんにちは、世界。", phonemeIdMap);

// 3. Run synthesis
var piper = new PiperSession(model);
short[] audio = piper.Synthesize(new SynthesisInput(
    PhonemeIds: phonemeIds,
    SpeakerId: 0,
    LanguageId: 0,
    ProsodyFeatures: model.HasProsody ? prosody : null));
// NoiseScale / LengthScale / NoiseW left unset use config.json's `inference`
// section, else 0.4 / 1.0 / 0.5 (InferenceScales.Resolve). Pass a value to
// override it, e.g. LengthScale: 1.2f.

// 4. Persist as WAV (16-bit PCM, sample rate from config)
WavWriter.Write("hello.wav", audio, model.SampleRate);
```

Capabilities like multi-speaker (`HasSpeakerId`), multilingual (`HasLanguageId`), prosody features (`HasProsody`), per-phoneme durations (`HasDurationOutput`), and voice cloning (`HasSpeakerEmbedding`) are auto-detected from the ONNX model's input/output metadata.

## Key types

| Namespace | Type | Purpose |
|-----------|------|---------|
| `PiperPlus.Core.Config` | `PiperConfig`, `VoiceCatalog`, `ModelManager`, `DictionaryManager` | Load `config.json`, resolve / download models, manage default dictionaries |
| `PiperPlus.Core.Inference` | `PiperModel`, `PiperSession`, `SentenceStreamSynthesizer`, `SessionFactory`, `WavWriter`, `StreamingWriter`, `TimingWriter` | ONNX session lifecycle, synthesis, sentence-level streaming synthesis, WAV / streaming / phoneme-timing output |
| `PiperPlus.Core.Inference` | `ShortTextProcessor`, `PhonemeSilenceProcessor`, `SpeakerEncoder` | Short-text quality strategies, phoneme-level silence, voice cloning helper |
| `PiperPlus.Core.Phonemize` | `IPhonemizer`, `JapanesePhonemizer`, `EnglishPhonemizer`, `ChinesePhonemizer`, `KoreanPhonemizer`, `SpanishPhonemizer`, `PortuguesePhonemizer`, `FrenchPhonemizer`, `SwedishPhonemizer`, `MultilingualPhonemizer` | 8-language G2P pipeline + Unicode-based language detection |
| `PiperPlus.Core.Phonemize` | `PhonemeEncoder`, `RawPhonemeParser`, `InlinePhonemeParser`, `IpaTokenizer`, `CustomDictionary`, `TextSplitter` | Phoneme encoding, `[[ phoneme ]]` notation, sentence-level streaming splitter |
| `PiperPlus.Core.Mapping` | `OpenJTalkToPiperMapping` | OpenJTalk → Piper PUA token mapping |
| `PiperPlus.Core.Ssml` | `SsmlParser`, `SsmlSegment` | W3C SSML subset (`<speak>`, `<break>`, `<prosody rate="...">`) |

## Features

- **8 languages** — Japanese, English, Chinese, Korean, Spanish, French, Portuguese (Brazilian via `PortuguesePhonemizer` / European via `EuropeanPortuguesePhonemizer`), Swedish; combined codes auto-route to per-segment phonemizers via `MultilingualPhonemizer`.
- **Voice cloning** — `SpeakerEncoder` follows the loaded ONNX model's declared embedding shape. The public zs-v1 bundle uses a 192-dim L2-normalized CAM++ embedding; legacy models may use 256-dim ECAPA-TDNN. A 192-dim encoder gets the zs-v1 front end (Kaldi fbank + L2 normalization) by default, and `new SpeakerEncoder(path, SpeakerFrontEnd.KaldiFbank)` / `SpeakerFrontEnd.Mel` chooses it explicitly. See the [published zs-v1 README](https://huggingface.co/ayousanz/piper-plus-base/blob/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/README.md) for the canonical reference-audio precomputation flow.
- **SSML basic profile** — `SsmlParser` covers `<speak>`, `<break time="...">`, `<prosody rate="...">`; matches the Python / Rust / Go runtimes.
- **Phoneme timing** — when the model exposes a `durations` output, `PiperSession.SynthesizeWithDurations` returns a `SynthesisResult` that `TimingWriter.CalculateTimingFromConfig(result, config, sampleRate, hopSize)` converts to timing entries in the returned audio, serialized as JSON / TSV / SRT (`PiperSession.Synthesize` returns audio only). `Durations` are those of `PhonemeIdsFed`, the ids the model was fed (a short input gets Strategy A pause ids, so both can be longer than the input), and `FrontTrimSamples` is what the post-trim cut from the start of the audio; the overload pairs the two and shifts the entries by the cut (`docs/spec/phoneme-timing-contract.toml` `[calculation.post_trim_offset]`, Issue #1447). A `durations` output that is not float32 is treated as absent (`Durations` is `null`) and `PiperSession.Logger` gets a warning that starts with `piper-plus: durations: wrong-dtype`.
- **Phoneme aliases** — a config with `phoneme_id_aliases` (models trained with phoneme aliases; published models have none) is checked by `PiperConfig.LoadFromFile` (a bad value fails with `piper-plus: config: phoneme_id_aliases: ...`) and kept in `PiperConfig.PhonemeIdAliases`. The alias keys encode like any other `phoneme_id_map` key. `TimingWriter.CalculateTimingFromConfig` names an id by its canonical key, and `PhonemeSilenceProcessor.SplitAtPhonemeSilenceFromConfig` / `ThrowIfAliasKey` refuse an alias key as a phoneme-silence key (`docs/spec/phoneme-alias-contract.toml`).
- **ONNX inputs and outputs from the graph** — `PiperSession` and `PiperModel.Warmup` feed `sid` / `lid` whenever the graph declares them (the id, else 0, also alongside an embedding: `SpeakerId` and `SpeakerEmbedding` may be given together), the caller's `speaker_embedding` or zeros of `PiperModel.SpeakerEmbeddingDim`, and `speaker_embedding_mask` only when declared (1 with an embedding, 0 for the zeros). `SpeakerEmbeddingDim` is resolved when the model is loaded: the graph's static width (config.json's optional top-level `speaker_embedding_dim` must then equal it, else `piper-plus: speaker_embedding: config-dim-mismatch`), or `speaker_embedding_dim` when the graph's axis is dynamic; without it the `PiperModel` constructor throws `piper-plus: speaker_embedding: dim-unknown` (no 192 or 256 is assumed), and a value that is not a positive JSON integer is `invalid-config-dim`. `SessionFactory.Warmup(session)` has no config, so it warms up a dynamic-width model only through `PiperModel.Warmup`; an embedding of another width throws `piper-plus: speaker_embedding: wrong-dim` before the run. The audio is the output named `output` (`piper-plus: output: missing` without it, `piper-plus: output: wrong-dtype` when it is not float32). Rule: `docs/spec/onnx-io-signature.toml` `[runtime_feed]`.
- **Custom dictionaries** — JSON v1.0/v2.0 (C++/Rust互換) and TSV formats supported via `CustomDictionary.LoadDictionaries`; default dictionaries auto-loaded by `LoadDefaults`.
- **Inline phoneme notation** — `[[ k o N n i ch i w a ]]` segments parsed by `InlinePhonemeParser` and concatenated with proper BOS/EOS handling.
- **Streaming sentence splitter** — `TextSplitter.SplitSentences` reproduces the Rust `text_splitter` contract (single source of truth: `docs/spec/text-splitter-contract.toml`).
- **Streaming synthesis** — `PiperSession.SynthesizeStream` / `SynthesizeStreamAsync` (`IAsyncEnumerable<SentenceAudio>`) split the text with `TextSplitter` and yield one chunk per sentence as its inference finishes; the whole text is never synthesized first. `SentenceStreamSynthesizer` is the same loop with the inference passed as a delegate (`docs/spec/streaming-api-contract.toml`). `PiperSession.SynthesizeText` returns the whole audio of the same loop: plain text is synthesized one sentence at a time, each sentence followed by `SentenceSilenceSeconds` (default `0.2` s, after the last sentence too), as Python `PiperVoice.synthesize` (`[non_streaming]`); an SSML document is one unit.
- **Short-text quality strategies** — Strategy A (silence padding + post-trim), Strategy B (dynamic scales), and Strategy C (SSML `<break>` auto-injection) are implemented in `ShortTextProcessor`.
- **ZH-EN code-switching** — Chinese text containing embedded English (acronyms / loanwords / per-letter fallback) is rerouted to Mandarin pinyin via `ChinesePhonemizer.PhonemizeEmbeddedEnglish`; the canonical dictionary `zh_en_loanword.json` is shipped as an embedded resource and kept byte-for-byte in sync with the other 9 runtime mirrors (Python + Rust ×2 / Go / WASM / C++ / Kotlin Android / Swift G2P).
- **OpenJTalk dictionary auto-download** — `DictionaryManager` mirrors the C++ `openjtalk_dictionary_manager.c` behavior so Japanese G2P "just works" out of the box.
- **Optimized ORT sessions** — `SessionFactory.Create` applies the unified Tier-1/Tier-2 settings (graph optimization, intra-op thread tuning, optimized model cache) defined in `docs/spec/ort-session-contract.toml`. Call `SessionFactory.Warmup` once after creation to eliminate JIT delay.

## Upgrading

- `SynthesisInput`'s `NoiseScale` / `LengthScale` / `NoiseW` are `float?` (#1071). This is a breaking change: the constructor parameters, `Deconstruct` and the init setters changed type, so code built against an older version must be rebuilt, and code that reads them as `float` must handle `null`. A `float` you pass still works and wins over the config; `null` (or leaving it out) uses config.json's `inference` section, else 0.4 / 1.0 / 0.5.
- Loading a model fails when config.json's `phoneme_type` is not `openjtalk` / `bilingual` / `multilingual` (absent means `multilingual`), and when the `speaker_embedding` width cannot be resolved (`dim-unknown`, `config-dim-mismatch`, `invalid-config-dim`) (#1082). See the [migration guide](https://github.com/ayutaz/piper-plus/blob/dev/docs/migration/v2.1-to-v2.2.md) (section "config interpretation").

## Target framework

- `net10.0` (the `PiperPlus.Cli` tool that consumes this library also targets `net10.0`).
- Depends on `Microsoft.ML.OnnxRuntime.Managed` 1.24.x and `Microsoft.Extensions.Logging.Abstractions` 8.x.

## Related packages

- [`PiperPlus.Cli`](https://www.nuget.org/packages/PiperPlus.Cli/) — global `dotnet tool` (`piper-plus`) built on top of this library.
- Repository: <https://github.com/ayutaz/piper-plus> (full pipeline including training, ONNX export, multilingual datasets, and runtimes for Python / Rust / Go / WASM / C++).

## License

MIT. See [LICENSE](https://github.com/ayutaz/piper-plus/blob/dev/LICENSE.md).
