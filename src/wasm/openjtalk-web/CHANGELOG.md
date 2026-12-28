# Changelog

All notable changes to the `piper-plus` npm package will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `synthesizeStreaming(text, { signal })` takes an `AbortSignal` (#1416). It is checked at sentence boundaries: once it aborts, no further sentence is inferred or handed over (a running inference finishes and its chunk is dropped) and the Promise rejects with `signal.reason`, as `fetch()` does. An already aborted signal rejects before any inference; a value that is not an AbortSignal is a `TypeError`. `StreamingTTSPipeline.synthesizeAndPlay(text, lang, { signal })` takes the same option. Before, a stream could not be stopped before its last `onChunk`.

### Fixed

- Synthesis, streaming, SSML and the warmup feed the model exactly the inputs its graph declares (`[runtime_feed]` in `docs/spec/onnx-io-signature.toml`): `lid` whenever declared (the language id, else 0; it was fed only when the config and the call named a language, so the warmup failed on multilingual models), `sid` whenever declared (0, as this API has no speaker id; it was never fed), the zero `speaker_embedding` at the width resolved when the voice is loaded and `speaker_embedding_mask` only when declared. The outputs are read by name and an audio output that is not float32 is an error starting with `piper-plus: output: wrong-dtype` instead of being read as float32; the warmup logs it and the first synthesis raises it. `bin/piper-cli.js` used a 256-wide zero embedding and always fed the mask; it follows the same rule. A language code missing from the config's `language_id_map` now gives `lid` 0 instead of an ONNX Runtime error, and a model without an output named `output` is refused with `piper-plus: output: missing` instead of reading its first output. A `durations` output that is not float32 no longer fails the synthesis: the audio is returned without timing or duration-based trimming, with one `piper-plus: durations: wrong-dtype` warning per call (none from the warmup). The `speaker_embedding` width is resolved when the voice is loaded (#1082): the model's fixed width, checked against the new optional top-level `config.json` key `speaker_embedding_dim` (`piper-plus: speaker_embedding: config-dim-mismatch`; a value that is not a positive integer, such as `0`, `1.5` or `"192"`, is `invalid-config-dim`), or that key for a model with a dynamic width, which without it fails `PiperPlus.initialize()` with `piper-plus: speaker_embedding: dim-unknown` instead of taking any length (no width such as 192 is assumed). The bin fails the model load with the same one line and exit code 1. New export `resolveSpeakerEmbeddingDim`. A `speakerEmbedding` whose length is not that width (an empty one included) is refused before inference with an error starting with `piper-plus: speaker_embedding: wrong-dim`, instead of `speaker_embedding: expected N values` or ONNX Runtime's own error, and one that is not a `Float32Array` (a missing one in `synthesizeWithVoiceCloning`) with a `TypeError` starting with `piper-plus: speaker_embedding: wrong-dtype` at every synthesis method, instead of `options.speakerEmbedding must be a Float32Array`. A model whose `config.json` has no `language_id_map` loads again (the JS G2P got every language, and Japanese threw `openjtalkModule is required`): it gets every JS G2P language but Japanese, and Japanese text is refused with a message naming the missing map. `bin/piper-cli.js` writes every error as one stderr line starting with `piper-plus:` and a space (no `ERROR:` / `FATAL:` prefix, no stack trace), refuses a JSONL `speaker_id` / `language_id` that is not a JSON integer >= 0 (`piper-plus: speaker_id: wrong-dtype` for a string such as `"1"`, which was fed as 1 before when the config had several speakers, a float such as `1.0` or a boolean; `...: out-of-range` for a negative integer), and writes each WAV through a temporary file renamed into place, so a failing line leaves no file and does not truncate an existing one. The `onnxruntime-node` dev dependency is `^1.22.0`, the first release with `InferenceSession.inputMetadata`, which the CLI reads.
- A model whose `config.json` has `phoneme_type: "openjtalk"` reads every text with the Japanese phonemizer of the Rust WASM G2P and writes the ids without PAD (`BOS, id..., EOS`), as the Python runtime does (#1082). Such a config has no `language_id_map`, so the package read it with the JS G2P of every language and the multilingual layout (the Japanese part failed for lack of OpenJTalk); a `language` option no longer picks another phonemizer for it, and the load fails when the Rust WASM G2P does not load.
- `config.json` is read as in the other runtimes (#1071, #1082). The bin (`piper-plus --json-input`) had `--noise-scale` / `--length-scale` / `--noise-w` defaults of 0.4 / 1.0 / 0.5 and ignored the config's `inference` section; a flag you leave out now comes from the config, then from 0.4 / 1.0 / 0.5, and a flag you give wins even when it equals the fallback. The library reads the legacy `noise_scale_w` key when `noise_w` is absent. `PiperPlus.initialize()` and the bin fail on a `phoneme_type` other than `openjtalk` / `bilingual` / `multilingual` (absent = `multilingual`) with `piper-plus: config: unsupported-phoneme-type`; `espeak` and `text` were accepted and read as multilingual. The `speaker_embedding` width is resolved when the voice is loaded: the model's fixed width, checked against the new optional `config.json` key `speaker_embedding_dim` (`config-dim-mismatch`, `invalid-config-dim`), or that key for a model with a dynamic width, which without it fails with `piper-plus: speaker_embedding: dim-unknown` instead of taking the length of the first embedding passed. An embedding of another length fails with `piper-plus: speaker_embedding: wrong-dim`. The bin fed a 256-wide zero embedding to every model, which failed on the 192-wide zs-v1 models; it now feeds the resolved width, and the mask only when the model declares one. New exports: `resolveScales`, `resolvePhonemeType`, `resolveSpeakerEmbeddingDim`, `DEFAULT_NOISE_SCALE`, `DEFAULT_LENGTH_SCALE`, `DEFAULT_NOISE_W`, and `PiperPlus#phonemeType`.
- A `config.json` value of the wrong JSON type now fails the load with one line instead of being used (B-7, `[config_file.wrong_dtype]` in `docs/spec/inference-input-contract.toml`): `piper-plus: config: wrong-dtype (<keypath> is <type>, expected <type>) [<config path>]`, or `piper-plus: config: out-of-range (...)` for an integer below its minimum or past 2147483647. `bin/piper-cli.js` (exit 1), `PiperPlus.initialize()` and `ModelManager.loadModel()` check `audio`, `audio.sample_rate` (>= 1), `audio.hop_size`, `inference` and its scales, `num_speakers` / `num_languages` / `num_symbols`, `speaker_id_map` / `language_id_map`, `phoneme_id_map` and `phoneme_map` right after the parse, before the model is loaded or downloaded; other keys (`espeak`, `piper_version`, `dataset`, ...) are not looked at, a checked key set to `null` is the absent key, and a boolean is never a number. Before, `audio.sample_rate: true` wrote a 1 Hz WAV, `0` a 0 Hz one, a string scale failed later as a scale out of range, and a `phoneme_id_map` value `"12"` became the ids 1 and 2. The bin and a fetched `config.json` read as text tell `2.0` from `2` (wrong-dtype for an integer key); a response with only `json()` cannot (known difference `npm-fraction-zero`). A config that is not a JSON object (`[]`, `null`) is `piper-plus: config: invalid-json` in the library too (it loaded, or threw a `TypeError`), and `ModelManager.loadModel()` throws that error instead of the bare `SyntaxError` for a config that is not JSON. A cached config is checked again on a cache hit. With `audio` absent or `null` the sample rate is 22050.
- The int16 audio of `synthesize()`, `synthesizeWithVoiceCloning()` and the `piper-plus` CLI (`bin/piper-cli.js`) now follows the order of the Python runtime (#1084): the scale comes from the peak of the whole model output, taken before the padding, RMS and EOS-region trims. The trimmed float was normalised again, so when the cut part held the peak, the kept speech came out louder than in the other runtimes; with such input the amplitude now changes. `AudioResult` takes that peak as an optional fourth constructor argument for `toWav()` / `toBlob()`, `floatToPcm16(samples, peak)` an optional second one, and `applyPostTrim`, `resolveHopSize` and `audioPeak` are exported. `synthesizeSsml` still joins the segments and normalises once (the SSML synthesis contract of #1415 decides that), and `synthesizeStreaming` chunks stay float for the caller to convert.
- `options.language` takes the Portuguese codes of `docs/spec/pt-dialect-contract.toml` (#1399): `pt` / `pt-BR` / `pt-br` read Brazilian and `pt-PT` / `pt-pt` European Portuguese, all with the language id of `pt`. Only `pt` worked: `pt-PT` failed with `G2P: language "pt-PT" is not initialised` and the other spellings got no language id. A code the model's `language_id_map` lacks now throws `piper-plus: language_id: unknown-language-code` naming the code and the codes the model takes, in `synthesize`, `synthesizeStreaming`, `synthesizeSsml`, `synthesizeWithVoiceCloning` and `findDroppedSymbols` (#1019); before, the request went on without a `lid` feed. A model without `language_id_map` warns once when a language is given. Auto-detection is unchanged.
- A model without `language_id_map` can be initialized (#1399). The JS G2P was created with every language, and Japanese needs an OpenJTalk module that piper-plus never passes, so `PiperPlus.initialize` failed with `openjtalkModule is required`. Such a model now reads en / zh / ko / es / fr / pt / pt-PT / sv with the JS G2P; Japanese text, or `language: "ja"`, throws `Cannot synthesize "ja"` with the reason (the Rust WASM G2P that reads Japanese is loaded only for a model whose `language_id_map` holds ja or zh).
- `language: ""` reads like an omitted language (auto-detection, no warning) in `synthesize`, `synthesizeStreaming` and `synthesizeSsml`, and the types take `''`. A combined code (`ja-en`, `es-pt-PT`) is not a language code: it throws `unknown-language-code` even when each part is in the map. The Rust WASM G2P adapter applies the same rule: a code outside the model's map throws `unknown-language-code` (`code` `UNSUPPORTED_LANGUAGE`) instead of going to a WASM build that would read it in a default language, and `""` is sent as no language (#1019 / #1399).
- Needs `@piper-plus/g2p` 0.5.1 (European Portuguese fixes, the Portuguese language codes, phoneme IDs in the training layout #1069). The `^0.5.0` range takes it, so the dependency stays `^0.5.0` and `package-lock.json` keeps 0.5.0 until it is on npm: a floor of `^0.5.1` would fail `npm ci` (`npm-publish.yml`, the Pages deploy) and `npm install` (bundle-size gate, SBOM) with `ETARGET` before the publish. **Publish order:** tag `wasm-g2p-v0.5.1` and let `g2p-wasm-ci.yml` publish `@piper-plus/g2p` first, then raise the range to `^0.5.1`, regenerate `package-lock.json` against the registry and the README importmap pin, and tag `npm-v*` for `piper-plus`.
- `TextChunker.split`, and so `synthesizeStreaming`, keeps a text that starts with `<speak` followed by Unicode White_Space, `>` or `/` (after any leading White_Space) as one chunk (#1080), as the other runtimes do. New export `isSsmlEnvelope` gives the rule. `<speak/>A. B.` and SSML read with `ssml: false` were split into sentences; `<speakers>` and a bare `<speak` stay plain text. SSML parsing follows the updated `@piper-plus/g2p` parser (strict numbers, 60 s per break, rate up to 5.0, size limit in code points, XML errors as in the Python parser).
- `PiperPlus.initialize()` runs the ORT warmup again: 2 inferences of 100 phoneme ids with scales 0.4 / 1.0 / 0.5 (`docs/spec/ort-session-contract.toml`), in the background after the model is loaded, and the first synthesis waits for them. The call was lost in #301, so `_runWarmup()` and the `WARMUP_*` constants were never used and the first synthesis paid the warmup cost. The new `warmup: false` option skips it, and so does `PIPER_PLUS_DISABLE_WARMUP=1` (`true` / `yes`) in Node. `bin/piper-cli.js` (the JSONL audio-parity tool) still runs no warmup.
- `AudioResult.timing` names PUA phonemes by their `pua.json` token (`ch`, `tone3`, `tʃ`, ...), as the other runtimes do; they came out as `U+E00E`, `U+E048`, ... (#1084). The timing converts frames with `audio.hop_size` from `config.json` (256 when missing or not positive) instead of 256 for every model.
- A model that declares the `prosody_features` input now always gets it, as in the Python runtime: the A1/A2/A3 rows the G2P gave each phoneme id, or zeros when there are none. `synthesizeStreaming` fed no prosody, so it failed with `input 'prosody_features' is missing in 'feeds'` on the 6-language models; it now feeds each sentence's rows. The warm-up run feeds zeros instead of failing quietly, and rows are no longer dropped when `config.json` has no `prosody_id_map`. Rows that do not match the phoneme ids are refused (`piper-plus: prosody_features: wrong-shape-time-dim`). The `StreamingTTSPipeline` type takes the type `phonemize` returns as a parameter (default `number[]`).
- `synthesizeStreaming` reads each sentence as `synthesize()` reads it, with the short-text handling (Strategy B scales, Strategy A padding and its trim for sentences under 15 ids, the EOS-region trim otherwise), as the Python runtime does for each streamed sentence. It ran the bare ids, so a short sentence in a stream sounded different from the same sentence through `synthesize()`. `synthesizeSsml`, and `synthesize()` of an SSML text, pass `speakerEmbedding` to every segment; the segments were read in the model's default voice, or failed when the model's `speaker_embedding` dimension is dynamic. Each SSML segment also gets the short-text handling, as in the Python runtime. `synthesizeStreaming` waits for the warm-up, refuses a `speakerEmbedding` that is not a `Float32Array` as `synthesize()` does, and ends every chunk with the new `sentenceSilence` option's seconds of silence (default 0.2, as the Python runtime's `sentence_silence`; `RangeError` when negative or not finite; pass `0` for the old chunks). `synthesizeWithVoiceCloning` trims as `synthesize()` does (durations-based padding trim and EOS-region trim, RMS only without durations) and builds its timing from the ids before padding, as `synthesize()` does. SSML follows the Python runtime: a `<break>` is rounded to samples with Python's round (half to even) instead of floored, the audio of an SSML document ends with `sentenceSilence` seconds of silence (default 0.2; pass `0` for the old output), and `synthesizeStreaming` reads an SSML text as one chunk instead of reading the tags as words.
- `synthesizeStreaming` without `options.language` detects each sentence's language from that sentence (#1422), so a sentence's phoneme ids and `lid` no longer depend on the rest of the input, as `[sentence_language]` in `docs/spec/streaming-api-contract.toml` requires of every runtime. It detected one language from the whole input and read every sentence in it: in `"こんにちは。 This is a pen."` the English sentence was read as Japanese with the Japanese `lid`. A given `options.language` still applies to every sentence, and SSML text is still one chunk.
- The synthesis methods (`synthesize`, `synthesizeStreaming`, `synthesizeSsml`, `synthesizeWithVoiceCloning`, `synthesizeFromReferenceAudio`) and the `piper-plus` Node CLI refuse a scale outside the range of `docs/spec/inference-input-contract.toml` `[scales]` (Issue #1084): `noiseScale` / `noiseW` in [0, 5] (0 stays valid and is deterministic), `lengthScale` in (0, 5], and no NaN or infinities. The check runs on the values after the `config.json` defaults are filled in, before any phonemizing or inference, and rejects with a `RangeError` whose message is `piper-plus: scales: <code> (<name>=<value>, expected <range>)` (`noise-scale-out-of-range`, `length-scale-out-of-range`, `noise-w-out-of-range`); the CLI writes it and exits 2. These values went to the model before: a `lengthScale` of 0 gave no audio and a negative one a broken graph. The SSML `<prosody rate>` product and the short-text scale reduction are not checked. A scale that is not a number (e.g. the string `"0.5"`) is refused too.
- `bin/piper-cli.js` checks a JSONL `language_id` against `config.json` for a model without `language_id_map` too: when `num_languages` is 2 or more, an id outside `[0, num_languages)` exits 2 with `piper-plus: language_id: out-of-range` before inference, as with a map (`docs/spec/cli-flag-contract.toml` `[language_resolution]`); it was fed as given and ended in an ONNX Runtime `Gather` error. The CLI runs onnxruntime-node at the error log level (`env.logLevel = "error"` before its first session, `logSeverityLevel: 3` for the session), so ONNX Runtime's warnings, such as `device_discovery.cc GetPciBusId` on some cloud VMs, no longer add a second line to an error on stderr. `--output-file /dev/stdout` (and `/dev/fd/1`, `/proc/self/fd/1`; `/dev/stderr`, `/dev/fd/2`, `/proc/self/fd/2` for stderr) writes to the stream without opening the path: on Linux, opening it failed with `ENXIO` when stdout was a socket, such as a Node `spawn` pipe. A WAV written to stdout is handed over before the CLI exits.
- `synthesize()` of plain text goes sentence by sentence (#1503), as the Python runtime's `PiperVoice.synthesize` and `synthesizeStreaming()` do (`[non_streaming]` in `docs/spec/streaming-api-contract.toml`): `TextChunker.split` gives the sentences, each is phonemized and inferred on its own (with its own short-text handling), and each sentence's audio is followed by `sentenceSilence` seconds of silence (trunc(sentenceSilence * sample rate) samples, default 0.2, the last sentence too; pass `0` for none), so the samples equal the `synthesizeStreaming()` chunks joined. It inferred the whole text once and added no silence, so a two-sentence text had another phoneme count and length than in Python and C++ (#1442). Without `options.language` each sentence's language is detected from that sentence. The `timing` shifts each sentence's entries by the samples before it, silences included (`[concatenation]` in `docs/spec/phoneme-timing-contract.toml`), and its `total_duration_ms` is the length of the returned audio. `toWav()` / `toBlob()` convert each sentence to int16 by the peak of its own model output before the trim (`32767 / max(0.01, peak)`, Python's `audio_float_to_int16` per sentence), with the sentence silences 0, so a quiet sentence next to a loud one is no longer scaled down; one sentence gets the WAV it had. A text of only whitespace gives empty audio. `synthesizeWithVoiceCloning()` and `synthesizeFromReferenceAudio()` read plain text the same way. SSML is still one unit.

### Removed

- Remove the eSpeak NG files left in the source tree (#997): `dist/espeak-ng/`, `dist/espeakng.js`, `dist/demo.js`, the eSpeak download/build scripts, `scripts/install-emscripten.sh`, and the `piper-espeak-*.html` demo pages. None of them was in the published package, so its contents do not change; a test now checks the `npm pack` file list for eSpeak files and references.

## [0.9.1] - 2026-11-13

### Fixed

- The README shipped with 0.9.0, which is the npm package page, still described 0.8.2: the update command installed `piper-plus@0.8.2`, the importmap loaded `piper-plus@0.8.2` and `@piper-plus/g2p@0.4.2`, and two notes called the 0.9.0 features unpublished. Readers who followed it got 0.8.2, which does not show the Tsukuyomi-chan usage notice. The README now names 0.9.1 and `@piper-plus/g2p` 0.5.0, and a test checks that the README pins the version in `package.json` and a `@piper-plus/g2p` version inside the dependency range. The code is the same as 0.9.0.

## [0.9.0] - 2026-11-13

### Added

- Add `SpeakerEncoder.initialize({ frontEnd: "kaldi-fbank" })`, which computes the zs-v1 CAM++ embedding the same way as the Python recipe (torchaudio Kaiser resampling to 16 kHz, 80-bin `kaldi.fbank`, mean subtraction, L2 normalization). Checked against torchaudio with a golden fixture. `initialize` also accepts `modelData` in place of `modelUrl`. The default `"mel"` front end is unchanged.
- Add `PiperPlus.findDroppedSymbols(text, { language })`, which lists the symbols the phonemizer produced but the model's phoneme table lacks. Encoding still drops them silently; this lets an app warn before synthesis. It also works with `@piper-plus/g2p` 0.4.2, whose `encode()` does not report them.
- Show the usage notice of the Tsukuyomi-chan model (credit `Piper Plus:つくよみちゃん` required, unofficial work, link to the terms) when it is used, as in the other runtimes (`docs/reference/model-resolution.md` section 9). `PiperPlus.initialize()` and `ModelManager.loadModel()` print it with `console.warn` once per page or process; the `piper-plus` bin prints it to stderr when the `--model` file is `tsukuyomi-chan-6lang-fp16.onnx` or `tsukuyomi.onnx`. The model is detected by the `tsukuyomi` / `tsukuyomi-chan` shortcuts, the repo id, a URL containing `/ayousanz/piper-plus-tsukuyomi-chan/`, or those file names. Hide it with the new `showModelNotice: false` option (`PiperPlus.initialize()` and the `ModelManager` constructor) or, in Node, `PIPER_PLUS_DISABLE_MODEL_NOTICE=1` (`true` / `yes` also work). `ModelManager.resolveUrls()` and `loadModel()` return the lines as `notice` (`null` for other models), and the new `getModelNotice(name)` and `MODEL_NOTICE_FOOTER` exports give them without printing.
- The GitHub Pages multilingual demo gains a zero-shot section: upload or record a reference clip, compute the embedding in the browser, and read text in six languages with the public zs-v1 base.

### Changed

- Depend on `@piper-plus/g2p` `^0.5.0` instead of `^0.4.2`. A caret range below 1.0 stays inside its minor version, so a fresh install kept 0.4.x and missed the 0.5.0 English, Chinese, French, CJK punctuation and control-character changes.
- Update the README installation and importmap examples and the demo to ONNX Runtime Web 1.31.1, the version the package is now tested with (was 1.30.0); the peer dependency stays `onnxruntime-web >=1.22.0`.

### Fixed

- **Control characters are stripped before a text is read**: `synthesize`, `synthesizeSsml`, `synthesizeWithVoiceCloning`, `synthesizeStreaming` and `findDroppedSymbols` (and so `synthesizeFromReferenceAudio`) apply the rule every runtime shares (`docs/spec/input-sanitize-contract.toml`) first, before SSML detection, the language detection and sentence splitting: `\n`, `\t` and `\r` stay, VT, FF and NEL become a space, every other control character is removed. A control character in front of `<speak>` made `synthesize` read the markup as words, one inside `och` hid Swedish from the language detection, and one inside a word split it. `synthesizeSsml` also strips each segment, because the SSML parser decodes character references such as `&#0;`. A text of only control characters now fails like an empty one ("text is required", or "ssmlText is required" from `synthesizeSsml`), and `synthesizeFromReferenceAudio` no longer encodes the reference for it. The rule is exported as `stripControlChars`.
- `ModelManager.resolveUrls()` / `loadModel()` and `PiperPlus.initialize()` accept every catalog key and alias of `test/model_resolution_vectors.json`, as the other runtimes do. `ja-tsukuyomi`, `css10-6lang`, `ja-css10` and the catalog keys (`ja_JP-tsukuyomi-chan-medium`, `ja_JP-css10-6lang-medium`, `multilingual-zero-shot-base-zs-v1`) were taken as HuggingFace repo names, and the API request failed. Catalog names, including the repo ids `ayousanz/piper-plus-tsukuyomi-chan` and `ayousanz/piper-plus-css10-ja-6lang`, now resolve to the catalog's ONNX and `config.json` without querying the HuggingFace API. The cache key is still the repo id, so models already cached stay valid. Other HuggingFace repo names are resolved through the API as before.
- `SpeakerEncoder` with `frontEnd: "kaldi-fbank"` creates its `onnxruntime-web` session with `graphOptimizationLevel: "disabled"` (#915). With onnxruntime 1.24 to 1.28, which the peer range allows, the optimized CAM++ graph gives an embedding at cosine 0.998 to 0.9998 to the Python recipe instead of 1.0. The `"mel"` front end keeps `"all"`.
- `piper-plus` bin (`bin/piper-cli.js`, the Node CLI for `--json-input`): apply the same short-text handling and Issue #499 EOS-region trim as `PiperPlus.synthesize()`. The bin wrote the raw decoder output, 1,536 samples (6 frames) longer than the other runtimes for the parity fixture. The helpers moved to `src/short-text.js`; `src/index.js` re-exports them, so the public API is unchanged.
- Chinese text with digits or Latin words, for models with zh and en: read them with the English G2P instead of character by character (#847). `123` became `1 2 3` because the Rust WASM G2P had no English dictionary; it now gets the CMU dictionary of `@piper-plus/g2p` on the first Chinese request. With an `@piper-plus/g2p` that has no `loadCmuDict` (up to the 0.4.2 release on npm), a warning is logged and the old reading is kept.
- Streaming (`synthesizeStreaming`): do not end a chunk at a full stop between two digits (`3.14`) or inside `e.g.` / `i.e.` (#831). The pieces were phonemized separately and read differently from the whole sentence.
- Text with a language is phonemized by the bundled Rust WASM G2P as in Python: the text is split by script and its Latin-script parts are read as that language, so English words inside Chinese text are read in Mandarin through the ZH-EN loanword table instead of being passed to the Chinese phonemizer as raw letters. Japanese text still goes whole to OpenJTalk.
- French in the bundled Rust WASM G2P: an elision clitic (`l'` `d'` `j'` `qu'` ..., straight or typographic apostrophe) is read together with the rest of the word, so `c'est` is `s ɛ s`, and a liaison trigger (`les`, `nous`, `est`, ...) ends with its linking consonant before a word starting with a vowel or h + vowel, as in Python (#822).
- CJK punctuation (、。，！？「」 ...) and fullwidth ASCII symbols belong to no language in the bundled Rust WASM G2P (#823). A Chinese sentence in a model with `ja` lost its `，` and `。`, which were put in a Japanese segment; in a Latin-script segment they are now rewritten as ASCII before G2P.

### Security

- `model: "base"` / `"zero-shot-base-zs-v1"` now checks the downloaded `base.onnx` against its pinned SHA-256. The published `base.onnx.json` has no `sha256`, so the file was previously not verified.

## [0.8.2] - 2026-10-23

### Added

- Add `base` and `zero-shot-base-zs-v1` registry aliases for the public experimental Zero-Shot bundle at revision `3620ed788667cb76f08bd6cf2db8152c1f4c8bd1`. Resolve its nested `releases/zs-v1/base.onnx` and matching `base.onnx.json` pair with revision-isolated cache keys; this records browser download resolution and does not claim browser synthesis or quality validation.
- Check CDN delivery in CI. `npm run check:cdn` fails when the README or the demo loads a package from a CDN that refuses one of its files (jsDelivr: over 50 MB). `npm run test:real-cdn` runs the README importmap against the real CDNs and checks that Japanese audio is not cut short; it runs in required PR CI and again after `npm publish`. The browser tests now also check Japanese and Chinese audio length, cover a failed G2P WASM fetch, and fail on the WASM load-failure warning.

### Changed

- Fail loudly when the Rust WASM phonemizer cannot be loaded. `initialize()` now rejects if the model has no language other than Japanese and Chinese; otherwise `synthesize()` rejects for Japanese or Chinese text (explicit or auto-detected) instead of routing it to the JS fallback, which produced almost no audio. Other languages keep working with a warning, as before.

### Fixed

- Load `piper-plus` from unpkg in the README importmap example. jsDelivr refuses files over 50 MB, so the bundled G2P WASM (about 60 MB) returned 403 and Japanese text produced almost no audio. The browser test now also routes unpkg and fails if `piper-plus` is loaded from jsDelivr.
- Route English to the JS G2P even when the Rust WASM bundle loads for Japanese or Chinese. The WASM bundle has no English dictionary and spelled words out letter by letter.
- Regenerate the bundled `pinyin_single.json` / `pinyin_phrases.json` with numeric tones (`ni3`). The previous files carried tone marks (`nǐ`), which the WASM parser read as tone 5 with a broken final.

## [0.8.1] - 2026-10-08

### Changed

- Update the README installation and importmap examples and the demo to ONNX Runtime Web 1.30.0, the version the package is tested with; the peer dependency stays `onnxruntime-web >=1.22.0`. `npm run check:browser-runtime` fails in PR CI and pre-commit when an example or the demo drifts from that pin.

## [0.8.0] - 2026-10-06

### Changed

- Require ONNX Runtime Web >=1.22.0 for public input metadata; update the demo and README importmap accordingly.

### Fixed

- Include both Chinese pinyin dictionaries in the npm tarball; previous versions requested missing assets and silently fell back to character passthrough.
- Align phoneme timing with real audio length using ceil quantization, skip PAD/BOS/EOS, use deterministic reverse mappings, and unify subtitle millisecond rounding.
- Read speaker embedding dimensions and mask ranks from the ONNX graph instead of sending fixed 192-dimensional embeddings and rank-1 masks (#760). Reject invalid embeddings with explicit errors.

### Added

- Verify the exact packed npm distribution in a clean installation with real multilingual synthesis, README examples, and browser playback before publication and in required PR CI.
- Mandatory PR tests with tiny real ORT Web graphs on 1.22.0 and 1.30.0, plus Chromium synthesis/playback tests using pinned CSS10 and Tsukuyomi models.

## [0.7.0] - 2026-08-28

### Added

#### SSML 合成統合 (synthesize 側)

`@piper-plus/g2p` の SSML パーサーを高位 API に統合。Python/Rust/Go/C# と同等の synthesize-side iteration を WASM/JS でも提供。

**新規 API:**

- `PiperPlus.synthesizeSsml(ssmlText, options)` — SSML 入力をセグメント単位で iterate、`<prosody rate>` を `length_scale` に適用、`<break>` で silence 挿入、全 chunk を連結して `AudioResult` を返す
- `PiperPlus.synthesize(text)` が `<speak` で始まる入力を自動検知して `synthesizeSsml` に dispatch (opt-out: `{ ssml: false }`)
- 高位エクスポート: `isSsml`, `parseSsml`, `SsmlParser` (`@piper-plus/g2p` からの re-export)

**仕様:** `docs/spec/ssml-contract.toml` (`applies_to` に `"wasm"` を追加、status table を ✓ に更新)。`tests/fixtures/ssml/contract.json` と byte-for-byte 互換。

**テスト:** `test/js/test-piper-plus-ssml.js` (23 件): re-export 確認 / `synthesize()` 自動 dispatch / segment iteration / `length_scale` 適用 / silence 挿入 / fixture parity。

#### Speaker Encoder synthesize 統合 (#478)

参照音声から話者埋め込みを作り、そのまま合成に流せる高位 API をブラウザ側に追加。CLI の `--reference-audio` + `--speaker-encoder-model` に相当する経路が JS だけで完結する。

**新規 API:**

- `PiperPlus.synthesizeFromReferenceAudio({ text, referenceWav, encoder })` — 参照 WAV をエンコードし、得られた埋め込みを `synthesize()` に `speakerEmbedding` として渡す
- `synthesize(text, { speakerEmbedding })` — `SynthesizeOptions` に `speakerEmbedding` を追加
- 型: `SynthesizeFromReferenceAudioParams`

#### CLI エントリポイント

- `package.json` に `bin` を追加 (`piper-plus` → `bin/piper-cli.js`)。インストールすると `node_modules/.bin/piper-plus` が生え、グローバルインストールでは `piper-plus` コマンドが作られる
- **注意:** PyPI 版 `piper-plus` の console script と同名。両方をグローバルに入れている場合は PATH 上で衝突しうる

#### その他の公開 API 追加

- `trimEosRegion` — EOS 領域トリムを Rust / Go / C# / C++ とそろえた (#507)
- ORT ウォームアップ定数 8 種 (`WARMUP_BOS_TOKEN` / `WARMUP_EOS_TOKEN` / `WARMUP_DEFAULT_RUNS` / `WARMUP_DUMMY_PHONEME` / `WARMUP_LENGTH_SCALE` / `WARMUP_NOISE_SCALE` / `WARMUP_NOISE_W` / `WARMUP_PHONEME_LENGTH`) — `docs/spec/ort-session-contract.toml` の値をコードから参照可能に
- `RustWasmAdapter.create()` の `options.jaDict` — `ja-external` / `multilingual-external` variant 向けに外部 JA 辞書を opt-in で投入する (#640)。取得 → SHA-256 検証 → 投入の順で適用し、既定 URL は持たない
- `RustWasmAdapter#japaneseDictionaryStatus` — 上記の結果を `"not-requested"` / `"unsupported"` / `"loaded"` / `"failed"` で公開 (#640)

### Deprecated

- `PiperPlus.synthesizeWithVoiceCloning(text, speakerEmbedding, options)` — `synthesize(text, { speakerEmbedding })` に置き換え。後方互換のため残しており、削除は将来のメジャーリリースで行う (#478)

### Removed

- `exports` から `./wasm/ja` と `./wasm/ja-lite` を削除 (#640)。この 2 つは #301 で宣言されて以来どの公開版でも実体 0 ファイルで、0.6.0 の tarball でも `require.resolve` が `MODULE_NOT_FOUND` になる状態だった。依存できた利用者は存在しないため実質的な破壊的変更ではない

### Fixed

- `files` に `bin/**/*.js` を追加。これがないと `bin` で宣言した CLI が tarball に入らない (#640)

## [0.6.0] - 2026-05-04

### Added

#### Phoneme Timing 機能 (新規モジュール)

ブラウザ上で完全動作する phoneme timing 出力機能を追加。VITS Duration Predictor から音素ごとの timing を抽出し、リップシンク・字幕生成・カラオケアプリケーションで使用可能。

**新規モジュール:**

- `src/timing.js` — `durationsToTiming`, `timingToJson`, `timingToJsonCompact`, `timingToTsv`, `timingToSrt`, `buildPhonemeIdToTokenMap`, `DEFAULT_HOP_LENGTH`
- メインエクスポート + `./timing` サブパスエクスポート両対応

**AudioResult 拡張:**

- `timing` プロパティ (TimingResult | null、deep frozen で immutable)
- `hasTimingInfo` プロパティ (boolean)
- 後方互換: 2 引数コンストラクタ `new AudioResult(samples, sampleRate)` も動作

**PiperPlus 拡張:**

- `_infer()` の戻り値型を `Float32Array` → `{ audio: Float32Array, durations: Float32Array | null }` に変更
- `synthesize()` / `synthesizeWithVoiceCloning()` で AudioResult に timing を伝搬
- `synthesizeStreaming()` は引き続き Float32Array チャンクを返す (timing は streaming パスでは捨てられる - intentional)
- `_createTiming()`, `_getPhonemeIdToTokenMap()` 内部 helper 追加 (phoneme_id_map 逆引き、PUA 対応、length alignment)

**バリデーション:**

- `sampleRate` / `hopLength` の `NaN` / `Infinity` チェック → `TypeError`
- `phonemeTokens` 長さ不一致 → `RangeError`
- 負の duration は警告ログ付きで 0 にクランプ

**TypeScript 型定義:**

- `PhonemeTimingInfo`, `TimingResult` インターフェース
- `AudioResult` の `timing` / `hasTimingInfo` プロパティ
- 全 timing 関数の JSDoc + `@example` + `@throws` 完備

**互換性:**

- Rust/Go/C++/C#/Python と byte-for-byte 互換 (`(hop_length / sample_rate) * 1000` 計算式統一)
- 既存 `AudioResult` / `synthesize()` API は完全な後方互換

**テスト追加 (+90 件以上):**

- `test/js/test-phoneme-timing.js` (66 テスト): 計算精度、エッジケース、SRT、buildPhonemeIdToTokenMap、validation、performance
- `test/js/test-audio-result-timing.js` (18 テスト): timing プロパティ、deep freeze immutability
- `test/js/test-piper-plus-timing.js` (22 テスト): E2E 統合、length alignment、cache、streaming/voice cloning パス

**README.npm.md:**

- "Phoneme Timing for Lip-Sync & Subtitles" セクション追加
- Viseme マッピング例
- Output format リファレンス

## [0.4.0] - 2026-04-12

### Breaking Changes

- **@piper-plus/g2p dependency**: Updated from `^0.2.0` to `^0.3.0`. The `@piper-plus/g2p` package removed `voiceData` from its API (see `@piper-plus/g2p` CHANGELOG for details).

### Changed

- Bumped `@piper-plus/g2p` dependency to `^0.3.0`

## [0.3.1] - 2026-04-08

### Changed

- Documentation: README.md でのバージョン表記を npm 公開状況に合わせて更新 (#330)
- 内部依存関係の minor 整理 (テストランナーは 376 passed を維持)

### Fixed

- パッケージ構成の軽微な修正 (npm publish 後の patch バージョン)

## [0.3.0] - 2026-04-07

### Breaking Changes

- **WASM ABI**: `_openjtalk_initialize()` now takes 1 parameter (dictionary path only). The voice path parameter has been removed.
- **HTS voice dependency removed**: `.htsvoice` files are no longer downloaded, cached, or referenced. The phonemization pipeline operates in dictionary-only mode.

### Removed

- HTS voice file support: all voice-related download, caching, and initialization logic
- `voice` parameter from `_openjtalk_initialize()` WASM export
- Voice file checks in `verify-build.sh`

### Added

- Build verification checks: voice file absence check, WASM binary size regression check
- Contract tests verifying voice-free initialization

## [0.2.0] - 2026-04-02

### Changed

- Phonemization backend: Emscripten OpenJTalk C WASM replaced with Rust jpreprocess WASM (wasm-bindgen)
- Dictionary delivery: separate download (~20MB tar.gz) replaced with WASM-bundled NAIST-JDIC (~19MB gzip total)
- IndexedDB usage: ~103MB (dictionary cache) reduced to 0 (models only via ModelManager)
- Initialization time: 3-5s (fetch + decompress + IndexedDB + Emscripten FS) reduced to 0.3-1s (single WASM load)
- `SimpleUnifiedPhonemizer.initialize()` now accepts `PhonemizerInitConfig` with `configJson` (model config.json string)
- WASM loading uses `WebAssembly.compileStreaming()` with automatic `arrayBuffer` fallback for older browsers
- Phoneme IDs returned as `Int32Array` (was `BigInt64Array` internally in Rust; downcast to i32 for JS ergonomics)

### Added

- `WasmPhonemizer` class: low-level Rust WASM phonemizer with bundled dictionary, exposed via wasm-bindgen
- `WasmPhonemizeResult` type: structured result with `phoneme_ids` (Int32Array), `prosody_features` (Int32Array), `phoneme_count`
- Structured error code: `WASM_RUNTIME_ERROR` (.code property on Error) for WebAssembly runtime errors
- WASM error boundary: `_callWasm()` wrapper converts `WebAssembly.RuntimeError` into tagged JS errors
- Input validation: 100K character limit enforced before WASM invocation
- Initialization race condition protection: concurrent `initialize()` calls share a single promise
- 30-second WASM initialization timeout with clear error message
- `console_error_panic_hook` integration: Rust panics display full stack traces in browser console
- Language hint parameter on `WasmPhonemizer.phonemize()`: logs `console.warn` when auto-detection disagrees
- `WasmPhonemizer.detect_language()`: language auto-detection via Rust
- `WasmPhonemizer.get_supported_languages()`: returns languages from model's `language_id_map`
- `get_api_version()`: returns WASM module version (from Cargo.toml at build time)
- Per-language Cargo feature gates: build JA-only or any subset (`--no-default-features --features ja`)
- wasm-bindgen-test suite (16 tests) for Rust WASM module
- Feature flag CI: 4 feature combinations tested in `.github/workflows/wasm-build.yml`
- `[profile.wasm-release]` in workspace Cargo.toml: `opt-level = 'z'`, LTO, single codegen unit, panic = abort, strip

### Removed

- `DictManager` class and all dictionary download/cache logic (dict-manager.js)
- `japanese_phoneme_extract.js` — JS-side fullcontext label parsing (now handled by Rust)
- eSpeak-ng integration: `ESpeakPhonemeExtractor`, `espeak_phonemizer`, `unified_api.js`
- OpenJTalk C WASM files: `dist/openjtalk.js`, `dist/openjtalk.wasm`, `dist/load-dictionary.js`
- Legacy wrapper: `openjtalk_wrapper.js`, `api.js` (ccall-based)
- DictManager test files and helpers (`test-dict-manager*.js`, `dict-mock.js`)
- SHA-256 dictionary verification logic
- Emscripten virtual filesystem (FS) dictionary/voice file management
- HTS voice file download and caching (voice no longer needed for phonemization)

### Fixed

- Question marker phonemization: `?` (general), `?!` (emphatic), `?.` (declarative), `?~` (confirmation) now correctly mapped via Rust `get_question_type()` (v0.1.x always mapped to declarative `$`)
- PUA character mapping: complete 96-entry coverage including U+E016-E018 (question markers) that were missing in v0.1.x
- Prosody feature extraction: A1/A2/A3 values from fullcontext labels now returned alongside phoneme IDs via Rust `labels_to_tokens_with_prosody()`
- Non-JA language phoneme ID double-mapping bug

## [0.1.1] - 2026-03-01

### Added

- Initial public release with Emscripten OpenJTalk WASM
- Japanese phonemization via OpenJTalk C compiled to Emscripten WASM
- English phonemization via SimpleEnglishPhonemizer (rule-based)
- Character-based fallback for zh, ko, es, fr, pt, sv
- DictManager: dictionary download with SHA-256 verification, gzip decompression, IndexedDB caching
- PiperPlus high-level API: initialize, synthesize, dispose
- AudioResult: play, toBlob, toWav, download
- ModelManager: HuggingFace model download with IndexedDB caching
- WebGPU session manager with WASM fallback
- Streaming synthesis pipeline
- TypeScript type definitions

[Unreleased]: https://github.com/ayutaz/piper-plus/compare/npm-v0.9.0...HEAD
[0.9.0]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.9.0
[0.8.2]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.8.2
[0.8.1]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.8.1
[0.8.0]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.8.0
[0.7.0]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.7.0
[0.6.0]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.6.0
[0.3.1]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.3.1
[0.3.0]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.3.0
[0.1.1]: https://github.com/ayutaz/piper-plus/releases/tag/npm-v0.1.1
