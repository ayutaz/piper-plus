# piper-plus

[![npm version](https://img.shields.io/npm/v/piper-plus)](https://www.npmjs.com/package/piper-plus)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Browser-based multilingual neural TTS powered by VITS. No server required.

## Why piper-plus?

piper-plus is built for projects that need high-quality multilingual TTS in the browser -- particularly Japanese. Unlike packages that rely on espeak-ng (GPL-licensed, limited Japanese prosody), piper-plus ships its own rule-based G2P for each language, with a full OpenJTalk-based phonemizer for Japanese that handles pitch accent and prosody correctly. The entire stack is MIT-licensed with no GPL dependencies.

| Feature | piper-plus | kokoro-js | @mintplex-labs/piper-tts-web |
|---------|-----------|-----------|------------------------------|
| License | MIT | Apache 2.0 | MIT |
| Japanese G2P | OpenJTalk (prosody, accent) | espeak-ng (limited) | espeak-ng |
| Languages | 8 (JA/EN/ZH/KO/ES/FR/PT/SV) | Multiple (English-optimized) | Depends on Piper model |
| espeak-ng dependency | None (GPL-free) | Required | Required |
| Custom G2P per language | Yes (rule-based) | No | No |
| Browser-only (no server) | Yes | Yes | Yes |

## Features

- **8 languages** -- Japanese, English, Chinese, Korean, Spanish, French, Portuguese, and Swedish
- **Runs entirely in the browser** -- WebAssembly + ONNX Runtime Web, no backend needed
- **No server or API key required** -- all processing happens client-side
- **Streaming synthesis** -- sentence-by-sentence generation with chunk callbacks
- **WebGPU acceleration** -- automatic fallback to WASM when WebGPU is unavailable
- **IndexedDB caching** -- models are cached after the first download
- **Bundled Japanese dictionary** -- NAIST-JDIC compiled into WASM binary (~19MB gzip), no separate download
- **Structured error codes** -- errors carry a `.code` property for programmatic handling
- **Bundled WASM and Japanese dictionary** -- voice models are downloaded on demand from HuggingFace

## Install

```bash
npm install piper-plus onnxruntime-web
```

`onnxruntime-web` is a peer dependency and must be installed alongside `piper-plus`.

Since version 0.8.2, `piper-plus` requires ONNX Runtime Web 1.22.0 or later. Speaker embedding
dimensions and mask shapes are read from the loaded model's public input
metadata. ONNX Runtime Web 1.21 does not provide this API.

To update an existing installation:

```bash
npm install piper-plus@0.9.1 onnxruntime-web@1.31.1
```

For importmap users, update both CDN URLs as shown below.

## Quick Start

### importmap (No Bundler)

```html
<script type="importmap">
{
  "imports": {
    "piper-plus": "https://unpkg.com/piper-plus@0.9.1/src/index.js",
    "@piper-plus/g2p": "https://cdn.jsdelivr.net/npm/@piper-plus/g2p@0.5.0/src/index.js",
    "onnxruntime-web": "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.mjs"
  }
}
</script>
<script type="module">
  import { PiperPlus } from "piper-plus";
  import * as ort from "onnxruntime-web";
  const piper = await PiperPlus.initialize({ model: "tsukuyomi", ort });
  const audio = await piper.synthesize("Hello, world!");
  await audio.play();
</script>
```

Load `piper-plus` from unpkg, not jsDelivr. The package loads its G2P WASM
(`dist/rust-wasm/piper_plus_wasm_bg.wasm`, about 60 MB) relative to
`src/index.js`, and jsDelivr does not serve files larger than 50 MB.

### Basic Usage

```javascript
import { PiperPlus } from "piper-plus";
import * as ort from "onnxruntime-web";

// Initialize (downloads and caches model automatically; dictionary is bundled in WASM)
const tts = await PiperPlus.initialize({
  model: "ayousanz/piper-plus-tsukuyomi-chan",
  ort,
});

// Synthesize speech
const audio = await tts.synthesize("Hello, how are you today?", {
  language: "en",
});

// Play through the browser's audio output
await audio.play();

// Clean up when done
tts.dispose();
```

### Streaming Synthesis

For long texts, streaming mode splits the input into sentences and delivers audio chunks as they are generated:

```javascript
const tts = await PiperPlus.initialize({
  model: "ayousanz/piper-plus-tsukuyomi-chan",
  ort,
});

await tts.synthesizeStreaming(
  "This is a long paragraph. It will be split into sentences. Each sentence is synthesized separately.",
  {
    language: "en",
    onChunk: (audioChunk) => {
      // audioChunk is a Float32Array of PCM samples
      console.log(`Received ${audioChunk.length} samples`);
    },
  }
);
```

### Language Selection

Pass a `language` option to select the target language, or omit it for automatic detection (Japanese and Chinese are detected by character ranges; Latin-script languages default to English):

```javascript
// Japanese (auto-detected from Kana characters)
await tts.synthesize("こんにちは、今日は良い天気ですね。");

// English (explicit)
await tts.synthesize("Good morning!", { language: "en" });

// Chinese (auto-detected from CJK characters without Kana)
await tts.synthesize("你好，今天天气很好。");

// Spanish (must be specified explicitly)
await tts.synthesize("Hola, buenos dias.", { language: "es" });

// European Portuguese ("pt" / "pt-BR" / "pt-br" read Brazilian Portuguese)
await tts.synthesize("Boa noite.", { language: "pt-PT" });
```

The Portuguese codes `pt` / `pt-BR` / `pt-br` / `pt-PT` / `pt-pt` all use the model's `pt` language id; the code picks the dialect. A code the model's `language_id_map` does not hold is rejected with `piper-plus: language_id: unknown-language-code (...)`, which lists the codes the model takes. A model without `language_id_map` (or with an empty `{}`) rejects a code no G2P of the package reads (such as `xx`, or a combination such as `ja-en`) with the same `unknown-language-code` error, an openjtalk model included, and for any other code warns once and reads the text with the given code. Such a model reads the default languages of its `phoneme_type` but Japanese, which needs the Rust WASM G2P that is loaded only for a model whose map holds `ja` or `zh`: English, Chinese, Spanish, French and Portuguese for `multilingual` (or no `phoneme_type`), English alone for `bilingual`, whatever the config's `language` block (such as `language.code` `en_GB`) says. Swedish is not among them, so a word such as `och` is not detected as Swedish; the code `sv` reads the text with the Swedish rules on a `multilingual` model, and on a `bilingual` model a code outside its languages (`sv`, `es`, ...) reads Latin-script text in English. `language: ""` is the same as leaving `language` out (auto-detection), and a combined code such as `ja-en` is rejected like any code the model lacks.

### Progress Tracking

Monitor download progress during initialization:

```javascript
const tts = await PiperPlus.initialize({
  model: "ayousanz/piper-plus-tsukuyomi-chan",
  ort,
  onProgress: ({ stage, progress, message }) => {
    console.log(`[${stage}] ${Math.round(progress * 100)}% - ${message}`);
  },
});
```

## Phoneme Timing (Lip-sync, subtitles, karaoke)

`piper-plus` can extract precise phoneme-level timing from the VITS duration
predictor. This enables lip-sync animation, subtitle generation, karaoke-style
text highlighting, and phoneme-level analytics — all entirely in the browser.

### Basic usage

```javascript
import { PiperPlus } from 'piper-plus';

const piper = await PiperPlus.initialize({ model: 'tsukuyomi' });
const result = await piper.synthesize('こんにちは');

if (result.hasTimingInfo) {
  for (const p of result.timing.phonemes) {
    console.log(
      `${p.phoneme}: ${p.start_ms.toFixed(1)} → ${p.end_ms.toFixed(1)} ms`,
    );
  }
  console.log(`Total: ${result.timing.total_duration_ms.toFixed(1)} ms`);
}
```

Example output:

```text
^: 0.0 → 58.0 ms
k: 58.0 → 150.8 ms
o: 150.8 → 290.0 ms
N: 290.0 → 406.0 ms
n: 406.0 → 487.2 ms
i: 487.2 → 591.6 ms
ch: 591.6 → 661.2 ms
i: 661.2 → 788.8 ms
w: 788.8 → 881.6 ms
a: 881.6 → 1044.0 ms
$: 1044.0 → 1102.0 ms
Total: 1102.0 ms
```

### Output formats

piper-plus provides four serialization helpers compatible with
Rust/Go/Python/C#/C++ runtimes (byte-for-byte output):

```javascript
import {
  timingToJson,         // Pretty-printed JSON
  timingToJsonCompact,  // Single-line JSON
  timingToTsv,          // Tab-separated values with header
  timingToSrt,          // SubRip subtitle format
} from 'piper-plus';

const jsonStr = timingToJson(result.timing);
const tsvStr = timingToTsv(result.timing);
const srtStr = timingToSrt(result.timing);
```

**SRT output** can be saved alongside the audio for playback in media players:

```text
1
00:00:00,000 --> 00:00:00,058
^

2
00:00:00,058 --> 00:00:00,151
k

3
00:00:00,151 --> 00:00:00,290
o
...
```

### Lip-sync example (Viseme mapping)

```javascript
// Japanese phoneme → simplified viseme (mouth shape)
const PHONEME_TO_VISEME = {
  a: 'A', i: 'I', u: 'U', e: 'E', o: 'O',
  k: 'K', g: 'K',
  s: 'S', sh: 'S', z: 'S',
  t: 'T', d: 'T', ts: 'T', ch: 'T',
  n: 'N', N: 'N',
  m: 'M', b: 'M', p: 'M',
  w: 'W', y: 'Y',
  h: 'H', f: 'H',
  r: 'R',
  '^': 'SILENT', $: 'SILENT', _: 'SILENT',
};

function playLipSync(result) {
  if (!result.hasTimingInfo) return;

  const startAt = performance.now();
  for (const p of result.timing.phonemes) {
    const delay = p.start_ms - (performance.now() - startAt);
    setTimeout(() => {
      const viseme = PHONEME_TO_VISEME[p.phoneme] ?? 'SILENT';
      updateMouthShape(viseme); // your animation function
    }, Math.max(0, delay));
  }
}

const result = await piper.synthesize('こんにちは');
await result.play();
playLipSync(result);
```

### Manual timing extraction

If you already have a `durations` tensor from another source, use
`durationsToTiming` directly:

```javascript
import { durationsToTiming } from 'piper-plus';

const durations = new Float32Array([10, 15, 12, 8]); // frame counts
const sampleRate = 22050;
const hopLength = 256; // VITS default
const tokens = ['a', 'e', 'i', 'o']; // optional; defaults to ph_0, ph_1, ...

const timing = durationsToTiming(durations, sampleRate, hopLength, tokens);
```

### API reference

| Export | Description |
|---|---|
| `AudioResult.timing` | `TimingResult \| null` |
| `AudioResult.hasTimingInfo` | `boolean` |
| `durationsToTiming(durations, sampleRate, hopLength?, phonemeTokens?)` | Convert frame counts to `TimingResult` |
| `timingToJson(result)` | Pretty-printed JSON string |
| `timingToJsonCompact(result)` | Single-line JSON string |
| `timingToTsv(result)` | TSV with header line |
| `timingToSrt(result)` | SubRip subtitle format |
| `buildPhonemeIdToTokenMap(phonemeIdMap, puaToMultiChar?)` | Reverse map from phoneme ID to token string |
| `DEFAULT_HOP_LENGTH` | `256` (VITS default) |

> **Note**: Field names use `snake_case` (`start_ms`, `end_ms`, `duration_ms`,
> `total_duration_ms`, `sample_rate`) to maintain byte-for-byte JSON
> compatibility with the Rust / Go / Python / C# / C++ runtimes.

## API Reference

### `PiperPlus.initialize(options)`

Static async factory that downloads (and caches) the ONNX model and config, then creates an ONNX inference session and initializes the Rust WASM phonemizer. The Japanese dictionary (NAIST-JDIC) is bundled in the WASM binary and requires no separate download.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `model` | `string` | -- | **Required.** HuggingFace repo name (e.g. `"ayousanz/piper-plus-tsukuyomi-chan"`), registry shortcut (e.g. `"tsukuyomi"`), or direct URL to an ONNX file. |
| `ort` | `object` | `globalThis.ort` | `onnxruntime-web` module instance. |
| `onProgress` | `function` | -- | Callback receiving `{ stage, progress, message }`. |
| `showModelNotice` | `boolean` | `true` | Print the usage notice of models with terms (Tsukuyomi-chan) with `console.warn`, once per page. |

Returns `Promise<PiperPlus>`.

Japanese and Chinese need the Rust WASM phonemizer. If it fails to load (for
example, the WASM file is not reachable), `initialize()` rejects when the model
has no other language. Otherwise it logs a warning and keeps the remaining
languages, and `synthesize()` rejects for Japanese or Chinese text instead of
returning near-silent audio.

### `tts.synthesize(text, options?)`

Synthesize speech from text. Plain text is split into sentences (the rules of `TextChunker.split`) and each sentence is phonemized and synthesized on its own, as `synthesizeStreaming()` does and as the Python runtime's `PiperVoice.synthesize` does: the returned samples are the `synthesizeStreaming()` chunks joined, each sentence's audio followed by `sentenceSilence` seconds of silence (the last sentence too). The `timing` shifts each sentence's entries by the samples before it, silences included, and its `total_duration_ms` is the length of the returned audio. `toWav()` converts each sentence to int16 by the peak of its own model output, as the Python runtime does, and the silences are 0. An SSML text is one unit (`synthesizeSsml()`). `synthesizeWithVoiceCloning()` and `synthesizeFromReferenceAudio()` read plain text the same way.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `language` | `string` | auto-detect | `'ja'` \| `'en'` \| `'zh'` \| `'ko'` \| `'es'` \| `'fr'` \| `'pt'` \| `'sv'` |
| `noiseScale` | `number` | config, else `0.4` | Controls voice variation. In [0, 5]; 0 is deterministic. |
| `lengthScale` | `number` | config, else `1.0` | Controls speech speed (lower = faster). In (0, 5]. |
| `noiseW` | `number` | config, else `0.5` | Controls phoneme duration variation. In [0, 5]; 0 is deterministic. |
| `sentenceSilence` | `number` | `0.2` | Seconds of silence after every sentence (trunc(sentenceSilence * sample rate) samples); `0` adds none. A negative or non-finite value is a `RangeError`. |
| `speakerEmbedding` | `Float32Array` | -- | Pre-computed speaker embedding for voice cloning. Its length must equal the model's `speaker_embedding` width (zs-v1: 192); any other length fails with `piper-plus: speaker_embedding: wrong-dim`, and a value that is not a `Float32Array` with a `TypeError` starting with `piper-plus: speaker_embedding: wrong-dtype`. |

Returns `Promise<AudioResult>`.

A scale you leave out comes from the `inference` section of the model's `config.json` (`noise_scale`, `length_scale`, `noise_w`, or the legacy `noise_scale_w`), and from `0.4` / `1.0` / `0.5` when the config has none. A value you pass always wins, even when it equals the fallback. `synthesizeStreaming()`, `synthesizeSsml()` and the voice-cloning methods resolve the scales the same way.

Every synthesis method checks the three scales, after those defaults are filled in and before any inference, and rejects a value outside its range (NaN and infinities included) with a `RangeError` such as `piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])`. The `piper-plus` Node CLI exits 1 with the same message for `--noise-scale` / `--length-scale` / `--noise-w`.

`PiperPlus.initialize()` also checks two `config.json` keys when it loads the voice. `phoneme_type` must be `multilingual` (the default when absent), `bilingual` or `openjtalk` (a Japanese-only model: every text, Latin letters and digits included, is read by the Japanese phonemizer of the Rust WASM G2P whatever `language` you pass); any other value (`espeak`, `text`, another case, an empty string) fails with `piper-plus: config: unsupported-phoneme-type`. The `speaker_embedding` width is resolved at the same time, as the next paragraph describes.

The ONNX inputs follow the loaded model's graph, not `config.json`: `sid` (speaker 0) and `lid` (the language's `language_id_map` entry, every Portuguese code taking the entry of `pt`, or 0 without a language, as in the warmup) are fed whenever the model declares them. A model that declares `speaker_embedding` gets zeros of its width when no `speakerEmbedding` is given, and `speaker_embedding_mask` is fed only when the model declares it. The width is resolved when the voice is loaded: the model's fixed width, checked against the optional top-level `speaker_embedding_dim` in `config.json` (`piper-plus: speaker_embedding: config-dim-mismatch` when they differ, `invalid-config-dim` when it is not a positive integer, including a non-integer literal such as `192.0` in the `config.json` text; a config object built in code is checked as a number); a model that declares a dynamic width takes `speaker_embedding_dim`, and without it `PiperPlus.initialize()` fails with `piper-plus: speaker_embedding: dim-unknown` (no width such as 192 is assumed). The Node CLI fails the model load with the same line and exit code 1. A `speakerEmbedding` whose length is not that width is rejected before inference with an `Error` whose message starts with `piper-plus: speaker_embedding: wrong-dim`, and one that holds NaN or an infinity with a `TypeError` starting with `piper-plus: speaker_embedding: wrong-dtype`. A model that does not declare `speaker_embedding` does not use a given `speakerEmbedding` (a console warning, once per instance; not an error). The audio is read from the `output` tensor: a model whose `output` is not float32, such as an export with an FP16 output, is rejected with an `Error` whose message starts with `piper-plus: output: wrong-dtype`, and a model without an output named `output` with `piper-plus: output: missing`. A `durations` output that is not float32 is ignored (no timing, no duration-based trim) with a `piper-plus: durations: wrong-dtype` warning. The Node CLI writes each error as one stderr line starting with `piper-plus:` and a space, exits non-zero and leaves no output file for the failing line (`--output-file -`, `/dev/stdout`, `/dev/fd/1` and `/proc/self/fd/1` write to the process's stdout and `/dev/stderr`, `/dev/fd/2` and `/proc/self/fd/2` to its stderr without opening the path; another device or a pipe, such as a FIFO, is written directly once the line synthesized). It runs onnxruntime-node at the error log level, so ONNX Runtime's warnings do not add lines to stderr; it checks every JSONL line before it is fed and refuses an invalid one with one line `piper-plus: <field>: <code> (...) [JSONL line N]` and exit 1, before inference (`N` is the physical stdin line; the shared cases are `tests/fixtures/onnx_io_kinds/invalid_input_cases.json`): a line that is not UTF-8 / JSON / an object (`jsonl: invalid-utf8` / `invalid-json` / `wrong-dtype`), `phoneme_ids` that are missing, empty, not JSON integers (`4.0` included) or outside the model's symbols (`config.json` `num_symbols`, else the largest `phoneme_id_map` id + 1; `phoneme_ids: missing` / `empty` / `wrong-dtype` / `out-of-range`), a `speaker_embedding` that is not a flat array of finite numbers (`speaker_embedding: wrong-dtype`, checked on every model) or not the model's width (`wrong-dim`, `[]` included; a model without the input does not get it and the run warns once), and `prosody_features` values outside int64 (`prosody_features: out-of-range`). Its JSONL `speaker_id` / `language_id` must be JSON integers in `[0, 2^63 - 1]` (`piper-plus: speaker_id: wrong-dtype` / `out-of-range` otherwise), and with `num_speakers` 2 or more in `config.json` a `speaker_id` must be below it. A JSONL `language_id` is then checked against the model's languages: with a `language_id_map` (an empty `{}` counts as none), an id that is not one of the map's values exits 1 with `piper-plus: language_id: out-of-range` before inference (`num_languages` is not read, so a map such as `{"ja": 0, "en": 2}` refuses id 1), and so does an id outside `[0, num_languages)` without the map when `num_languages` is 2 or more; without the map and with at most one language, the run warns once (`piper-plus: warning: language_id ...`) and feeds `lid` 0. A line without `language_id` may name a `language` code, read like `--language` of the other CLIs: with a map, the code's id (every Portuguese code takes the id of `pt`), and a code the map lacks (a combination such as `ja-en` included) exits 1 with `piper-plus: language_id: unknown-language-code`; without the map, the run warns once (`piper-plus: warning: language ...`) and feeds `lid` 0. `language_id` wins when a line has both. A model whose `config.json` has no `language_id_map` loads with the default languages of its `phoneme_type` but Japanese (see `language` above).

### `tts.synthesizeStreaming(text, options?)`

Streaming synthesis that splits text into sentences and delivers audio chunks via a callback (an SSML text is one chunk, as `synthesizeSsml()` reads it). Each sentence is read as `synthesize()` reads it: with the A1/A2/A3 prosody the G2P gives it and the short-text handling (padding and scale adjustment for very short sentences).

| Option             | Type           | Default     | Description                                                                             |
| ------------------ | -------------- | ----------- | --------------------------------------------------------------------------------------- |
| `language`         | `string`       | auto-detect | Target language code.                                                                   |
| `noiseScale`       | `number`       | config, else `0.4` | Controls voice variation.                                                        |
| `lengthScale`      | `number`       | config, else `1.0` | Controls speech speed.                                                           |
| `noiseW`           | `number`       | config, else `0.5` | Controls phoneme duration variation.                                             |
| `speakerEmbedding` | `Float32Array` | --          | Same as `synthesize()`.                                                                 |
| `sentenceSilence`  | `number`       | `0.2`       | Seconds of silence at the end of every chunk (the Python runtime's `sentence_silence`). |
| `onChunk`          | `function`     | --          | Callback receiving a `Float32Array` of PCM samples per sentence.                        |
| `signal`           | `AbortSignal`  | --          | Stops the stream at the next sentence boundary (see below).                             |

Returns `Promise<void>`.

To stop a stream early, pass an `AbortSignal` as `signal`. It is checked between sentences, never inside one: a sentence being synthesized when the signal aborts runs to its end, but its chunk is not handed over, and no later sentence is phonemized for synthesis or synthesized. The Promise then rejects with `signal.reason`, as `fetch()` does (a `DOMException` named `"AbortError"` when `abort()` was called without a reason). A signal that is already aborted rejects before any synthesis. An SSML text is one chunk, so it is not stopped inside. A value that is not an `AbortSignal` throws a `TypeError`.

```javascript
const controller = new AbortController();
stopButton.onclick = () => controller.abort();

try {
  await tts.synthesizeStreaming(longText, {
    signal: controller.signal,
    onChunk: (audioChunk) => player.enqueue(audioChunk),
  });
} catch (error) {
  if (error.name !== "AbortError") throw error;
}
```

### `tts.dispose()`

Release all held resources (ONNX session, phonemizer, WASM module). The instance cannot be used after calling this method.

### `tts.isInitialized`

`boolean` -- whether the instance is ready for synthesis.

### `tts.config`

`Object | null` -- the model's `config.json` contents after initialization.

### `AudioResult`

Returned by `synthesize()`. Wraps raw PCM audio samples.

| Method / Property | Returns | Description |
|-------------------|---------|-------------|
| `play()` | `Promise<void>` | Play through the browser's audio output. Resolves when playback ends. |
| `toBlob()` | `Blob` | Generate a WAV `Blob` (`audio/wav`). |
| `toWav()` | `ArrayBuffer` | Generate a WAV `ArrayBuffer` (PCM 16-bit, mono). The samples are peak-normalized as the Python, Rust, Go, C# and C++ runtimes write them (`32767 / max(0.01, peak)`, clamped to ±32767); `samples` and `play()` keep the model output. |
| `download(filename?)` | `void` | Trigger a WAV file download. Default filename: `'output.wav'`. |
| `samples` | `Float32Array` | Raw audio sample data. |
| `sampleRate` | `number` | Sample rate in Hz (typically 22050). |
| `duration` | `number` | Audio duration in seconds. |

### `modelManager.resolveUrls(modelNameOrUrl)`

Resolves a model identifier to concrete URLs without downloading.

- `modelNameOrUrl` -- Registry shortcut (`"tsukuyomi"`), HuggingFace repo (`"ayousanz/piper-plus-tsukuyomi-chan"`), or direct URL
- Returns: `Promise<{ modelUrl: string, configUrl: string, configFallbackUrl: string | null, cacheKey: string, notice: readonly string[] | null }>` (`notice`: the model's usage notice lines, or `null`; not printed)

## Available Models

| Model | HuggingFace Repo | Description |
|-------|-------------------|-------------|
| Tsukuyomi-chan | `ayousanz/piper-plus-tsukuyomi-chan` | Japanese female voice, single-speaker, 6-language support |
| CSS10 Japanese | `ayousanz/piper-plus-css10-ja-6lang` | Japanese voice, single-speaker, 6-language support |
| zs-v1 (experimental) | Direct `base.onnx` URL below | v7 epoch32 Zero-Shot base, 571 speakers, 6 languages, 173 phonemes, CAM++ 192-dim embedding |

Models can be specified by full HuggingFace repo name or shortcut:

```javascript
// Full repo name
const tts = await PiperPlus.initialize({ model: "ayousanz/piper-plus-tsukuyomi-chan", ort });

// Shortcut
const tts = await PiperPlus.initialize({ model: "tsukuyomi", ort });
```

> **Tsukuyomi-chan terms:** audio made with this model must carry the credit
> `Piper Plus:つくよみちゃん`, and it is an unofficial work
> ([terms](https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan)).
> `PiperPlus.initialize()`, `ModelManager.loadModel()` and the `piper-plus` bin
> print this notice once (`console.warn`, stderr for the bin). Hide it with
> `showModelNotice: false` (or `new ModelManager({ showModelNotice: false })`),
> or in Node with `PIPER_PLUS_DISABLE_MODEL_NOTICE=1`. `getModelNotice(name)`
> returns the lines without printing them.

The public `zs-v1` base is stored below a versioned subdirectory. Since npm
0.8.2, `base`, `zero-shot-base-zs-v1`, and `ayousanz/piper-plus-base` are
pinned aliases for its TTS graph and matching `base.onnx.json`, without
repository sibling auto-detection. For 0.8.1 and earlier, use the direct URL
below to avoid legacy root files.

Integrity checks differ between npm releases:

- **npm 0.8.2**: the aliases resolve pinned URLs, but `base.onnx` is not checked
  against a hash, because the published `base.onnx.json` has no `sha256` field.
- **npm 0.9.0 and later**: `base.onnx`
  fetched through these aliases is checked against a pinned SHA-256 digest, and
  loading stops on a mismatch. The check needs `crypto.subtle` (a secure
  context such as HTTPS); without it the runtime logs a warning and skips the
  check.

In every version a direct URL is checked only when its config has a `sha256`
field, and the other bundle files are not checked against the release
manifest. Use the bundle manifest for separate integrity checks.

```javascript
const zsRevision = "3620ed788667cb76f08bd6cf2db8152c1f4c8bd1";
const zsBaseUrl =
  `https://huggingface.co/ayousanz/piper-plus-base/resolve/${zsRevision}/releases/zs-v1/base.onnx`;
const tts = await PiperPlus.initialize({ model: zsBaseUrl, ort });
```

`zs-v1` is an experimental v7 epoch32 bundle. The published
reference-conditioned example was verified with PyPI `piper-plus==2.0.0`.
CI run `38189966578` also reports six-runtime inference from shared Python
phoneme IDs; native G2P and listening quality were excluded, and quality
approval remains false. These checks do not establish WASM-specific G2P or
listening-quality approval.

### Using a Custom Model URL

You can point to any ONNX model hosted on your own server:

```javascript
const tts = await PiperPlus.initialize({
  model: "https://your-server.com/path/to/model.onnx",
  ort,
});
```

The primary config URL is `<model-url>.json` (e.g. `model.onnx.json`). For a
direct URL, if that sidecar is unavailable the runtime also tries `config.json`
in the model's directory. Keep the config that matches the ONNX model beside
the model, and use the returned `configFallbackUrl` to inspect the fallback
candidate when resolving URLs yourself.

## Supported Languages

| Language | Code | Phonemization Engine | Notes |
|----------|------|---------------------|-------|
| Japanese | `ja` | jpreprocess (Rust WASM) | Full phoneme analysis with prosody features (A1/A2/A3); NAIST-JDIC dictionary bundled |
| English | `en` | CMU dictionary G2P (`@piper-plus/g2p`) | CMU Pronouncing Dictionary + g2p_en-style normalization |
| Chinese | `zh` | Rule-based G2P (`@piper-plus/g2p`) | Pinyin → IPA with ZH-EN code-switching loanword dispatch |
| Spanish | `es` | Rule-based G2P (`@piper-plus/g2p`) | IPA via rule-based phonemizer |
| French | `fr` | Rule-based G2P (`@piper-plus/g2p`) | IPA via rule-based phonemizer |
| Portuguese | `pt` / `pt-BR` / `pt-PT` | Rule-based G2P (`@piper-plus/g2p`) | Brazilian (default) and European dialects supported; `pt-PT` uses 5 post-processing rules + extra PUA codepoints `ɨ` / `ɫ` |
| Korean | `ko` | Hangul decomposition + mapping (`@piper-plus/g2p`) | Decomposes Hangul syllables and applies rule-based G2P |
| Swedish | `sv` | Rule-based G2P (`@piper-plus/g2p`) | IPA via rule-based phonemizer |

Language auto-detection works reliably for Japanese (Kana characters), Chinese (CJK without Kana), and Korean (Hangul characters). For Spanish, French, Portuguese, and Swedish, specify the language explicitly since their Latin-script characters cannot be distinguished from English.

### SSML and Voice Cloning

The runtime exposes both features as first-class API surfaces:

```javascript
// SSML — pass a <speak>...</speak> string directly or via the explicit method.
const audio = await piper.synthesize('<speak>Hello <break time="400ms"/>world.</speak>')
// isSsml() / parseSsml() are also re-exported for inspection.

// Voice Cloning — pass a model-compatible, pre-computed speaker_embedding.
// The public zs-v1 bundle uses a CAM++ 192-dim Float32Array.
// Application-specific loader for the embedding produced by the published example.
const embedding192 = await loadEmbeddingFromPublishedExample()
const cloned = await piper.synthesize('こんにちは。', {
  language: 'ja',
  speakerEmbedding: embedding192,
})
// synthesizeWithVoiceCloning(text, embedding, options) is deprecated; use the
// speakerEmbedding option above.
```

See the [published zs-v1 README](https://huggingface.co/ayousanz/piper-plus-base/blob/3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/README.md)
for the canonical reference-audio and embedding-precomputation flow. The
model's ONNX input metadata determines the embedding dimension; legacy models
may use 256-dim ECAPA-TDNN while zs-v1 uses CAM++ 192-dim. The public bundle's
reference-conditioned example was verified with PyPI `piper-plus==2.0.0`.
CI run `38189966578` reports six-runtime inference from shared Python phoneme
IDs; native G2P and listening quality were excluded, and quality approval
remains false. These are separate checks and do not establish WASM-specific
G2P or listening-quality approval.

The Kaldi fbank front end, the `modelData` option, and `findDroppedSymbols()`
below were added in npm 0.9.0.

To compute the zs-v1 embedding in the browser instead, load the published
`campplus.onnx` with the Kaldi fbank front end, which matches the Python recipe
(torchaudio Kaiser resampling to 16 kHz, 80-bin `kaldi.fbank`, mean
subtraction, L2 normalization). The default `frontEnd: "mel"` is unchanged and
does not match zs-v1.

```javascript
import { SpeakerEncoder } from 'piper-plus'

const encoder = await SpeakerEncoder.initialize({
  modelData: campplusBytes, // or modelUrl
  ort,
  frontEnd: 'kaldi-fbank',
})
const embedding192 = await encoder.encode(audioBuffer) // or encode(float32Samples, sampleRate)

// zs-v1 has no space and almost no punctuation in its phoneme table, and has
// never seen a few phonemes (French "ɥ", Portuguese "ã"). They are dropped
// silently; list them before synthesizing to warn the user.
const dropped = await piper.findDroppedSymbols(text, { language: 'fr' })
```

`synthesizeSsml`, `synthesizeFromReferenceAudio`, and the `speakerEmbedding`
option on `synthesize()` are available from `piper-plus 0.6.0` onwards (PR #478,
PR #479). The W3C SSML subset matches the Python / Rust / C# / Go runtimes.
As in the Python runtime, an SSML document's audio ends with `sentenceSilence`
seconds of silence (default 0.2; pass `0` to leave it out), and
`synthesizeStreaming` reads an SSML text as one chunk.

## Browser Compatibility

| Browser | WebGPU | WASM (fallback) |
|---------|--------|-----------------|
| Chrome 113+ | Yes | Yes |
| Edge 113+ | Yes | Yes |
| Firefox | No | Yes |
| Safari 18+ | Yes | Yes |

WebGPU is used automatically when available for faster inference. When WebGPU is not supported, the runtime falls back to the WASM execution provider.

**Note:** The Rust WASM phonemizer binary (with bundled Japanese dictionary) is ~58MB uncompressed (~19MB gzip transfer). It is fetched at runtime via `fetch()` and cached by the browser's WASM compilation cache, so subsequent page loads are fast (0.3-1s).

## Advanced Usage

### Using G2P Directly

For phonemization without ONNX inference:

```javascript
import { G2P, Encoder } from "piper-plus/phonemizer";

// The compatibility subpath exposes the rule-based JavaScript G2P. Use the
// high-level PiperPlus initializer for Japanese Rust-WASM phonemization.
const g2p = await G2P.create({ languages: ['en'] });

// English
const enResult = g2p.phonemize("Hello world", { language: "en" });
// enResult.tokens: string[]

// Encode tokens to Piper phoneme IDs for ONNX inference
const modelConfig = await fetch('/path/to/model.onnx.json').then((r) => r.json());
const encoder = new Encoder(modelConfig.phoneme_id_map);
const { phonemeIds } = encoder.encode(enResult.tokens);

g2p.dispose();
```

### Cache Management

Models are cached in IndexedDB. You can manage caches programmatically:

```javascript
import { ModelManager } from "piper-plus";

// Clear model cache
const modelManager = new ModelManager();
await modelManager.clearCache();
```

> **Note:** Since v0.2.0, the Japanese dictionary is bundled in the WASM binary. There is no separate dictionary cache. If upgrading from v0.1.x, see [MIGRATION.md](./MIGRATION.md) for instructions on cleaning up legacy IndexedDB dictionary data.

### URL Resolution

Resolve model URLs without downloading:

```javascript
import { ModelManager } from "piper-plus";

// Resolve model URL from a shortcut or repo name
const modelMgr = new ModelManager();
const { modelUrl, configUrl, cacheKey } = await modelMgr.resolveUrls("tsukuyomi");
console.log(modelUrl);  // https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan/resolve/main/...
```

### Sub-path Imports

The package exposes additional entry points for selective imports:

```javascript
// G2P only (no ONNX dependency)
import { G2P, Encoder } from "piper-plus/phonemizer";

// Streaming pipeline
import { StreamingTTSPipeline, TextChunker } from "piper-plus/streaming";
```

## Upgrading from v0.1.x

See [MIGRATION.md](./MIGRATION.md) for a detailed migration guide covering all breaking changes, removed exports, and step-by-step upgrade instructions.

See [CHANGELOG.md](./CHANGELOG.md) for the full list of changes in each release.

## piper-plus vs Kokoro.js

| Feature | piper-plus | Kokoro.js |
|---------|-----------|-----------|
| Languages | 8 (JA/EN/ZH/KO/ES/FR/PT/SV) | 1 (EN-optimized) |
| espeak-ng dependency | None | Required |
| License | MIT | Apache-2.0 |
| Model size (WASM) | ~38 MB (FP16) | ~320 MB |
| Offline capable | Yes | Yes |
| G2P | Built-in (8 languages) | espeak-ng based |
| Japanese quality | Native quality (OpenJTalk) | Limited |

## License

MIT
