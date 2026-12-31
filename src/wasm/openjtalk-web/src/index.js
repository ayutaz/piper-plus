/**
 * piper-plus — Browser-based multilingual neural TTS
 *
 * High-level API that orchestrates phonemization (Rust WASM + rule-based),
 * ONNX inference (via onnxruntime-web), and audio output.
 *
 * @module piper-plus
 */

// ---------------------------------------------------------------------------
// Re-exports
// ---------------------------------------------------------------------------

export { WebGPUSessionManager } from "./webgpu-session-manager.js";
export { StreamingTTSPipeline, TextChunker, isSsmlEnvelope } from "./streaming-pipeline.js";
export { AudioBackendFactory } from "./audio-backend-factory.js";
export { CacheManager } from "./cache-manager.js";
export { ModelManager, MODEL_NOTICE_FOOTER, getModelNotice } from "./model-manager.js";
export { AudioResult } from "./audio-result.js";
export { SpeakerEncoder } from "./speaker-encoder.js";

import {
  checkSpeakerEmbeddingType,
  createIdFeeds,
  createSpeakerFeeds,
  readInputContract,
  readSynthesisOutputs,
} from "./onnx-input-contract.js";
import {
  DEFAULT_LENGTH_SCALE,
  DEFAULT_NOISE_SCALE,
  DEFAULT_NOISE_W,
  checkPhonemeIdAliases,
  configSampleRate,
  readConfigResponse,
  resolvePhonemeType,
  resolveScales,
} from "./config-contract.js";

// The config.json rules every runtime shares (scales precedence,
// phoneme_type, speaker_embedding width; Issues #1071 / #1082).
export {
  DEFAULT_LENGTH_SCALE,
  DEFAULT_NOISE_SCALE,
  DEFAULT_NOISE_W,
  resolvePhonemeType,
  resolveScales,
  resolveSpeakerEmbeddingDim,
} from "./config-contract.js";

// Re-export the SSML parser from `@piper-plus/g2p` at the top-level so that
// `piper-plus` consumers do not need a second package dependency to detect /
// parse SSML before feeding it to `synthesize()`. The actual TTS-side
// segment iteration + silence concatenation lives in `synthesizeSsml`
// (see below) — these helpers are exposed for callers who want to inspect
// the parsed segment list directly.
export { isSsml, parseSsml, SsmlParser } from "@piper-plus/g2p";

// The input-sanitize rule (docs/spec/input-sanitize-contract.toml) that every
// synthesize method applies first.
export { stripControlChars } from "./sanitize.js";

// Re-export timing utilities from the main package entry so that users can
// bring them in alongside the high-level PiperPlus and AudioResult APIs
// without needing a separate subpath import.
export {
  DEFAULT_HOP_LENGTH,
  buildPhonemeIdToTokenMap,
  durationsToTiming,
  timingToJson,
  timingToJsonCompact,
  timingToSrt,
  timingToTsv,
} from "./timing.js";

// ---------------------------------------------------------------------------
// Imports used by PiperPlus
// ---------------------------------------------------------------------------

import { checkPuaCompat, isSsml, parseSsml, PUA_MAP } from "@piper-plus/g2p";
import { stripControlChars } from "./sanitize.js";
import { prosodyFeedData } from "./jsonl-prosody.js";
import { validateScales } from "./scales.js";
// Namespace import for `loadCmuDict`: @piper-plus/g2p releases up to 0.4.2
// do not export it, and a named import of a missing export fails module
// linking for the whole package. RustWasmAdapter checks it is a function.
import * as piperPlusG2p from "@piper-plus/g2p";
import { WebGPUSessionManager } from "./webgpu-session-manager.js";
import { StreamingTTSPipeline, TextChunker } from "./streaming-pipeline.js";
import { throwIfAborted, validateAbortSignal } from "./abort.js";
import { ModelManager, emitModelNotice, getModelNotice } from "./model-manager.js";
import { AudioResult, withSentenceSegments } from "./audio-result.js";
import { buildPhonemeIdToTokenMap, durationsToTiming, dropSpecialIdEntries } from "./timing.js";
import { RustWasmAdapter } from "./phonemizer/rust-wasm-adapter.js";
import { JsG2pAdapter } from "./phonemizer/js-g2p-adapter.js";
import { CompositePhonemizer } from "./phonemizer/composite-phonemizer.js";
import {
  PT_EU,
  checkG2pLanguageCode,
  configLanguageIdMap,
  defaultPhonemizerLanguages,
  languageId,
  phonemizerLanguage,
  resolveLanguageCode,
} from "./language-code.js";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// Seconds of silence after each streamed sentence: Python's
// DEFAULT_SENTENCE_SILENCE (docs/spec/cli-flag-contract.toml, #1074), which
// `PiperVoice.synthesize_stream_raw` appends to every chunk.
const DEFAULT_SENTENCE_SILENCE = 0.2;

let puaDisplayNameTable = null;

/**
 * PUA character -> phoneme token, the timing display names. Built from the
 * G2P's PUA_MAP (pua.json), the same table Python, Rust, Go and C++ name
 * timing phonemes with. Without it every multi-character phoneme ("ch",
 * Chinese tones, "tʃ", ...) came out as "U+E00E" and the like (issue #1084).
 * @returns {Record<string, string>}
 */
function puaDisplayNames() {
  if (puaDisplayNameTable === null) {
    const table = Object.create(null);
    for (const [token, puaChar] of Object.entries(PUA_MAP)) {
      table[puaChar] = token;
    }
    puaDisplayNameTable = table;
  }
  return puaDisplayNameTable;
}

/**
 * Python's `round()` of a float to an integer: the nearest integer, and the
 * even one when `x` is exactly halfway (220.5 -> 220, 661.5 -> 662). The SSML
 * silences of `PiperVoice._synthesize_ssml_segments` use it.
 * @param {number} x
 * @returns {number}
 */
function roundHalfEven(x) {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff > 0.5) {
    return floor + 1;
  }
  if (diff < 0.5) {
    return floor;
  }
  return floor % 2 === 0 ? floor : floor + 1;
}

/**
 * `options.sentenceSilence` in seconds, DEFAULT_SENTENCE_SILENCE when absent.
 * @throws {RangeError} when it is not a finite number >= 0
 */
function resolveSentenceSilence(options) {
  const sentenceSilence = options.sentenceSilence ?? DEFAULT_SENTENCE_SILENCE;
  if (
    typeof sentenceSilence !== "number" ||
    !Number.isFinite(sentenceSilence) ||
    sentenceSilence < 0
  ) {
    throw new RangeError("options.sentenceSilence must be a finite number of seconds >= 0");
  }
  return sentenceSilence;
}

// ORT session contract constants (keep in sync with other runtimes —
// docs/spec/ort-session-contract.toml). These are exposed as exports so
// the cross-runtime parity test (test/js/test-ort-session-contract.js) can
// pin the production values byte-for-byte to the canonical fixture.
//
// The WASM runtime does not expose ORT intra/inter-thread / dynamic_block
// settings (those are forced by onnxruntime-web's WebGPU/WASM EPs), so
// the relevant fixture rows are pinned for forward-compat drift detection
// only — see [env_vars.implementation_status] in the spec.
export const WARMUP_PHONEME_LENGTH = 100;
export const WARMUP_BOS_TOKEN = 1;
export const WARMUP_EOS_TOKEN = 2;
export const WARMUP_DUMMY_PHONEME = 8;
export const WARMUP_DEFAULT_RUNS = 2;
export const WARMUP_NOISE_SCALE = DEFAULT_NOISE_SCALE;
export const WARMUP_LENGTH_SCALE = DEFAULT_LENGTH_SCALE;
export const WARMUP_NOISE_W = DEFAULT_NOISE_W;

// docs/spec/ort-session-contract.toml [env_vars] disable_warmup.
const DISABLE_WARMUP_ENV = "PIPER_PLUS_DISABLE_WARMUP";

/**
 * True when `PIPER_PLUS_DISABLE_WARMUP` is `1`, `true` or `yes`
 * (case-insensitive, surrounding whitespace ignored). Always false where
 * there is no `process.env` (browsers).
 */
function isWarmupDisabledByEnv(env = globalThis.process?.env) {
  const value = env?.[DISABLE_WARMUP_ENV];
  return typeof value === "string" && ["1", "true", "yes"].includes(value.trim().toLowerCase());
}

import {
  applyPostTrim,
  padPhonemeIds,
  resolveHopSize,
  adjustScalesForShortInput,
} from "./short-text.js";
export {
  MIN_PHONEME_IDS,
  MIN_BODY_FOR_STRATEGY_A,
  TRIM_EOS_MAX_FRAMES,
  DEFAULT_HOP_SIZE,
  padPhonemeIds,
  trimPaddingByDurations,
  trimEosRegion,
  trimSilence,
  rmsTrimRange,
  applyPostTrim,
  resolveHopSize,
  adjustScalesForShortInput,
} from "./short-text.js";

// Script ranges used to spot ja/zh text after those languages were dropped.
const KANA_RE = /[\u3040-\u30FF]/;
const CJK_RE = /[\u3400-\u9FFF]/;

// The JS G2P languages of a model without language_id_map (#1442): the
// config's default languages (defaultPhonemizerLanguages: ja/en for
// "bilingual", ja/en/zh/es/fr/pt otherwise, whatever its "language" block
// says) but Japanese, which needs an OpenJTalk module that piper-plus does not
// hand to the JS G2P (it reads Japanese through the Rust WASM G2P); asking for
// it made such a model fail to initialize. A "multilingual" config also gets
// pt-PT, the dialect of pt the code pt-PT picks (Python swaps pt for pt-PT the
// same way); ko, which its JS G2P read before #1442, is not in Python's set
// and is left out. sv is left out too, so that the per-word
// Swedish detection does not re-read words such as "och": the code sv reads
// with a Swedish G2P made on the first request (see _textToPhonemeIds).
function noIdMapJsLanguages(config) {
  const languages = defaultPhonemizerLanguages(config).filter((l) => l !== "ja");
  if (config?.phoneme_type !== "bilingual") {
    languages.push(PT_EU);
  }
  return languages;
}
const NO_ID_MAP_JAPANESE =
  "the model has no language_id_map, and Japanese is read by the Rust WASM G2P, " +
  "which is loaded only for a model whose language_id_map holds ja or zh";

// ---------------------------------------------------------------------------
// PiperPlus
// ---------------------------------------------------------------------------

export class PiperPlus {
  /** @private — use PiperPlus.initialize() */
  constructor() {
    this._session = null;
    this._config = null;
    this._phonemeType = null;
    this._phonemizer = null;
    // Language code -> reason, for languages dropped when the Rust WASM G2P
    // failed to load, and Japanese for a model without language_id_map.
    // Synthesizing them must fail instead of going silent.
    this._unavailableLanguages = new Map();
    // Hands the CMU dictionary to the Rust WASM on the first Chinese request
    // (Issue #847); null when the model does not need it or it was done.
    this._loadWasmEnglishDictionary = null;
    // JS G2P adapters made on the first request of their language (see
    // _textToPhonemeIds): European Portuguese for a model with
    // language_id_map, Swedish for a "multilingual" one without it.
    this._lazyJsAdapters = new Map();
    // The JS G2P languages of a model without language_id_map, else null.
    this._noIdMapLanguages = null;
    // A language given to a model without language_id_map is warned once.
    this._warnedLanguageWithoutIdMap = false;
    // A speaker embedding given to a model without the input is warned once.
    this._warnedEmbeddingWithoutInput = false;
    this._ort = null;
    this._initialized = false;
    this._warmupPromise = null;
    this._speakerInputSession = null;
    this._speakerInputContract = null;
  }

  // -------------------------------------------------------------------------
  // Static factory
  // -------------------------------------------------------------------------

  /**
   * Initialize PiperPlus.  Downloads (and caches) the ONNX model and config,
   * then creates an ONNX inference session and initialises the Rust WASM
   * phonemizer.
   *
   * @param {Object} options
   * @param {string} options.model - HuggingFace model name
   *   (e.g. "ayousanz/piper-plus-css10-ja-6lang") or direct URL to an ONNX file.
   * @param {Object} [options.ort] - onnxruntime-web instance.  When omitted
   *   the global `globalThis.ort` is used.
   * @param {Function} [options.onProgress] - Progress callback receiving
   *   `{ stage: string, progress: number, message: string }`.
   * @param {string} [options.wasmG2pUrl] - Custom URL for Rust WASM G2P module.
   *   Defaults to `../dist/rust-wasm/piper_plus_wasm.js`.
   * @param {Function} [options.wasmLoader] - DI: async function returning WASM
   *   module for testing. Takes precedence over wasmG2pUrl.
   * @param {boolean} [options.showModelNotice=true] - Print the usage notice of
   *   models with terms (e.g. Tsukuyomi-chan) with console.warn, once per page.
   *   In Node, `PIPER_PLUS_DISABLE_MODEL_NOTICE=1` also suppresses it.
   * @param {boolean} [options.warmup=true] - Run the ORT warmup inferences
   *   (docs/spec/ort-session-contract.toml [warmup]) in the background after
   *   the model is loaded; the first synthesis waits for them. `false` skips
   *   them, and so does `PIPER_PLUS_DISABLE_WARMUP=1` (or `true` / `yes`) in Node.
   * @returns {Promise<PiperPlus>}
   * @throws {Error} Before the model is loaded, for a config.json that is not
   *   a JSON object (`piper-plus: config: invalid-json (<url>: ...)`) or that
   *   holds a value of the wrong type (`piper-plus: config: wrong-dtype
   *   (<keypath> is <type>, expected <type>) [<url>]`, or `out-of-range`;
   *   docs/spec/inference-input-contract.toml [config_file.wrong_dtype]).
   *   A config read without text() (json() only) cannot tell `2.0` from `2`.
   */
  static async initialize(options = {}) {
    const instance = new PiperPlus();
    await instance._init(options);
    return instance;
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * Synthesize speech from text.
   *
   * @param {string} text
   * @param {Object} [options]
   * @param {string} [options.language] - 'ja'|'en'|'zh'|'ko'|'es'|'fr'|'pt'|'sv',
   *   or a Portuguese code of docs/spec/pt-dialect-contract.toml: 'pt' /
   *   'pt-BR' / 'pt-br' read Brazilian and 'pt-PT' / 'pt-pt' European
   *   Portuguese, all with the language id of 'pt'. A code the model's
   *   language_id_map lacks throws `piper-plus: language_id:
   *   unknown-language-code`; a model without the map warns once and reads
   *   the text with that code. Omit for auto-detection.
   * @param {number} [options.noiseScale]
   * @param {number} [options.lengthScale]
   * @param {number} [options.noiseW]
   * @param {Float32Array} [options.speakerEmbedding] - Optional speaker
   *   embedding (dimension must match the loaded model) for voice cloning. It
   *   is fed as `speaker_embedding` (with `speaker_embedding_mask` = 1 when the
   *   model declares a mask). Without it, a model that declares
   *   `speaker_embedding` gets zeros of the width resolved at load (the
   *   model's, or config.json `speaker_embedding_dim` when it is dynamic)
   *   and mask 0. A value that is not a Float32Array is refused with
   *   `piper-plus: speaker_embedding: wrong-dtype`. This is the
   *   unified entry point — backward compatible with the older
   *   `synthesizeWithVoiceCloning()` method.
   * @param {number} [options.sentenceSilence=0.2] - Seconds of silence after
   *   every sentence (the last one included), as the Python runtime's
   *   `sentence_silence`; 0 adds none. For an SSML text, at the end of the
   *   document's audio.
   * @returns {Promise<AudioResult>} Plain text is split into sentences
   *   (`TextChunker.split`), and each sentence is phonemized and synthesized
   *   on its own, as `synthesizeStreaming()` does: the samples are the
   *   `synthesizeStreaming()` chunks joined (each sentence's audio, then
   *   trunc(sentenceSilence * sample_rate) zeros), and the timing shifts each
   *   sentence by the samples before it (Issue #1503,
   *   docs/spec/streaming-api-contract.toml [non_streaming]). An SSML text is
   *   one unit (`synthesizeSsml()`).
   */
  async synthesize(text, options = {}) {
    text = stripControlChars(text); // docs/spec/input-sanitize-contract.toml
    this._assertReady();
    if (this._warmupPromise) {
      await this._warmupPromise;
      this._warmupPromise = null;
    }
    if (!text) {
      throw new Error("text is required");
    }
    checkSpeakerEmbeddingType(options.speakerEmbedding);
    resolveSentenceSilence(options);
    // Before any phonemizing or inference (docs/spec/inference-input-contract.toml [scales]).
    const scales = this._resolveScales(options);

    // SSML auto-detect: if the input is an SSML document (starts with
    // `<speak`), dispatch to the SSML segment iterator. This mirrors the
    // synthesis-side behaviour pinned by other runtimes (Python/Rust/Go/C#).
    // Callers that want to opt-out can pass `options.ssml = false`.
    if (options.ssml !== false && isSsml(text)) {
      return this.synthesizeSsml(text, options);
    }

    return this._synthesizeSentences(text, options, scales, options.speakerEmbedding);
  }

  /**
   * The AudioResult of a plain text, sentence by sentence, as the Python
   * runtime's `PiperVoice.synthesize` (`synthesize_stream_raw` joined) and
   * `synthesize_with_timing` build it (Issue #1503,
   * docs/spec/streaming-api-contract.toml [non_streaming]):
   *
   * - `TextChunker.split` (text-splitter-contract.toml) gives the sentences;
   *   each is phonemized and run through `_synthesizeIds` once, in order (its
   *   own Strategy A / B and post-trim). Without `options.language` each
   *   sentence's language is detected from that sentence alone, as
   *   `synthesizeStreaming()` does ([sentence_language]).
   * - After every sentence, the last included, come
   *   trunc(sentenceSilence * sample_rate) zeros (Python's
   *   `int(sentence_silence * sample_rate)`), so the samples equal the
   *   `synthesizeStreaming()` chunks joined. WASM has no Strategy C.
   * - The timing follows phoneme-timing-contract.toml [concatenation]: each
   *   sentence's 0-based entries (walked over the padded ids it was fed) are
   *   shifted by the samples handed over before it (sentence silence
   *   included) minus the samples its post-trim cut from the front
   *   ([calculation.post_trim_offset], Issue #1447), and `total_duration_ms` is the
   *   length of the returned audio. Null when no sentence gave durations.
   * - `toWav()` converts each sentence to int16 by the peak of its own model
   *   output before the post-trim (`floatToPcm16`, Python's
   *   `audio_float_to_int16` per sentence in `synthesize_ids_to_raw`), and
   *   the sentence silences are 0 (withSentenceSegments). One sentence gets
   *   the int16 it had before (#1084).
   *
   * A text with no sentence (only whitespace) runs no inference and gives
   * empty audio (streaming-api-contract.toml [empty_input]).
   *
   * @returns {Promise<AudioResult>}
   * @private
   */
  async _synthesizeSentences(text, options, scales, speakerEmbedding) {
    const sentenceSilence = resolveSentenceSilence(options);
    // An explicit options.language is checked against the model once,
    // before the first inference, and used for every sentence (an unknown
    // code throws even when there is no sentence).
    const forcedLanguage = options.language ? this._requestLanguage(options.language) : null;
    const sampleRate = configSampleRate(this._config);
    const silenceSamples = Math.trunc(sentenceSilence * sampleRate);
    // One durations warning per call, however many sentences it has.
    const warnings = {};

    /** @type {Float32Array[]} */
    const parts = [];
    const entries = [];
    let hasTiming = false;
    let emitted = 0;
    let peak = null;
    /** @type {Array<{start: number, end: number, peak: number}>} */
    const segments = [];
    for (const sentence of TextChunker.split(text)) {
      const language = forcedLanguage ?? this._detectLanguage(sentence);
      const { phonemeIds, prosodyFeatures } = await this._textToPhonemeIds(sentence, language);
      const result = await this._synthesizeIds(phonemeIds, prosodyFeatures, {
        ...scales,
        language,
        speakerEmbedding,
        warnings,
      });
      // The walk runs over the ids the model was fed (after Strategy A
      // padding), paired one to one with its durations (Issue #1447).
      const timing = this._createTiming(result.durations, result.idsFed);
      if (timing) {
        hasTiming = true;
        // `emitted` is captured before this sentence's audio, so it is the
        // position the sentence occupies in the returned audio (Python:
        // offset_ms); the walk starts at the model's first sample, so the
        // samples the post-trim cut from the front come off
        // (phoneme-timing-contract.toml [calculation.post_trim_offset]).
        const offsetMs = ((emitted - result.frontTrimSamples) / sampleRate) * 1000;
        for (const p of timing.phonemes) {
          entries.push({
            ...p,
            start_ms: p.start_ms + offsetMs,
            end_ms: p.end_ms + offsetMs,
          });
        }
      }
      parts.push(result.audio);
      segments.push({ start: emitted, end: emitted + result.audio.length, peak: result.peak });
      emitted += result.audio.length;
      if (silenceSamples > 0) {
        parts.push(new Float32Array(silenceSamples));
        emitted += silenceSamples;
      }
      peak = peak === null ? result.peak : Math.max(peak, result.peak);
    }

    const audio = new Float32Array(emitted);
    let offset = 0;
    for (const part of parts) {
      audio.set(part, offset);
      offset += part.length;
    }
    const timing = hasTiming
      ? {
          phonemes: entries,
          total_duration_ms: (emitted / sampleRate) * 1000,
          sample_rate: sampleRate,
        }
      : null;
    // `peak` (the largest) is only the fallback of a result without
    // segments; toWav() reads the segments.
    return withSentenceSegments(new AudioResult(audio, sampleRate, timing, peak), segments);
  }

  /**
   * noise_scale / length_scale / noise_w from the options, then config.json's
   * `inference` section (`noise_w`, else the legacy `noise_scale_w`), then
   * 0.4 / 1.0 / 0.5 — the shared rule of src/config-contract.js — refused
   * when outside the range of docs/spec/inference-input-contract.toml
   * [scales] (see src/scales.js).
   * Every public synthesis method calls it before it phonemizes, so the
   * values it derives later (the SSML rate product, Strategy B) are not
   * checked.
   * @throws {RangeError} `piper-plus: scales: <code> (...)`
   * @private
   */
  _resolveScales(options) {
    return validateScales(resolveScales(this._config, options));
  }

  /**
   * Synthesize one sentence's phoneme ids with the short-text handling of
   * docs/spec/short-text-contract.toml, as the Python runtime does for each
   * sentence (`PiperVoice.synthesize_ids_to_raw`): Strategy B scales,
   * Strategy A padding, ONNX inference, then the padding post-trim or the
   * Issue #499 EOS-region trim. Each sentence of `synthesize()`,
   * `synthesizeWithVoiceCloning()` and `synthesizeStreaming()`, and each
   * segment of `synthesizeSsml()`, share it.
   *
   * @returns {Promise<{ audio: Float32Array, durations: Float32Array|null, peak: number, idsFed: number[], frontTrimSamples: number }>}
   *   `durations` are those of the padded ids, as `_infer` returns them;
   *   `idsFed` are those ids (Strategy A padding included), the ids the
   *   timing pairs the durations with. `frontTrimSamples` is the number of
   *   samples the post-trim cut from the start of the model output (0 unless
   *   the durations-based padding trim cut BOS + the front padding); the
   *   timing shifts back by it (Issue #1447).
   *   `peak` is the peak of the model output before the trim, which the
   *   int16 conversion scales by (`AudioResult` / `floatToPcm16`, #1084).
   * @private
   */
  async _synthesizeIds(
    phonemeIds,
    prosodyFeatures,
    { noiseScale, lengthScale, noiseW, language, speakerEmbedding, warnings }
  ) {
    // --- Strategy B: Dynamic Scales Adjustment for short inputs ---
    const adjusted = adjustScalesForShortInput(phonemeIds.length, noiseScale, noiseW);

    // --- Strategy A: Silence Padding for short inputs ---
    const padResult = padPhonemeIds(phonemeIds, prosodyFeatures);
    const { wasPadded, frontPad, backPad } = padResult;

    const inferResult = await this._infer(padResult.phonemeIds, padResult.prosodyFeatures, {
      noiseScale: adjusted.noiseScale,
      lengthScale,
      noiseW: adjusted.noiseW,
      language,
      speakerEmbedding,
      warnings,
    });
    const durations = inferResult.durations;
    // --- Strategy A (post-step) / Issue #499 EOS-region trim ---
    // `peak` is the peak of the whole output: the WAV is scaled by it, as
    // the Python runtime converts the whole output to int16 before the trim.
    const { audio, peak, frontTrimSamples } = applyPostTrim(inferResult.audio, durations, {
      wasPadded,
      frontPad,
      backPad,
      hopSize: this._hopSize(),
    });
    return { audio, durations, peak, idsFed: padResult.phonemeIds, frontTrimSamples };
  }

  /**
   * Synthesize speech from an SSML document.
   *
   * Parses the SSML via `@piper-plus/g2p`'s `parseSsml`, iterates the
   * resulting segments, runs `_infer` for each text segment with the
   * segment's `length_scale` (from `<prosody rate>`), and concatenates
   * the audio with silence between segments (from `<break>`).
   *
   * This mirrors the synthesis-side SSML behaviour of the Python / Rust /
   * Go / C# runtimes. Non-SSML input is treated as a single text segment
   * (matching `parseSsml`'s plain-text fallback).
   *
   * @param {string} ssmlText - SSML document (or plain text).
   * @param {Object} [options]
   * @param {string} [options.language] - Override language detection.
   * @param {number} [options.noiseScale]
   * @param {number} [options.lengthScale] - Base length scale; multiplied
   *   by each segment's `<prosody rate>` value.
   * @param {number} [options.noiseW]
   * @param {Float32Array} [options.speakerEmbedding] - Same as synthesize();
   *   every text segment is read with it.
   * @param {number} [options.sentenceSilence=0.2] - Seconds of silence at the
   *   end of the output, as the Python runtime's `sentence_silence`.
   * @returns {Promise<AudioResult>} Audio with sample rate from config.
   *   The returned `AudioResult` has no `timing` (multi-segment timing
   *   would require time-shifting which is out of scope here).
   */
  async synthesizeSsml(ssmlText, options = {}) {
    ssmlText = stripControlChars(ssmlText); // docs/spec/input-sanitize-contract.toml
    this._assertReady();
    if (this._warmupPromise) {
      await this._warmupPromise;
      this._warmupPromise = null;
    }
    if (typeof ssmlText !== "string" || ssmlText.length === 0) {
      throw new Error("ssmlText is required");
    }
    checkSpeakerEmbeddingType(options.speakerEmbedding);
    resolveSentenceSilence(options);
    this._resolveScales(options);

    const { audio } = await this._renderSsml(ssmlText, options, {});
    const sampleRate = configSampleRate(this._config);
    return new AudioResult(audio, sampleRate, null);
  }

  /**
   * The audio of an SSML document, as `PiperVoice._synthesize_ssml_segments`
   * renders it: each text segment through `_synthesizeIds`, each `<break>`
   * as round(sample_rate * ms / 1000) samples of silence, and
   * round(sentenceSilence * sample_rate) samples at the end when there is
   * any output (Python's round, half to even).
   *
   * @returns {Promise<{ audio: Float32Array, segmentCount: number }>}
   * @private
   */
  async _renderSsml(ssmlText, options, warnings = {}) {
    const sentenceSilence = resolveSentenceSilence(options);
    // Checked before the first segment, so an unknown code fails even when
    // the document has no text.
    const forcedLanguage = options.language ? this._requestLanguage(options.language) : null;
    const segments = parseSsml(ssmlText);
    const sampleRate = configSampleRate(this._config);
    const base = this._resolveScales(options);

    /** @type {Float32Array[]} */
    const chunks = [];

    for (const seg of segments) {
      // parseSsml decodes character references (&#0;, &#x0C;), so a segment
      // can hold control characters the text did not.
      const segText = stripControlChars(seg.text);
      // 1. Emit the text body of this segment (if any), at the segment's
      //    rate (multiplied into the base length_scale).
      if (segText && segText.length > 0) {
        const language = forcedLanguage ?? this._detectLanguage(segText);
        const { phonemeIds, prosodyFeatures } = await this._textToPhonemeIds(segText, language);
        // Skip degenerate segments with no phonemizable content.
        if (phonemeIds.length === 0) {
          // fall through to break handling
        } else {
          // Each segment gets the short-text handling of synthesize(), as
          // PiperVoice._synthesize_ssml_segments runs every segment through
          // synthesize_ids_to_raw.
          const { audio } = await this._synthesizeIds(phonemeIds, prosodyFeatures, {
            noiseScale: base.noiseScale,
            lengthScale: base.lengthScale * (seg.rate ?? 1.0),
            noiseW: base.noiseW,
            language,
            speakerEmbedding: options.speakerEmbedding,
            warnings,
          });
          chunks.push(audio);
        }
      }

      // 2. Append silence after the segment if requested.
      if (seg.breakMs && seg.breakMs > 0) {
        // Python: round(sample_rate * silence_ms / 1000), in that order.
        const nSilence = Math.max(0, roundHalfEven((sampleRate * seg.breakMs) / 1000));
        if (nSilence > 0) {
          chunks.push(new Float32Array(nSilence));
        }
      }
    }

    // The sentence silence ends any output, as in Python
    // (`if sentence_silence and output_parts`).
    if (sentenceSilence > 0 && chunks.length > 0) {
      chunks.push(new Float32Array(roundHalfEven(sentenceSilence * sampleRate)));
    }

    // Concatenate all chunks. An entirely empty SSML document (e.g.
    // `<speak></speak>`) yields zero-length audio, which is the
    // documented behaviour across the Python/Rust/Go/C# runtimes.
    let total = 0;
    for (const c of chunks) {
      total += c.length;
    }
    const out = new Float32Array(total);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.length;
    }
    return { audio: out, segmentCount: segments.length };
  }

  /**
   * Synthesize speech with voice cloning from a reference audio.
   *
   * Requires a SpeakerEncoder to have been initialized separately.
   * The reference audio is encoded into a speaker embedding, which
   * is then passed to the ONNX model during inference.
   *
   * @param {string} text - Text to synthesize.
   * @param {Float32Array} speakerEmbedding - Speaker embedding from SpeakerEncoder.encode().
   * @param {Object} [options] - Same options as synthesize().
   * @returns {Promise<AudioResult>}
   */
  async synthesizeWithVoiceCloning(text, speakerEmbedding, options = {}) {
    text = stripControlChars(text); // docs/spec/input-sanitize-contract.toml
    this._assertReady();
    if (this._warmupPromise) {
      await this._warmupPromise;
      this._warmupPromise = null;
    }
    if (!text) {
      throw new Error("text is required");
    }
    checkSpeakerEmbeddingType(speakerEmbedding, true);
    // PR #222 split-by-export-mode: 192 (CAM++ canonical) and 256
    // (ECAPA-TDNN legacy) are both valid. The width was resolved when the
    // voice was loaded (the model's, or config.json speaker_embedding_dim for
    // a dynamic one), and createSpeakerFeeds refuses any other length before
    // the session runs, an empty embedding included
    // (`piper-plus: speaker_embedding: wrong-dim`), so no value is hard-coded
    // here. See docs/spec/inference-input-contract.toml and
    // docs/spec/onnx-io-signature.toml [runtime_feed].
    resolveSentenceSilence(options);
    const scales = this._resolveScales(options);

    // Sentence by sentence with the speaker embedding, as synthesize() reads
    // plain text (Issue #1503): the same samples, silences and timing.
    return this._synthesizeSentences(text, options, scales, speakerEmbedding);
  }

  /**
   * High-level voice-cloning helper that takes a reference audio + speaker
   * encoder, computes the embedding once, then synthesises text with it.
   *
   * This mirrors the `--reference-audio` / `--speaker-encoder-model` CLI in
   * Python / Rust / Go / C# CLI surfaces. The C++ CLI exposes the same flags
   * but does not implement direct reference-audio extraction; callers there
   * must provide a pre-computed embedding. The reference audio is fed to the
   * provided `SpeakerEncoder` (which must already be initialised with an ONNX
   * model compatible with the loaded TTS graph). The encoder's output
   * dimension and the TTS graph's declared input must match; the public zs-v1
   * pair uses a CAM++ 192-dim L2-normalised embedding, while legacy exports
   * may use ECAPA-TDNN 256-dim embeddings. The embedding is passed through to
   * `synthesize()` as `speakerEmbedding`.
   *
   * @param {Object} params
   * @param {string} params.text - Text to synthesise.
   * @param {AudioBuffer|Float32Array} params.referenceWav - Reference audio.
   *   AudioBuffer averages its channels to one and auto-resamples to 16 kHz;
   *   Float32Array is assumed mono at `params.sampleRate` (default 16000).
   * @param {SpeakerEncoder} params.encoder - Initialised SpeakerEncoder
   *   instance (call `SpeakerEncoder.initialize({ modelUrl })` once and
   *   reuse across requests to avoid reloading the encoder ONNX).
   * @param {number} [params.sampleRate] - Sample rate when `referenceWav` is
   *   a Float32Array. Ignored for AudioBuffer.
   * @param {Object} [params.options] - Forwarded to `synthesize()`
   *   (`language`, `noiseScale`, `lengthScale`, `noiseW`). Any
   *   `speakerEmbedding` in `options` is overridden by the encoded one.
   * @returns {Promise<AudioResult>}
   */
  async synthesizeFromReferenceAudio({ text, referenceWav, encoder, sampleRate, options = {} }) {
    // Before the check, so a text of only control characters is rejected
    // before the reference is encoded.
    text = stripControlChars(text); // docs/spec/input-sanitize-contract.toml
    if (!text) {
      throw new Error("text is required");
    }
    if (!referenceWav) {
      throw new Error("referenceWav is required");
    }
    if (!encoder || typeof encoder.encode !== "function") {
      throw new TypeError("encoder must be an initialized SpeakerEncoder instance");
    }
    // Refuse out-of-range scales before the reference is encoded;
    // synthesize() checks them again (and the readiness) after it.
    if (this._config) {
      this._resolveScales(options);
    }
    const speakerEmbedding = await encoder.encode(referenceWav, sampleRate);
    return this.synthesize(text, { ...options, speakerEmbedding });
  }

  /**
   * List the symbols the phonemizer produces for `text` that the loaded
   * model's phoneme ID map lacks. synthesize() leaves them out of the input
   * silently, so callers can check first (e.g. the zs-v1 base, which was
   * trained on a fixed 173-symbol set, misses some Portuguese and French
   * phonemes). Whitespace and punctuation the model does not map are
   * included; filter them if they do not matter to you.
   *
   * @param {string} text
   * @param {Object} [options]
   * @param {string} [options.language] - Same as synthesize(); detected when omitted.
   * @returns {Promise<string[]>} Each symbol once, in first-seen order.
   */
  async findDroppedSymbols(text, options = {}) {
    text = stripControlChars(text); // docs/spec/input-sanitize-contract.toml
    this._assertReady();
    if (!text) {
      throw new Error("text is required");
    }
    const language = this._requestLanguage(options.language, text);
    const { droppedSymbols } = await this._textToPhonemeIds(text, language);
    if (!Array.isArray(droppedSymbols)) {
      throw new Error(
        `The ${language} phonemizer does not report dropped symbols (outdated WASM or G2P build).`
      );
    }
    return droppedSymbols;
  }

  /**
   * Streaming synthesis — splits text into sentences and invokes
   * `options.onChunk` for each generated audio chunk.
   *
   * @param {string} text
   * @param {Object} [options]
   * @param {string} [options.language]
   * @param {number} [options.sentenceSilence=0.2] - Seconds of silence at the
   *   end of every chunk, as the Python runtime's `sentence_silence`.
   * @param {Function} [options.onChunk] - Called with a Float32Array per chunk.
   * @param {AbortSignal} [options.signal] - Stops the stream at the next
   *   sentence boundary: no further sentence is inferred, a running
   *   inference finishes but its chunk is not handed over, and the Promise
   *   rejects with `signal.reason` (an "AbortError" by default), as fetch()
   *   does. An already aborted signal rejects before any inference. An SSML
   *   text is one chunk and is not cut inside.
   * @returns {Promise<void>}
   */
  async synthesizeStreaming(text, options = {}) {
    text = stripControlChars(text); // docs/spec/input-sanitize-contract.toml
    this._assertReady();
    const signal = validateAbortSignal(options.signal, "options.signal");
    throwIfAborted(signal);
    if (this._warmupPromise) {
      await this._warmupPromise;
      this._warmupPromise = null;
    }
    if (!text) {
      throw new Error("text is required");
    }
    checkSpeakerEmbeddingType(options.speakerEmbedding);
    const sentenceSilence = resolveSentenceSilence(options);
    const scales = this._resolveScales(options);
    const onChunk = options.onChunk || (() => {});
    // One durations warning per call, however many sentences it has.
    const warnings = {};
    throwIfAborted(signal);

    // An SSML text is one chunk, as PiperVoice.synthesize_stream_raw yields
    // it: the segments of synthesizeSsml() and its trailing sentence silence
    // (none when the document has no segment). `options.ssml = false` reads
    // the text as plain text, as in synthesize(). isSsml decides which parser
    // reads the text; whether it is split is isSsmlEnvelope's rule, applied
    // by TextChunker.split below, so an envelope that is not SSML
    // (`<speakers>…`, `<speak/>…`) is one plain chunk (#1080).
    if (options.ssml !== false && isSsml(text)) {
      const { audio, segmentCount } = await this._renderSsml(text, options, warnings);
      throwIfAborted(signal);
      if (segmentCount > 0) {
        onChunk(audio);
      }
      return;
    }

    // An explicit options.language is checked against the model once,
    // before the first inference, and used for every sentence (an unknown
    // code throws even when no sentence is synthesized).
    const forcedLanguage = options.language ? this._requestLanguage(options.language) : null;
    // Python: int(sentence_silence * sample_rate) samples after every chunk.
    const sampleRate = configSampleRate(this._config);
    const silenceSamples = Math.trunc(sentenceSilence * sampleRate);

    const pipeline = new StreamingTTSPipeline({
      // The pipeline hands what phonemize returns to synthesize, so the
      // G2P's A1/A2/A3 rows and the language travel with the ids of their
      // sentence. Without options.language each sentence's language is
      // detected from that sentence alone, so its ids and lid never depend
      // on the sentences before it (streaming-api-contract.toml
      // [sentence_language], Issue #1422).
      phonemize: async (chunk) => {
        const language = forcedLanguage ?? this._detectLanguage(chunk);
        const { phonemeIds, prosodyFeatures } = await this._textToPhonemeIds(chunk, language);
        return { phonemeIds, prosodyFeatures, language };
      },
      // Each sentence gets the short-text handling of synthesize(), as the
      // Python runtime gives each streamed sentence.
      synthesize: async ({ phonemeIds, prosodyFeatures, language }) => {
        // The streaming pipeline expects a Float32Array, so unwrap .audio
        // from the { audio, durations } object returned by _synthesizeIds().
        const { audio } = await this._synthesizeIds(phonemeIds, prosodyFeatures, {
          ...scales,
          language,
          speakerEmbedding: options.speakerEmbedding,
          warnings,
        });
        if (silenceSamples === 0) {
          return audio;
        }
        const chunk = new Float32Array(audio.length + silenceSamples);
        chunk.set(audio, 0);
        return chunk;
      },
      onAudioChunk: onChunk,
    });

    await pipeline.synthesizeAndPlay(text, options.language, { signal });
  }

  /**
   * Release all held resources (ONNX session, phonemizer, etc.).
   */
  dispose() {
    if (this._session) {
      if (typeof this._session.release === "function") {
        this._session.release();
      }
      this._session = null;
    }
    if (this._phonemizer) {
      this._phonemizer.dispose();
      this._phonemizer = null;
    }
    for (const promise of this._lazyJsAdapters.values()) {
      promise.then(
        (adapter) => adapter.dispose(),
        () => {}
      );
    }
    this._lazyJsAdapters.clear();
    this._sessionManager = null;
    this._speakerInputSession = null;
    this._speakerInputContract = null;
    this._modelUrl = null;
    this._warmupPromise = null;
    this._initialized = false;
  }

  /** @returns {boolean} */
  get isInitialized() {
    return this._initialized;
  }

  /** @returns {Object|null} Model configuration (config.json contents). */
  get config() {
    return this._config;
  }

  /**
   * The phonemizer kind config.json's `phoneme_type` selects: "multilingual"
   * (also for the legacy "bilingual" and when the key is absent) or
   * "openjtalk", which reads every text with the Japanese phonemizer of the
   * Rust WASM G2P whatever `language` is given. Null before initialization.
   * @returns {"multilingual"|"openjtalk"|null}
   */
  get phonemeType() {
    return this._phonemeType;
  }

  // -------------------------------------------------------------------------
  // Internals
  // -------------------------------------------------------------------------

  /**
   * Core initialisation sequence.
   * @private
   */
  async _init(options) {
    const ort = options.ort || globalThis.ort;
    if (!ort) {
      throw new Error("onnxruntime-web is required. Pass it via options.ort or load it globally.");
    }
    this._ort = ort;

    const progress = options.onProgress || (() => {});

    try {
      // --- 1. Resolve model & config -----------------------------------------

      progress({ stage: "model", progress: 0, message: "Resolving model..." });

      const modelManager = new ModelManager({ showModelNotice: options.showModelNotice });
      const resolved = await modelManager.resolveUrls(options.model);
      const { modelUrl, configUrl, configFallbackUrl } = resolved;

      // Usage notice for models with terms (docs/reference/model-resolution.md §9).
      emitModelNotice(resolved.notice ?? getModelNotice(options.model), {
        showModelNotice: options.showModelNotice,
      });

      progress({ stage: "model", progress: 0.1, message: "Downloading config..." });
      let fetchedConfigUrl = configUrl;
      let configResponse = await fetch(configUrl);
      if (!configResponse.ok && configResponse.status === 404 && configFallbackUrl) {
        fetchedConfigUrl = configFallbackUrl;
        configResponse = await fetch(configFallbackUrl);
      }
      if (!configResponse.ok) {
        throw new Error(
          `Failed to fetch config: ${configResponse.status} ${configResponse.statusText}`
        );
      }
      // Read as text so that 2.0 is told apart from 2, then checked before
      // the model loads: invalid-json, wrong-dtype, out-of-range
      // (inference-input-contract.toml [config_file.wrong_dtype]).
      this._config = await readConfigResponse(configResponse, fetchedConfigUrl);
      // An unsupported phoneme_type (espeak, text, ...) fails the load
      // instead of being read as multilingual (Issue #1082).
      this._phonemeType = resolvePhonemeType(this._config);

      // --- PUA compatibility check ------------------------------------------
      const puaCheck = checkPuaCompat(this._config.pua_compat_version);
      if (!puaCheck.compatible) {
        console.warn(`[piper-plus] ${puaCheck.message}`);
      }

      // --- 2. Download & cache ONNX model, create session --------------------

      progress({ stage: "model", progress: 0.3, message: "Creating ONNX session..." });

      // VITS models use int64 tensors (input, input_lengths, lid, prosody_features)
      // which WebGPU (WGSL) does not support. Always use WASM CPU backend.
      this._sessionManager = new WebGPUSessionManager({
        ort,
        gpu: undefined,
      });
      this._modelUrl = modelUrl;
      this._session = await this._sessionManager.createSession(modelUrl);

      // Detect model capabilities from ONNX input names so downstream code
      // can opt the speaker_embedding / prosody_features tensors in or out.
      this._refreshInputContract();

      progress({ stage: "model", progress: 0.7, message: "Model loaded." });

      // --- 3. Initialise phonemizer (Adapter pattern) --------------------------

      progress({ stage: "phonemizer", progress: 0, message: "Initializing phonemizer..." });

      // phoneme_type "openjtalk" (#1082): a Japanese-only model. As in the
      // Python runtime, every text is read by the Japanese phonemizer (the
      // Rust WASM, which then uses the openjtalk id layout), whatever
      // language_id_map holds; piper_train.preprocess writes none for it.
      // An empty language_id_map {} is no map (cli-flag-contract.toml
      // [language_resolution] empty_map).
      const configMap = configLanguageIdMap(this._config);
      let languages = this._isOpenJTalk()
        ? ["ja"]
        : configMap
          ? Object.keys(configMap)
          : undefined;

      const phonemizerMap = new Map();
      let wasmAdapter = null;
      this._unavailableLanguages.clear();

      // Languages that REQUIRE Rust WASM (no functional JS G2P fallback):
      //   ja — needs jpreprocess (no JS equivalent)
      //   zh — needs pinyin dictionary (JS G2P has no pinyin conversion)
      const WASM_REQUIRED_LANGUAGES = new Set(["ja", "zh"]);
      // Languages the Rust WASM bundle reports as supported but only
      // tokenizes letter by letter (PassthroughPhonemizer) until it is handed
      // the CMU dictionary, which ships with the JS G2P
      // (src/rust/piper-wasm/src/lib.rs). English text goes to the JS G2P.
      const WASM_PASSTHROUGH_LANGUAGES = new Set(["en"]);

      // Load Rust WASM phonemizer when any model language benefits from it.
      // When loaded, route the languages it phonemizes through WASM — the
      // Rust MultilingualPhonemizer respects language hints for Latin-script
      // languages (es/fr/pt/sv), so they are phonemized correctly.
      const needsWasm = languages && languages.some((l) => WASM_REQUIRED_LANGUAGES.has(l));
      if (needsWasm) {
        try {
          wasmAdapter = await RustWasmAdapter.create(JSON.stringify(this._config), {
            wasmUrl: options.wasmG2pUrl || "../../dist/rust-wasm/piper_plus_wasm.js",
            wasmLoader: options.wasmLoader,
          });
          const wasmLangs = wasmAdapter.supportedLanguages;
          for (const lang of languages) {
            if (wasmLangs.includes(lang) && !WASM_PASSTHROUGH_LANGUAGES.has(lang)) {
              phonemizerMap.set(lang, wasmAdapter);
            }
          }
        } catch (err) {
          const excluded = languages.filter((l) => WASM_REQUIRED_LANGUAGES.has(l));
          languages = languages.filter((l) => !WASM_REQUIRED_LANGUAGES.has(l));
          if (languages.length === 0) {
            throw new Error(
              `[piper-plus] Rust WASM G2P failed to load and the model has no other ` +
                `language (${excluded.join(", ")}): ${err.message}. ` +
                `Check that options.wasmG2pUrl points to a reachable piper_plus_wasm.js.`
            );
          }
          console.warn(
            `[piper-plus] Rust WASM G2P failed to load, excluding ${excluded.join(", ")}:`,
            err.message
          );
          for (const lang of excluded) {
            this._unavailableLanguages.set(
              lang,
              `the Rust WASM G2P failed to load (${err.message}). Check that ` +
                `options.wasmG2pUrl points to a reachable piper_plus_wasm.js.`
            );
          }
        }
      }

      // Languages not covered by WASM use JS G2P as fallback.
      // Without language_id_map the JS G2P reads the config's default
      // languages (noIdMapJsLanguages) as the fallback, and Japanese fails
      // with the reason.
      const jsLanguages = languages
        ? languages.filter((l) => !phonemizerMap.has(l))
        : noIdMapJsLanguages(this._config);
      this._noIdMapLanguages = languages ? null : jsLanguages;
      if (!languages) {
        this._unavailableLanguages.set("ja", NO_ID_MAP_JAPANESE);
      }
      let jsAdapter = null;
      if (jsLanguages.length > 0) {
        jsAdapter = await JsG2pAdapter.create(jsLanguages, this._config.phoneme_id_map);
        if (languages) {
          for (const lang of jsLanguages) {
            phonemizerMap.set(lang, jsAdapter);
          }
        }
      }

      // Chinese text goes whole to the Rust WASM, which splits digits and
      // Latin words in it into an English segment. Without the CMU dictionary
      // that segment is read letter by letter ("123" -> "1 2 3", Issue #847),
      // so the WASM gets the dictionary that the JS G2P has already loaded
      // for en. Models without zh and en never need it, and it is handed
      // over on the first Chinese request: it adds ~18 MB to the WASM memory,
      // which users of the model's other languages should not pay for.
      this._loadWasmEnglishDictionary = null;
      if (wasmAdapter && phonemizerMap.get("zh") === wasmAdapter && languages.includes("en")) {
        let pending = null;
        this._loadWasmEnglishDictionary = () => {
          pending ??= wasmAdapter.loadEnglishDictionary(piperPlusG2p.loadCmuDict).finally(() => {
            this._loadWasmEnglishDictionary = null;
          });
          return pending;
        };
      }

      this._phonemizer = new CompositePhonemizer({
        phonemizers: phonemizerMap,
        fallback: jsAdapter || wasmAdapter,
        detector: wasmAdapter || jsAdapter,
      });

      progress({ stage: "phonemizer", progress: 1, message: "Phonemizer ready." });

      // --- Done --------------------------------------------------------------

      this._initialized = true;

      // Warm the ORT session up in the background; every synthesis entry
      // point awaits _warmupPromise before its own inference.
      if (options.warmup !== false && !isWarmupDisabledByEnv()) {
        this._warmupPromise = this._runWarmup();
      }

      progress({ stage: "ready", progress: 1, message: "PiperPlus ready." });
    } catch (error) {
      // Clean up any partially-initialized resources so the instance
      // does not leak sessions, WASM memory, etc.
      this.dispose();
      throw error;
    }
  }

  /**
   * Whether config.json's `phoneme_type` is "openjtalk" (Issue #1082).
   * @private
   */
  _isOpenJTalk() {
    return this._phonemeType === "openjtalk";
  }

  /**
   * The phonemizer language of a request: `language` (options.language)
   * checked against the model, or the language detected in `text` when it
   * is not given (unchanged).
   *
   * - With language_id_map: `resolveLanguageCode` (src/language-code.js)
   *   gives `pt` or `pt-PT` for the Portuguese codes of
   *   docs/spec/pt-dialect-contract.toml and throws
   *   `piper-plus: language_id: unknown-language-code` for a code the map
   *   does not hold.
   * - Without it (a single-language model; an empty map {} is none): a
   *   code no G2P of the package reads (`xx`, a combination such as `ja-en`)
   *   throws `piper-plus: language_id: unknown-language-code`
   *   (checkG2pLanguageCode); any other code is warned about with a
   *   console.warn, once per instance, then goes to the phonemizer; there is no language
   *   id, so a `lid` the graph declares is fed as 0 ([runtime_feed] lid).
   *
   * An openjtalk model (#1082) is checked the same way, since the code
   * still picks the `lid`, but _textToPhonemeIds reads its text in Japanese
   * whatever the code is (inference-input-contract.toml [phoneme_type]).
   *
   * @param {string|undefined} language
   * @param {string} [text]
   * @returns {string}
   * @private
   */
  _requestLanguage(language, text) {
    if (!language) {
      return this._detectLanguage(text);
    }
    const languageIdMap = configLanguageIdMap(this._config);
    if (languageIdMap) {
      return resolveLanguageCode(language, languageIdMap);
    }
    // A code no G2P of the package reads is an error, not a warning
    // ([language_resolution] no_map_unknown_text_code), for an openjtalk
    // model too.
    checkG2pLanguageCode(language);
    if (!this._warnedLanguageWithoutIdMap) {
      this._warnedLanguageWithoutIdMap = true;
      console.warn(
        `[piper-plus] language "${language}" was given, but the model has no ` +
          `language_id_map, so no language id is used; ` +
          (this._isOpenJTalk()
            ? `an openjtalk model reads the text in Japanese.`
            : `it only picks the phonemizer.`)
      );
    }
    return phonemizerLanguage(language);
  }

  /**
   * Detect language of text via the composite phonemizer ("ja" for an
   * openjtalk model).
   * @private
   */
  _detectLanguage(text) {
    if (this._isOpenJTalk()) {
      return "ja";
    }
    const detected = this._phonemizer.detectLanguage(text);
    // When ja/zh were dropped by a failed WASM load, the remaining JS
    // detector no longer knows kana or CJK and reports such text as the
    // default Latin language. Name the dropped language instead, so
    // _textToPhonemeIds rejects it rather than reading it as English.
    const unavailable = this._unavailableLanguages;
    if (unavailable.has("ja") && KANA_RE.test(text)) {
      return "ja";
    }
    if (CJK_RE.test(text)) {
      if (unavailable.has("zh")) {
        return "zh";
      }
      // Han text the JS G2P reads as Chinese (a model without
      // language_id_map) stays Chinese.
      if (unavailable.has("ja") && detected !== "zh") {
        return "ja";
      }
    }
    return detected;
  }

  /**
   * Convert text to phoneme IDs (and optional prosody features).
   * Delegates to the appropriate adapter via CompositePhonemizer.
   * @private
   */
  async _textToPhonemeIds(text, language) {
    // An openjtalk model reads every text in Japanese, whatever language the
    // caller named (Python's PiperVoice ignores it too).
    if (this._isOpenJTalk()) {
      return this._phonemizer.encode(text, "ja");
    }
    // Without language_id_map (#1442, Python's _multilingual_languages /
    // _latin_language): the code sv adds Swedish to a "multilingual"
    // config's languages, and its text is read with the Swedish rules. A
    // code outside the languages (sv, zh, es, ... on "bilingual") picks no
    // rules: the text is read as if no code was given, Latin script in
    // English.
    const noMapLanguages = this._noIdMapLanguages;
    if (language && noMapLanguages && !this._unavailableLanguages.has(language)) {
      if (language === "sv" && defaultPhonemizerLanguages(this._config, "sv").includes("sv")) {
        return (await this._lazyJsAdapter("sv")).encode(text, "sv");
      }
      if (!noMapLanguages.includes(language)) {
        language = this._detectLanguage(text);
      }
    }
    const reason = this._unavailableLanguages.get(language);
    if (reason !== undefined) {
      throw new Error(`[piper-plus] Cannot synthesize "${language}": ${reason}`);
    }
    if (
      this._loadWasmEnglishDictionary &&
      (language || this._phonemizer.detectLanguage(text)) === "zh"
    ) {
      await this._loadWasmEnglishDictionary();
    }
    if (language === PT_EU && configLanguageIdMap(this._config)) {
      // language_id_map has no pt-PT key, so no phonemizer was set up for it
      // and the Rust WASM reads `pt` as Brazilian. The JS G2P has the
      // European one; it is rule based and made on the first request.
      return (await this._lazyJsAdapter(PT_EU)).encode(text, PT_EU);
    }
    return this._phonemizer.encode(text, language);
  }

  /**
   * The JS G2P adapter of one language (pt-PT, sv), made once.
   * @param {string} language
   * @returns {Promise<JsG2pAdapter>}
   * @private
   */
  _lazyJsAdapter(language) {
    let promise = this._lazyJsAdapters.get(language);
    if (!promise) {
      promise = JsG2pAdapter.create([language], this._config.phoneme_id_map).catch((err) => {
        this._lazyJsAdapters.delete(language);
        throw err;
      });
      this._lazyJsAdapters.set(language, promise);
    }
    return promise;
  }

  /**
   * Build a cached phoneme-ID → token reverse map from the current config.
   * The map is lazily built once per model load.
   * @private
   */
  _getPhonemeIdToTokenMap() {
    if (this._phonemeIdToTokenMap === undefined) {
      // The alias keys of a model trained with phoneme aliases name no id
      // (phoneme-alias-contract.toml [reverse_map]).
      this._phonemeIdToTokenMap = buildPhonemeIdToTokenMap(
        this._config?.phoneme_id_map ?? null,
        puaDisplayNames(),
        checkPhonemeIdAliases(this._config)
      );
    }
    return this._phonemeIdToTokenMap;
  }

  /**
   * The model's hop size: `audio.hop_size` from config.json, or
   * DEFAULT_HOP_SIZE (256) when it is missing or not positive. The trims and
   * the timing both convert frames with it.
   * @returns {number}
   * @private
   */
  _hopSize() {
    return resolveHopSize(this._config);
  }

  /**
   * Convert ONNX `durations` output to a TimingResult using the model's
   * phoneme ID map for human-readable phoneme tokens.
   *
   * The entries start at 0, the model's first sample: the caller shifts
   * them by its offset and the post-trim's front cut
   * (phoneme-timing-contract.toml [calculation.post_trim_offset]).
   *
   * @param {Float32Array} durations - Raw duration frames from ONNX
   * @param {number[]} phonemeIds - The ids the model was fed, Strategy A
   *   padding included (`_synthesizeIds`' `idsFed`): durations[i] is the
   *   duration of phonemeIds[i]. Pairing the pre-padding ids instead gave
   *   each phoneme the duration of the slot `frontPad` places earlier
   *   (Issue #1447, the #689 mistake). Should the lengths differ, both are
   *   cut to the shorter.
   * @returns {object} TimingResult
   * @private
   */
  _createTiming(durations, phonemeIds) {
    if (!durations) {
      return null;
    }

    const sampleRate = configSampleRate(this._config);
    const idToToken = this._getPhonemeIdToTokenMap();

    const minLen = Math.min(durations.length, phonemeIds.length);
    const tokens = new Array(minLen);
    for (let i = 0; i < minLen; i++) {
      tokens[i] = idToToken[phonemeIds[i]] ?? `ph_${i}`;
    }

    // Create a truncated durations view if needed.
    const alignedDurations =
      minLen === durations.length
        ? durations
        : durations.subarray
          ? durations.subarray(0, minLen)
          : Array.from(durations).slice(0, minLen);

    // Frames are hop_size samples long. This used DEFAULT_HOP_LENGTH (256)
    // while the trims used audio.hop_size, so a model with another hop got
    // timings that did not match its audio (issue #1084).
    const timing = durationsToTiming(alignedDurations, sampleRate, this._hopSize(), tokens);

    // Drop PAD / BOS / EOS entries (contract [calculation.special_ids]).
    // Applied after the walk, so the surviving entries keep their positions.
    return dropSpecialIdEntries(timing, phonemeIds.slice(0, minLen));
  }

  /**
   * Run ONNX inference.  Feeds exactly the inputs the loaded graph declares
   * (docs/spec/onnx-io-signature.toml [runtime_feed]):
   *   - input        (int64)   [1, seq_len]
   *   - input_lengths (int64)  [1]
   *   - scales       (float32) [3]
   *   - sid  (int64, when declared) speaker 0 (this API has no speaker id)
   *   - lid  (int64, when declared) the language_id_map id of the language
   *     (every Portuguese code takes the id of pt), or 0 without a language
   *     (warmup), without a map or for a detected language the map does not
   *     know
   *   - speaker_embedding / speaker_embedding_mask (when declared), see
   *     createSpeakerFeeds
   *   - prosody_features (int64, when declared) [1, seq_len, 3]
   *
   * `prosody_features` is fed whenever the model declares the input, as the
   * Python runtime does (docs/spec/inference-input-contract.toml
   * [prosody_features]): the A1/A2/A3 row of each phoneme id, or zeros when
   * `prosodyFeatures` is null. Rows that do not match the ids are refused
   * (`wrong-shape-time-dim`).
   *
   * The outputs are read by name (readSynthesisOutputs): no "output"
   * throws `piper-plus: output: missing`, a non-float32 "output" throws
   * `piper-plus: output: wrong-dtype`. A non-float32 "durations" is treated
   * as absent (null) with a `piper-plus: durations: wrong-dtype` warning,
   * logged once per `warnings` object (one per synthesis call); `warnings:
   * null` (the warmup) skips it.
   *
   * @returns {Promise<{ audio: Float32Array, durations: Float32Array|null }>}
   * @private
   */
  async _infer(
    phonemeIds,
    prosodyFeatures,
    { noiseScale, lengthScale, noiseW, language, speakerEmbedding, warnings }
  ) {
    if (this._speakerInputSession !== this._session) {
      this._refreshInputContract();
    }
    const request = { noiseScale, lengthScale, noiseW, language, speakerEmbedding };

    let results;
    try {
      results = await this._session.run(this._buildFeeds(phonemeIds, prosodyFeatures, request));
    } catch (e) {
      // Detect WebGPU int64 kernel failure and fall back to WASM
      if (
        this._sessionManager?.currentProvider === "webgpu" &&
        e?.message?.includes("Unsupported data type")
      ) {
        console.warn(
          "[piper-plus] WebGPU inference failed (likely int64 unsupported). " +
            "Recreating session with WASM backend.",
          e.message
        );
        if (typeof this._session.release === "function") {
          await this._session.release();
        }
        // Force WASM by removing GPU reference
        this._sessionManager._gpu = undefined;
        this._session = await this._sessionManager.createSession(this._modelUrl);
        // The recreated session gets feeds built from its own graph.
        this._refreshInputContract();
        results = await this._session.run(this._buildFeeds(phonemeIds, prosodyFeatures, request));
      } else {
        throw e;
      }
    }
    const { audio, durations, durationsWarning } = readSynthesisOutputs(results);
    if (durationsWarning && warnings !== null) {
      if (warnings === undefined) {
        console.warn(`[piper-plus] ${durationsWarning}`);
      } else if (!warnings.durations) {
        warnings.durations = true;
        console.warn(`[piper-plus] ${durationsWarning}`);
      }
    }
    return { audio, durations };
  }

  /**
   * The feeds of one run, from the input contract of the current session.
   * @private
   */
  _buildFeeds(
    phonemeIds,
    prosodyFeatures,
    { noiseScale, lengthScale, noiseW, language, speakerEmbedding }
  ) {
    const ort = this._ort;
    const contract = this._speakerInputContract;
    const feeds = {
      input: new ort.Tensor(
        "int64",
        new BigInt64Array(Array.from(phonemeIds, (id) => BigInt(id))),
        [1, phonemeIds.length]
      ),
      input_lengths: new ort.Tensor("int64", new BigInt64Array([BigInt(phonemeIds.length)]), [1]),
      scales: new ort.Tensor("float32", new Float32Array([noiseScale, lengthScale, noiseW]), [3]),
    };

    // sid / lid whenever the graph declares them; the config decides only
    // the language id's value, never whether lid is fed. pt-PT and the other
    // Portuguese codes take the id of pt (docs/spec/pt-dialect-contract.toml).
    const languageIdMap = configLanguageIdMap(this._config);
    const lidValue = language && languageIdMap ? languageId(language, languageIdMap) : undefined;
    Object.assign(feeds, createIdFeeds(ort, contract, { languageId: lidValue }));

    // An embedding for a graph without speaker_embedding is not fed and is
    // not an error (docs/spec/inference-input-contract.toml
    // [speaker_embedding.api] undeclared_input): warned once per voice.
    if (speakerEmbedding && !contract.embedding && !this._warnedEmbeddingWithoutInput) {
      this._warnedEmbeddingWithoutInput = true;
      console.warn(
        "[piper-plus] speakerEmbedding was given, but the model has no " +
          "speaker_embedding input; it is not used"
      );
    }
    Object.assign(feeds, createSpeakerFeeds(ort, contract, speakerEmbedding));

    // A model that declares prosody_features always gets it: the G2P rows,
    // or zeros without them (a missing input fails the run).
    if (contract.prosody) {
      feeds.prosody_features = new ort.Tensor(
        "int64",
        prosodyFeedData(prosodyFeatures, phonemeIds.length),
        [1, phonemeIds.length, 3]
      );
    }
    return feeds;
  }

  /**
   * ORT グラフ最適化キャッシュをバックグラウンドで温める。
   * 本番と同程度の形状 (長さ100) でダミー推論を実行する。
   *
   * Constants pinned by docs/spec/ort-session-contract.toml — see
   * `WARMUP_*` exports above and test/js/test-ort-session-contract.js.
   * @private
   */
  async _runWarmup(runs = WARMUP_DEFAULT_RUNS) {
    // dispose() (or a WASM fallback that replaces the session) ends the
    // warmup: it only warms the session it started with.
    const session = this._session;
    const dummyIds = new Array(WARMUP_PHONEME_LENGTH);
    dummyIds[0] = WARMUP_BOS_TOKEN; // BOS
    for (let i = 1; i < WARMUP_PHONEME_LENGTH - 1; i++) {
      dummyIds[i] = WARMUP_DUMMY_PHONEME;
    }
    dummyIds[WARMUP_PHONEME_LENGTH - 1] = WARMUP_EOS_TOKEN; // EOS

    for (let i = 0; i < runs; i++) {
      if (!session || this._session !== session) {
        return;
      }
      try {
        await this._infer(dummyIds, null, {
          noiseScale: WARMUP_NOISE_SCALE,
          lengthScale: WARMUP_LENGTH_SCALE,
          noiseW: WARMUP_NOISE_W,
          // The warmup does not log the durations warning
          // ([runtime_feed] durations: "a warmup may skip it").
          warnings: null,
        });
      } catch (e) {
        if (this._session === session) {
          console.warn(`[piper-plus] warmup run ${i + 1}/${runs} failed:`, e);
        }
        return;
      }
    }
  }

  /**
   * Guard that throws if the instance has not been initialized.
   * @private
   */
  _assertReady() {
    if (!this._initialized) {
      throw new Error("PiperPlus is not initialized. Call PiperPlus.initialize() first.");
    }
  }

  /** Refresh capabilities whenever a new ONNX session is installed. */
  _refreshInputContract() {
    // speaker_embedding / mask / sid / lid / prosody_features as the graph
    // declares them (docs/spec/onnx-io-signature.toml [runtime_feed]).
    // The speaker_embedding width is resolved here, from the graph and
    // config.json: a dynamic width without speaker_embedding_dim fails the
    // load with `piper-plus: speaker_embedding: dim-unknown` (Issue #1082).
    const contract = readInputContract(this._session, this._config);
    this._speakerInputContract = contract;
    this._speakerInputSession = this._session;
    this._hasSpeakerEmbedding = contract.embedding !== null;
    this._hasProsodyFeatures = contract.prosody;
  }
}
