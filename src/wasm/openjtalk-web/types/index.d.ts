// Type definitions for piper-plus
// Browser-based multilingual neural TTS with VITS

// ---------------------------------------------------------------------------
// Language type
// ---------------------------------------------------------------------------

/** Supported language codes. */
export type Language = 'ja' | 'en' | 'zh' | 'ko' | 'es' | 'fr' | 'pt' | 'sv';

/**
 * Codes accepted as `language`: the supported codes and the Portuguese codes
 * of docs/spec/pt-dialect-contract.toml (`pt-BR` / `pt-br` = Brazilian,
 * `pt-PT` / `pt-pt` = European; all take the language id of `pt`).
 */
export type LanguageCode = Language | 'pt-BR' | 'pt-br' | 'pt-PT' | 'pt-pt';

// ---------------------------------------------------------------------------
// ModelConfig
// ---------------------------------------------------------------------------

/** Audio section of the model configuration. */
export interface ModelConfigAudio {
  sample_rate: number;
  quality?: string;
}

/**
 * Inference parameters from the model configuration. Any key may be absent:
 * an absent key falls back to 0.4 / 1.0 / 0.5. `noise_scale_w` is the legacy
 * name of `noise_w`, read only when `noise_w` is absent.
 */
export interface ModelConfigInference {
  noise_scale?: number;
  length_scale?: number;
  noise_w?: number;
  /** Legacy name of noise_w. */
  noise_scale_w?: number;
}

/** Model configuration loaded from the companion JSON file. */
export interface ModelConfig {
  audio: ModelConfigAudio;
  /** Optional; scales the caller does not give come from here, then 0.4 / 1.0 / 0.5. */
  inference?: ModelConfigInference;
  phoneme_id_map: Record<string, number[]>;
  /**
   * Models trained with phoneme aliases: alias key → canonical key, both
   * phoneme_id_map keys with the same ids. Absent in published models. A
   * value that breaks these rules fails PiperPlus.initialize() with
   * `piper-plus: config: phoneme_id_aliases: ...`.
   */
  phoneme_id_aliases?: Record<string, string>;
  /**
   * Absent = "multilingual". Only "openjtalk", "bilingual" (read as
   * multilingual) and "multilingual" load; any other value fails
   * PiperPlus.initialize() with `piper-plus: config: unsupported-phoneme-type`.
   */
  phoneme_type?: PhonemeType;
  /**
   * Width of the speaker_embedding input. Checked against a static width in
   * the model (`config-dim-mismatch` when different); required when the
   * model declares a dynamic width (`dim-unknown` without it).
   */
  speaker_embedding_dim?: number;
  phoneme_map?: Record<string, string>;
  num_symbols: number;
  num_speakers: number;
  num_languages?: number;
  speaker_id_map?: Record<string, number>;
  language_id_map?: Record<string, number>;
  prosody_num_symbols?: number;
  prosody_id_map?: Record<string, number[]>;
  dataset?: string;
  piper_version?: string;
  espeak?: { voice: string };
  language?: { code: string };
}

// ---------------------------------------------------------------------------
// Progress types
// ---------------------------------------------------------------------------

/**
 * Progress information emitted during PiperPlus initialization.
 *
 * The implementation currently emits `model`, `phonemizer`, and `ready`.
 * `init` is retained in the public union for compatibility with older
 * consumers and is not currently emitted by the implementation.
 */
export interface ProgressInfo {
  stage: 'model' | 'phonemizer' | 'ready' | 'init';
  progress: number;
  message: string;
}

/** Progress information emitted during model download. */
export interface ModelDownloadProgress {
  loaded: number;
  total: number;
  percentage: number;
}

// ---------------------------------------------------------------------------
// PiperPlus options
// ---------------------------------------------------------------------------

/** Options for PiperPlus.initialize(). */
export interface PiperPlusOptions {
  /** HuggingFace model name, pinned base alias, or direct URL to an ONNX file. */
  model: string;
  /** onnxruntime-web instance. When omitted, globalThis.ort is used. */
  ort?: any;
  /** Progress callback invoked during initialization. */
  onProgress?: (info: ProgressInfo) => void;
  /** Custom URL for the Rust WASM G2P module. */
  wasmG2pUrl?: string;
  /** Async WASM module loader for dependency injection; takes precedence over wasmG2pUrl. */
  wasmLoader?: () => Promise<unknown>;
  /**
   * Print the usage notice of models with terms (e.g. Tsukuyomi-chan) with
   * console.warn, once per page / process. Default: true. In Node,
   * PIPER_PLUS_DISABLE_MODEL_NOTICE=1 also suppresses it.
   */
  showModelNotice?: boolean;
  /**
   * Run the ORT warmup inferences (docs/spec/ort-session-contract.toml) in
   * the background after the model is loaded; the first synthesis waits for
   * them. Default: true. In Node, PIPER_PLUS_DISABLE_WARMUP=1 (or true / yes)
   * also skips them.
   */
  warmup?: boolean;
}

/** Options for PiperPlus.synthesize(). */
export interface SynthesizeOptions {
  /**
   * Target language. Omit, or pass `''`, for auto-detection. A code the
   * model's language_id_map lacks, or a combined code such as `ja-en`, is
   * rejected (`piper-plus: language_id: unknown-language-code`); a model
   * without the map (or with an empty `{}`) rejects a code no G2P of the
   * package reads the same way, and warns once for any other code.
   */
  language?: LanguageCode | '';
  /**
   * Controls speaker variation. Default: config.json `inference.noise_scale`,
   * else 0.4. Must be in [0, 5] (0 is deterministic).
   *
   * The three scales are checked after the config.json defaults are filled
   * in, before any inference; a value outside its range (NaN and infinities
   * included) rejects with a `RangeError` whose message starts with
   * `piper-plus: scales: noise-scale-out-of-range` (or
   * `length-scale-out-of-range` / `noise-w-out-of-range`) and names the value
   * and the range. See docs/spec/inference-input-contract.toml [scales].
   */
  noiseScale?: number;
  /**
   * Controls speech speed. Default: config.json `inference.length_scale`,
   * else 1.0. Must be in (0, 5]. The SSML `<prosody rate>` multiplier is
   * applied after the check, so the product may exceed 5.
   */
  lengthScale?: number;
  /**
   * Controls phoneme duration variation. Default: config.json
   * `inference.noise_w` (or the legacy `noise_scale_w`), else 0.5. Must be in
   * [0, 5] (0 is deterministic).
   */
  noiseW?: number;
  /**
   * Optional speaker embedding for voice cloning (dimension must match the model,
   * L2-normalized). It is fed as the VITS `speaker_embedding` tensor, with
   * `speaker_embedding_mask` = 1 when the model declares a mask. Without it,
   * a model that declares `speaker_embedding` gets zeros of the width
   * resolved when the voice was loaded (the model's static width, or
   * config.json `speaker_embedding_dim` for a dynamic one) and mask 0. A
   * length other than that width is refused before inference with an Error
   * whose message starts with `piper-plus: speaker_embedding: wrong-dim`, and
   * a value that is not a Float32Array, or that holds NaN or an infinity,
   * with a TypeError starting with `piper-plus: speaker_embedding:
   * wrong-dtype`. A model without a `speaker_embedding` input does not use
   * the embedding (a console warning, once per instance; not an error).
   * Mirrors the `--speaker-embedding` flag in Python / Rust / Go / C# /
   * C++ runtimes.
   */
  speakerEmbedding?: Float32Array;
  /**
   * Disable SSML auto-detection (treat `<speak>` input as plain text).
   * Default: `true` — strings starting with `<speak` are auto-dispatched
   * to {@link PiperPlus.synthesizeSsml}.
   */
  ssml?: boolean;
  /**
   * Seconds of silence (default 0.2), as the Python runtime's
   * `sentence_silence`: after every sentence of a plain text (`synthesize`,
   * `synthesizeWithVoiceCloning`, `synthesizeFromReferenceAudio`), the last
   * one included, at the end of every `synthesizeStreaming` chunk, and at the
   * end of an SSML document's audio (`synthesizeSsml`, or `synthesize` /
   * `synthesizeStreaming` of an SSML text). It is
   * trunc(sentenceSilence * sample_rate) samples after a sentence; 0 adds
   * none. Must be a finite number >= 0.
   */
  sentenceSilence?: number;
}

/** Parameters for PiperPlus.synthesizeFromReferenceAudio(). */
export interface SynthesizeFromReferenceAudioParams {
  /** Text to synthesize. */
  text: string;
  /**
   * Reference audio that the SpeakerEncoder encodes into a speaker
   * embedding. AudioBuffer auto-resamples to 16 kHz; Float32Array is
   * assumed mono at `sampleRate` (default 16000).
   */
  referenceWav: AudioBuffer | Float32Array;
  /** Initialised SpeakerEncoder (reuse across requests). */
  encoder: SpeakerEncoder;
  /** Sample rate when `referenceWav` is a Float32Array. */
  sampleRate?: number;
  /** Forwarded to synthesize(); speakerEmbedding is set automatically. */
  options?: SynthesizeOptions;
}

/** Options for PiperPlus.synthesizeStreaming(). */
export interface StreamingSynthesizeOptions extends SynthesizeOptions {
  /** Called with each generated audio chunk. */
  onChunk?: (chunk: Float32Array) => void;
  /**
   * Stops the stream at the next sentence boundary (never inside a
   * sentence): no further chunk is synthesized or handed over, and the
   * Promise rejects with `signal.reason` ("AbortError" by default), as
   * fetch() does. An already aborted signal rejects before any synthesis.
   */
  signal?: AbortSignal;
}

// ---------------------------------------------------------------------------
// Short-text mitigation helpers (Strategy A + B)
// Numeric constants (MIN_PHONEME_IDS, MIN_BODY_FOR_STRATEGY_A,
// TRIM_EOS_MAX_FRAMES, DEFAULT_HOP_SIZE) live in the AUTO-GENERATED block
// at the bottom of this file — projected from src/short-text.js, which
// src/index.js re-exports.
// ---------------------------------------------------------------------------

/**
 * Strategy A: Pad short phoneme ID sequences with silence tokens.
 *
 * Inserts pause tokens (ID = 0) evenly after BOS and before EOS until
 * the sequence reaches MIN_PHONEME_IDS length. The result also carries
 * `frontPad` and `backPad` so the durations-based post-trim can locate
 * the padding precisely (added in 0.5.0; existing fields are unchanged).
 */
export function padPhonemeIds(
  phonemeIds: number[],
  prosodyFeatures: number[][] | null,
): {
  phonemeIds: number[];
  prosodyFeatures: number[][] | null;
  wasPadded: boolean;
  /** Pad tokens inserted after BOS (0 when wasPadded is false). */
  frontPad: number;
  /** Pad tokens inserted before EOS (0 when wasPadded is false). */
  backPad: number;
};

/**
 * Strategy A precise post-trim: drop padding-induced samples using the
 * model's `durations` output. Mirrors the cross-runtime contract — every
 * runtime trims by the same number of samples for the same inputs
 * (issue #356).
 *
 * Returns the input unchanged when arguments are inconsistent (null
 * `durations`, non-positive `hopSize`, or fewer durations than
 * `1 + frontPad + backPad + 1`).
 */
export function trimPaddingByDurations(
  audio: Float32Array,
  durations: ArrayLike<number> | null,
  frontPad: number,
  backPad: number,
  hopSize: number,
  eosMaxFrames?: number,
): Float32Array;

/**
 * Tier 1 workaround for Issue #499: trim the EOS region from the tail for
 * **every** inference path (long-text included).
 *
 * `VitsModel.infer()` expands attention with `ceil(w)` but exposes the raw
 * float `w` as the `durations` output. The EOS frame(s) generated under
 * `ceil` carry decoder leakage that sounds like the final syllable was
 * repeated. {@link trimPaddingByDurations} drops the EOS region only when
 * Strategy A short-text padding was applied; this helper applies the same
 * drop to every other inference path so long-text outputs do not retain
 * the audible doubled tail.
 *
 * Returns input unchanged when arguments are inconsistent (null/empty
 * `durations`, non-positive `hopSize`, `ceil(durations[-1]) <= eosMaxFrames`,
 * or the computed trim would consume the whole buffer).
 */
export function trimEosRegion(
  audio: Float32Array,
  durations: ArrayLike<number> | null,
  hopSize: number,
  eosMaxFrames?: number,
): Float32Array;

/**
 * Strategy A (post-step): Trim leading and trailing silence from model
 * output. Used as a fallback when the model does not expose a `durations`
 * output.
 *
 * The decision is made on the peak-normalised int16 samples the WAV writer
 * stores (scale = 32767 / max(0.01, peak), as `AudioResult.toWav`), so it
 * does not depend on the model's output level; the cut is applied to the
 * float samples. See {@link rmsTrimRange} for the rule. Keeps at least
 * TRIM_MIN_SAMPLES (2205) to avoid producing empty audio.
 */
export function trimSilence(audio: Float32Array, windowSize?: number): Float32Array;

/**
 * The range `[start, end)` the RMS silence trim keeps, read from
 * peak-normalised int16 audio (the rule of `_trim_silence` in the Python
 * runtime, docs/spec/short-text-contract.toml `[trim]`).
 *
 * Length <= 2205: everything. Otherwise non-overlapping `windowSize`-sample
 * windows from 0 (the remainder is not judged); a window is sound when the
 * RMS of `s / 32768` is above 0.01. No sound window: the first 2205
 * samples. Otherwise from the first to the end of the last sound window,
 * widened around its centre to 2205 samples when shorter.
 */
export function rmsTrimRange(
  pcm16: ArrayLike<number>,
  windowSize?: number,
): [number, number];

/**
 * The hop size the trims and the timing convert frames with: `audio.hop_size`
 * of config.json, or DEFAULT_HOP_SIZE (256) when it is missing or not a
 * positive number.
 */
export function resolveHopSize(config: unknown): number;

/** Options for {@link applyPostTrim}: the padding of the inference and the hop size. */
export interface PostTrimOptions {
  wasPadded: boolean;
  frontPad: number;
  backPad: number;
  hopSize: number;
}

/**
 * The post-trim of one inference, in the order of the Python runtime: a
 * padded input is cut by its durations (or, without durations, by the RMS
 * trim); an unpadded input with durations loses its EOS region (Issue #499).
 *
 * The float samples are cut as they are. `peak` is the peak of the whole
 * model output before the cut: the int16 conversion scales by it
 * (`new AudioResult(audio, sampleRate, timing, peak)`), as the Python runtime
 * converts the whole output to int16 before the trim (#1084).
 *
 * `frontTrimSamples` is what the durations-based padding trim cut from the
 * start of the output (BOS + the front padding), else 0. The phoneme timing
 * of the inference shifts back by it (Issue #1447).
 */
export function applyPostTrim(
  audio: Float32Array,
  durations: ArrayLike<number> | null,
  options: PostTrimOptions,
): { audio: Float32Array; peak: number; frontTrimSamples: number };

/**
 * Strategy B: Adjust noise scales for short inputs.
 *
 * For inputs shorter than MIN_PHONEME_IDS, attenuate noiseScale and
 * noiseW proportionally while keeping lengthScale unchanged.
 */
export function adjustScalesForShortInput(
  phonemeCount: number,
  noiseScale: number,
  noiseW: number,
): { noiseScale: number; noiseW: number };

// ---------------------------------------------------------------------------
// PiperPlus
// ---------------------------------------------------------------------------

/** High-level TTS API that orchestrates phonemization, ONNX inference, and audio output. */
export class PiperPlus {
  /** Use PiperPlus.initialize() instead. */
  private constructor();

  /**
   * Initialize PiperPlus. Downloads (and caches) the ONNX model and config,
   * initializes the WASM phonemizer, then creates an ONNX inference session.
   */
  static initialize(options: PiperPlusOptions): Promise<PiperPlus>;

  /**
   * Synthesize speech from text. When the input starts with `<speak`
   * (and `options.ssml !== false`), automatically dispatches to
   * {@link PiperPlus.synthesizeSsml}.
   *
   * Plain text is split into sentences ({@link TextChunker.split}) and each
   * sentence is phonemized and synthesized on its own, as
   * {@link PiperPlus.synthesizeStreaming} does (Issue #1503): the samples
   * are the `synthesizeStreaming` chunks joined, each sentence's audio
   * followed by `sentenceSilence` seconds of silence (default 0.2). The
   * `timing` shifts each sentence's entries by the samples before it
   * (silences included), and its `total_duration_ms` is the length of the
   * returned audio. A text with no sentence (only whitespace) gives empty
   * audio.
   */
  synthesize(text: string, options?: SynthesizeOptions): Promise<AudioResult>;

  /**
   * Synthesize speech from an SSML document.
   *
   * Parses the input via `parseSsml`, iterates segments, runs inference
   * once per text segment with the segment-local `length_scale` (from
   * `<prosody rate>`), and concatenates the audio with silence between
   * segments (from `<break>`).
   *
   * Plain-text input is treated as a single text segment.
   *
   * @returns AudioResult whose `timing` is always `null` (multi-segment
   *   timing is intentionally out of scope).
   */
  synthesizeSsml(ssmlText: string, options?: SynthesizeOptions): Promise<AudioResult>;

  /**
   * Synthesize speech with voice cloning from a speaker embedding.
   * @param text - Text to synthesize.
   * @param speakerEmbedding - Speaker embedding from SpeakerEncoder.encode().
   * @param options - Synthesis options (same as synthesize).
   * @deprecated Use `synthesize(text, { ..., speakerEmbedding })` instead.
   *   Kept for backward compatibility; will be removed in a future
   *   major release.
   */
  synthesizeWithVoiceCloning(text: string, speakerEmbedding: Float32Array, options?: SynthesizeOptions): Promise<AudioResult>;

  /**
   * High-level voice-cloning helper: encodes the reference audio with the
   * provided SpeakerEncoder, then synthesises text with the resulting
   * speaker embedding. Mirrors `--reference-audio` /
   * `--speaker-encoder-model` in Python / Rust / Go / C# / C++.
   */
  synthesizeFromReferenceAudio(params: SynthesizeFromReferenceAudioParams): Promise<AudioResult>;

  /**
   * Symbols the phonemizer produces for `text` that the loaded model's
   * phoneme ID map lacks (synthesize() leaves them out silently). Includes
   * unmapped whitespace and punctuation. Each symbol once, first-seen order.
   */
  findDroppedSymbols(text: string, options?: { language?: LanguageCode | '' }): Promise<string[]>;

  /** Streaming synthesis -- splits text into sentences and invokes onChunk for each chunk. */
  synthesizeStreaming(text: string, options?: StreamingSynthesizeOptions): Promise<void>;

  /** Release all held resources (ONNX session, phonemizer, etc.). */
  dispose(): void;

  /** Whether the instance has been fully initialized. */
  readonly isInitialized: boolean;

  /** Model configuration (config.json contents), or null before initialization. */
  readonly config: ModelConfig | null;

  /**
   * Phonemizer kind selected by config.json `phoneme_type` ("bilingual" and
   * an absent key are "multilingual"), or null before initialization.
   * "openjtalk" reads every text with the Japanese phonemizer of the Rust
   * WASM G2P, whatever `language` is given, as the Python runtime does.
   */
  readonly phonemeType: PhonemizerKind | null;
}

// ---------------------------------------------------------------------------
// config.json interpretation (docs/spec/inference-input-contract.toml)
// ---------------------------------------------------------------------------

/** config.json `phoneme_type` values that load. */
export type PhonemeType = 'openjtalk' | 'bilingual' | 'multilingual';

/** The phonemizer a phoneme_type selects. */
export type PhonemizerKind = 'openjtalk' | 'multilingual';

/** Scales fed to the model's `scales` input. */
export interface ResolvedScales {
  noiseScale: number;
  lengthScale: number;
  noiseW: number;
}

/**
 * Scales to feed: each value given in `explicit` (not undefined / null), else
 * config.json `inference` (`noise_w`, else the legacy `noise_scale_w`), else
 * DEFAULT_NOISE_SCALE / DEFAULT_LENGTH_SCALE / DEFAULT_NOISE_W.
 */
export function resolveScales(
  config: Partial<ModelConfig> | null | undefined,
  explicit?: { noiseScale?: number | null; lengthScale?: number | null; noiseW?: number | null },
): ResolvedScales;

/**
 * Phonemizer kind of config.json `phoneme_type` ("multilingual" when absent).
 * Throws `piper-plus: config: unsupported-phoneme-type (...)` for any value
 * other than the exact lowercase "openjtalk" / "bilingual" / "multilingual".
 */
export function resolvePhonemeType(config: Partial<ModelConfig> | null | undefined): PhonemizerKind;

/**
 * Width of the speaker_embedding input: the static `graphDim`, checked against
 * config.json `speaker_embedding_dim`, or the config value when `graphDim` is
 * dynamic (a string, -1 or 0). Null when the model has no such input
 * (`graphDim` null, or `options.hasInput` false). Throws
 * `piper-plus: speaker_embedding: <code> (...)` with code
 * `invalid-config-dim`, `config-dim-mismatch` or `dim-unknown`. A config read
 * from text by the package (PiperPlus.initialize(), the Node CLI) refuses a
 * non-integer literal such as `192.0` with `invalid-config-dim`, although
 * JSON.parse gives it as 192.
 */
export function resolveSpeakerEmbeddingDim(
  graphDim: number | string | null | undefined,
  config: Partial<ModelConfig> | null | undefined,
  options?: { hasInput?: boolean },
): number | null;

// ---------------------------------------------------------------------------
// Phoneme timing
// ---------------------------------------------------------------------------

/** Timing information for a single phoneme. */
export interface PhonemeTimingInfo {
  /** Phoneme token (default: `ph_0`, `ph_1`, ... indices). */
  phoneme: string;
  /** Start time in milliseconds from the beginning of the utterance. */
  start_ms: number;
  /** End time in milliseconds from the beginning of the utterance. */
  end_ms: number;
  /** Duration in milliseconds. */
  duration_ms: number;
}

/** Complete timing result for a synthesized utterance. */
export interface TimingResult {
  phonemes: PhonemeTimingInfo[];
  total_duration_ms: number;
  sample_rate: number;
}

/**
 * Convert ONNX duration tensor output to phoneme timing information.
 *
 * @param durations - Frame counts from the ONNX `durations` output tensor
 * @param sampleRate - Audio sample rate (e.g. 22050)
 * @param hopLength - STFT hop length (default: 256 for VITS medium)
 * @param phonemeTokens - Optional phoneme names; defaults to `ph_0`, `ph_1`, …
 * @throws {TypeError} If sampleRate or hopLength are not finite positive numbers
 * @throws {RangeError} If phonemeTokens length differs from durations length
 *
 * @example
 * const durations = new Float32Array([10, 15, 12]);
 * const timing = durationsToTiming(durations, 22050);
 * // timing.phonemes[0] = { phoneme: "ph_0", start_ms: 0, end_ms: 116.1, duration_ms: 116.1 }
 *
 * @example
 * // With explicit phoneme tokens
 * const timing = durationsToTiming(durations, 22050, 256, ["a", "e", "i"]);
 * // timing.phonemes[0].phoneme === "a"
 */
export function durationsToTiming(
  durations: Float32Array | number[],
  sampleRate: number,
  hopLength?: number,
  phonemeTokens?: string[] | null,
): TimingResult;

/** Serialize a TimingResult to pretty-printed JSON (matches Rust/Go output). */
export function timingToJson(result: TimingResult): string;

/** Serialize a TimingResult to compact single-line JSON. */
export function timingToJsonCompact(result: TimingResult): string;

/** Serialize a TimingResult to TSV (matches Rust/Go output). */
export function timingToTsv(result: TimingResult): string;

/** Serialize a TimingResult to SRT subtitle format (matches Rust output). */
export function timingToSrt(result: TimingResult): string;

/**
 * STFT hop length used by VITS medium-quality models.
 *
 * NOTE: this is re-exported from `./timing.js` (not declared as `export const`
 * in `src/index.js`), so it stays as a hand-written declaration here. The
 * AUTO-GENERATED block at the bottom of this file only covers
 * `export const NAME = VALUE` declarations from `src/index.js` and
 * `src/short-text.js`.
 */
export const DEFAULT_HOP_LENGTH: number;

/**
 * Build a reverse lookup map from phoneme ID to phoneme token string.
 *
 * Given a model config's `phoneme_id_map` (phoneme string → list of IDs),
 * returns a flat `{ id: string }` map for efficient reverse lookup. When
 * multiple IDs point to the same phoneme, the first occurrence wins.
 *
 * PUA characters (U+E000–U+F8FF) without an explicit `puaToMultiChar`
 * mapping are rendered as `U+XXXX`.
 *
 * Keys listed in `phonemeIdAliases` (config.json `phoneme_id_aliases`) are
 * skipped, so an id shows its canonical key
 * (docs/spec/phoneme-alias-contract.toml [reverse_map]).
 *
 * @param phonemeIdMap - Model config's phoneme_id_map
 * @param puaToMultiChar - Optional PUA char → multi-char name mapping
 * @param phonemeIdAliases - Optional config phoneme_id_aliases (alias key → canonical key)
 * @returns Flat ID → display name map
 *
 * @example
 * const map = buildPhonemeIdToTokenMap({ "a": [7], "k": [10] });
 * // { 7: "a", 10: "k" }
 */
export function buildPhonemeIdToTokenMap(
  phonemeIdMap: Record<string, number[]> | null | undefined,
  puaToMultiChar?: Record<string, string> | null,
  phonemeIdAliases?: Record<string, string> | null,
): Record<number, string>;

// ---------------------------------------------------------------------------
// AudioResult
// ---------------------------------------------------------------------------

/** Wraps raw audio samples and provides playback, encoding, and download helpers. */
export class AudioResult {
  /**
   * @param samples - Audio sample data (range: -1.0 to 1.0)
   * @param sampleRate - Sample rate in Hz (default: 22050)
   * @param timing - Phoneme timing info, or null if unavailable
   * @param peak - Peak of the whole model output when `samples` is what is
   *   left after the post-trim; `toWav()` scales by it. Null: the peak of
   *   `samples`.
   */
  constructor(
    samples: Float32Array,
    sampleRate?: number,
    timing?: TimingResult | null,
    peak?: number | null,
  );

  /** Audio sample data. */
  readonly samples: Float32Array;

  /** Sample rate in Hz. */
  readonly sampleRate: number;

  /** Duration of the audio in seconds. */
  readonly duration: number;

  /**
   * Phoneme timing information for lip-sync / subtitle / karaoke use cases.
   * Returns `null` if the ONNX model does not output a `durations` tensor.
   *
   * The object is deeply frozen — attempts to mutate any field throw
   * `TypeError` in strict mode.
   *
   * @example
   * const result = await piper.synthesize("Hello");
   * if (result.hasTimingInfo) {
   *   for (const p of result.timing.phonemes) {
   *     console.log(`${p.phoneme}: ${p.start_ms}ms–${p.end_ms}ms`);
   *   }
   * }
   */
  readonly timing: TimingResult | null;

  /** Whether phoneme timing information is available for this result. */
  readonly hasTimingInfo: boolean;

  /** Play the audio through the browser's audio output. Resolves when playback finishes. */
  play(): Promise<void>;

  /** Generate a WAV Blob (audio/wav) with the samples of `toWav()`. */
  toBlob(): Blob;

  /**
   * Generate a WAV ArrayBuffer (PCM 16-bit, mono). The samples are
   * peak-normalized bit for bit as every runtime writes them
   * (docs/spec/audio-parity-contract.toml [int16_conversion]): scaled in
   * float32 by `float32(32767 / max(0.01, peak))`, clamped to ±32767 and
   * truncated toward zero. `samples` and `play()` keep the model output.
   * The audio of several sentences from `PiperPlus.synthesize()` is scaled
   * sentence by sentence, each by the peak of its own model output, and the
   * sentence silences are 0, as the Python runtime writes it.
   */
  toWav(): ArrayBuffer;

  /** Trigger a file download of the audio as a WAV file. */
  download(filename?: string): void;
}

// ---------------------------------------------------------------------------
// ModelManager
// ---------------------------------------------------------------------------

/** Options for the ModelManager constructor. */
export interface ModelManagerOptions {
  /** IndexedDB database name for caching. Default: 'piper-plus-models'. */
  cachePrefix?: string;
  /** Recompute a stored SHA-256 hash on cache hits. Default: false. */
  verifyOnCacheHit?: boolean;
  /**
   * Let loadModel() print a model's usage notice with console.warn, once per
   * page / process. Default: true. In Node, PIPER_PLUS_DISABLE_MODEL_NOTICE=1
   * also suppresses it.
   */
  showModelNotice?: boolean;
}

// ---------------------------------------------------------------------------
// SpeakerEncoder
// ---------------------------------------------------------------------------

/** Options for SpeakerEncoder.initialize(). */
export interface SpeakerEncoderOptions {
  /** URL to the speaker encoder ONNX model. Required unless modelData is given. */
  modelUrl?: string;
  /** Model bytes, used instead of modelUrl (e.g. after verifying a download's hash). */
  modelData?: ArrayBuffer | Uint8Array;
  /**
   * Feature front end (default "mel", shared with the Rust/Go/C# runtimes).
   * "kaldi-fbank" reproduces the public zs-v1 base's CAM++ recipe (kaiser_best
   * resample, Kaldi fbank, mean subtraction) and L2-normalizes the embedding.
   */
  frontEnd?: "mel" | "kaldi-fbank";
  /** onnxruntime-web instance (defaults to globalThis.ort). */
  ort?: any;
}

/**
 * Speaker encoder for voice cloning.
 * Loads a compatible ECAPA-TDNN or CAM++ ONNX model and extracts embeddings
 * from audio. The output dimension comes from the loaded model (192 for the
 * public zs-v1 CAM++ encoder; legacy exports may use 256-dim ECAPA-TDNN).
 */
export class SpeakerEncoder {
  private constructor();

  /** Initialize the speaker encoder with an ONNX model. */
  static initialize(options: SpeakerEncoderOptions): Promise<SpeakerEncoder>;

  /**
   * Encode audio into a speaker embedding vector.
   * @param audio - AudioBuffer (channels averaged to mono, auto-resampled) or Float32Array (mono 16kHz).
   * @param sampleRate - Sample rate when audio is Float32Array (default: 16000).
   * @returns Speaker embedding whose dimension is declared by the loaded model.
   */
  encode(audio: AudioBuffer | Float32Array, sampleRate?: number): Promise<Float32Array>;

  /** Release resources held by this encoder. */
  dispose(): void;
}

// ---------------------------------------------------------------------------
// ModelManager
// ---------------------------------------------------------------------------

/** Result returned by ModelManager.loadModel() and getFromCache(). */
export interface ModelLoadResult {
  modelData: ArrayBuffer;
  config: ModelConfig;
  /**
   * Usage notice lines of the model (see getModelNotice), or null. Set by
   * loadModel(); getFromCache() leaves it out.
   */
  notice?: readonly string[] | null;
}

/**
 * Line printed after a model usage notice; identical across runtimes
 * (docs/reference/model-resolution.md section 9).
 */
export const MODEL_NOTICE_FOOTER: string;

/**
 * Usage notice lines for a model name, HuggingFace repo id, URL or file path
 * (e.g. "tsukuyomi", "ayousanz/piper-plus-tsukuyomi-chan", ".../tsukuyomi.onnx"),
 * or null when the model has no notice. Does not print anything.
 */
export function getModelNotice(modelNameOrUrl: string): readonly string[] | null;

/** Download and cache ONNX models from HuggingFace. */
export class ModelManager {
  constructor(options?: ModelManagerOptions);

  /**
   * Load a model and its config, using the IndexedDB cache when available.
   * A model with a usage notice gets it printed with console.warn once per
   * page / process unless `showModelNotice: false` was passed.
   *
   * @param modelNameOrUrl - Registry shortcut, HuggingFace repo name, or direct URL.
   * @param options - Optional settings including progress callback.
   */
  loadModel(
    modelNameOrUrl: string,
    options?: { onProgress?: (info: ModelDownloadProgress) => void },
  ): Promise<ModelLoadResult>;

  /** Retrieve a model from the IndexedDB cache. Returns null if not cached. */
  getFromCache(key: string): Promise<ModelLoadResult | null>;

  /**
   * Retrieve a dictionary from the IndexedDB cache.
   * @param key - Cache key (e.g. 'naist-jdic-v1').
   * @returns The dictionary data, or null if not cached.
   */
  getDictionaryFromCache(key: string): Promise<ArrayBuffer | null>;

  /**
   * Save a dictionary to the IndexedDB cache.
   * @param key - Cache key (e.g. 'naist-jdic-v1').
   * @param data - Dictionary binary data.
   */
  cacheDictionary(key: string, data: ArrayBuffer): Promise<void>;

  /**
   * Fetch a dictionary from a URL, cache it in IndexedDB, and return the data.
   * If the dictionary is already cached, returns the cached version.
   * @param url - URL to fetch the dictionary from.
   * @param key - Cache key (e.g. 'naist-jdic-v1').
   * @param options - Optional settings including progress callback.
   */
  fetchAndCacheDictionary(
    url: string,
    key: string,
    options?: { onProgress?: (info: ModelDownloadProgress) => void },
  ): Promise<ArrayBuffer>;

  /**
   * Resolve a model identifier to concrete URLs for the ONNX model and its
   * companion config JSON.
   *
   * A catalog key or alias (including a catalog model's repo id) resolves to
   * the catalog's ONNX and config files without querying the HuggingFace API.
   * The experimental "base" / "zero-shot-base-zs-v1" aliases use the pinned
   * zs-v1 graph and sidecar, with a revision/path-specific cache key.
   *
   * Accepted formats:
   *   - Catalog key / alias: "css10", "css10-6lang", "ja-css10",
   *     "ja_JP-css10-6lang-medium", "ayousanz/piper-plus-css10-ja-6lang"
   *   - Pinned public base alias: "base", "zero-shot-base-zs-v1",
   *     "multilingual-zero-shot-base-zs-v1", or "ayousanz/piper-plus-base"
   *   - Other HuggingFace repo: "example-owner/example-voice" (files found via the API)
   *   - Direct URL:          "https://example.com/model.onnx"
   *
   * `notice` holds the model's usage notice lines (see getModelNotice), or
   * null; resolveUrls() itself does not print it.
   *
   * @param modelNameOrUrl - Registry shortcut, HuggingFace repo, or direct URL.
   */
  resolveUrls(modelNameOrUrl: string): Promise<{
    modelUrl: string;
    configUrl: string;
    configFallbackUrl: string | null;
    cacheKey: string;
    notice: readonly string[] | null;
  }>;

  /** Remove all cached models and dictionaries. */
  clearCache(): Promise<void>;
}


// ---------------------------------------------------------------------------
// WebGPUSessionManager
// ---------------------------------------------------------------------------

/** Constructor options for WebGPUSessionManager. */
export interface WebGPUSessionManagerOptions {
  /** onnxruntime-web module. */
  ort: any;
  /** navigator.gpu object, or undefined if WebGPU is not available. */
  gpu?: GPU;
}

/** Manages ONNX inference sessions with WebGPU/WASM fallback. */
export class WebGPUSessionManager {
  constructor(options: WebGPUSessionManagerOptions);

  /** The currently active execution provider ('webgpu' or 'wasm'), or null before session creation. */
  currentProvider: string | null;

  /**
   * Create an InferenceSession, trying providers in fallback order:
   * webgpu -> wasm.
   */
  createSession(modelPath: string): Promise<any>;

  /** Check if the GPU can handle a model of the given size. */
  checkGPUCapacity(modelSizeBytes: number): Promise<boolean>;
}

// ---------------------------------------------------------------------------
// StreamingTTSPipeline
// ---------------------------------------------------------------------------

/**
 * Constructor options for StreamingTTSPipeline. `synthesize` receives what
 * `phonemize` returned for the same chunk, as is (`T`, phoneme IDs by
 * default; `PiperPlus.synthesizeStreaming` uses `{ phonemeIds, prosodyFeatures }`).
 */
export interface StreamingTTSPipelineOptions<T = number[]> {
  /** Function that converts a text chunk to phoneme IDs (or an object carrying them). */
  phonemize: (text: string) => Promise<T>;
  /** Function that converts the result of `phonemize` to audio samples. */
  synthesize: (phonemes: T) => Promise<Float32Array>;
  /** Callback invoked with each generated audio chunk. */
  onAudioChunk: (chunk: Float32Array) => void;
}

/** Streaming TTS pipeline that splits text into sentences and pipelines phonemization with synthesis. */
export class StreamingTTSPipeline<T = number[]> {
  constructor(options: StreamingTTSPipelineOptions<T>);

  /**
   * Split text, then pipeline: phonemize chunk N+1 while synthesizing chunk N.
   * `options.signal` is checked at chunk boundaries; once aborted, nothing
   * more is synthesized or handed over and the Promise rejects with
   * `signal.reason`.
   */
  synthesizeAndPlay(
    text: string,
    lang: Language | string,
    options?: { signal?: AbortSignal }
  ): Promise<void>;
}

// ---------------------------------------------------------------------------
// TextChunker
// ---------------------------------------------------------------------------

/** Splits text into sentence-level chunks for streaming synthesis. */
export class TextChunker {
  /**
   * Split text into sentence chunks by the rules of
   * docs/spec/text-splitter-contract.toml, the same for every language
   * (Issue #1079). A chunk ends at a sentence terminator (`. ! ? 。 ！ ？ ．`),
   * except a full stop between two digits ("3.14") or in "e.g." / "i.e.".
   * The terminators right after it, and then the closing punctuation right
   * after those, belong to the same chunk: "Wait... what?!" gives
   * `["Wait...", "what?!"]`, "「本当？！」次。" gives `["「本当？！」", "次。"]`.
   * Nothing inside a `[[ ]]` inline phoneme block ends a chunk. Each chunk
   * is trimmed, and empty chunks are dropped. An SSML envelope
   * ({@link isSsmlEnvelope}) is not split: it is one chunk, trimmed of
   * Unicode White_Space.
   * @param lang - Ignored; the rules do not depend on the language.
   */
  static split(text: string, lang: Language | string): string[];
}

/**
 * Whether `text` is kept as one SSML unit instead of being split into
 * sentences: after any leading Unicode White_Space, the lowercase `<speak`
 * followed by Unicode White_Space, `>` or `/` (unlike {@link isSsml},
 * `<speak/>` counts). `TextChunker.split` and `synthesizeStreaming` use it
 * (docs/spec/ssml-contract.toml `[ssml_envelope]`).
 */
export function isSsmlEnvelope(text: string): boolean;

// ---------------------------------------------------------------------------
// RingBuffer
// ---------------------------------------------------------------------------

/** Fixed-capacity ring buffer that overwrites the oldest entry when full. */
export class RingBuffer {
  constructor(capacity: number);

  /** Add an item. If full, overwrites the oldest. */
  enqueue(item: Float32Array): void;

  /** Remove and return the oldest item, or null if empty. */
  dequeue(): Float32Array | null;

  /** Current number of items in the buffer. */
  size(): number;
}

// ---------------------------------------------------------------------------
// ChunkCrossfader
// ---------------------------------------------------------------------------

/** Applies crossfade between consecutive audio chunks for smooth transitions. */
export class ChunkCrossfader {
  /**
   * @param crossfadeMs - Crossfade duration in milliseconds.
   * @param sampleRate - Audio sample rate.
   */
  constructor(crossfadeMs: number, sampleRate: number);

  /** Add a chunk and return the crossfaded result. */
  addChunk(chunk: Float32Array): Float32Array;
}

// ---------------------------------------------------------------------------
// CacheManager
// ---------------------------------------------------------------------------

/** Cache entry metadata. */
export interface CacheSetMeta {
  version: string;
  priority?: 'high' | 'medium' | 'low';
}

/** A cached entry returned by CacheManager.get(). */
export interface CacheEntry {
  key: string;
  data: ArrayBuffer;
  version: string;
  priority: string;
  storedAt: number;
}

/** Cache usage statistics. */
export interface CacheUsage {
  used: number;
  quota: number;
}

/** Options for the CacheManager.create() factory. */
export interface CacheManagerCreateOptions {
  dbName?: string;
  dbVersion?: number;
  storeName?: string;
}

/** Options for the CacheManager constructor. */
export interface CacheManagerConstructorOptions {
  dbFactory: () => IDBDatabase;
}

/** IndexedDB-backed cache with version management and eviction. */
export class CacheManager {
  /** Async factory for real IndexedDB usage. */
  static create(options?: CacheManagerCreateOptions): Promise<CacheManager>;

  constructor(options: CacheManagerConstructorOptions);

  /** Store data under a key with metadata. */
  set(key: string, data: ArrayBuffer, meta?: CacheSetMeta): Promise<void>;

  /** Retrieve a cached entry. Returns the entry or null. */
  get(key: string): Promise<CacheEntry | null>;

  /** Remove a single key. */
  delete(key: string): Promise<void>;

  /** Returns true if the key exists and its stored version matches. */
  isValid(key: string, version: string): Promise<boolean>;

  /** Returns usage statistics: total bytes used and quota. */
  getUsage(): Promise<CacheUsage>;

  /** Remove all cached entries. */
  clear(): Promise<void>;

  /** Return an array of all stored keys. */
  getKeys(): Promise<string[]>;

  /**
   * If the cache contains the key at the given version, return cached data.
   * Otherwise call fetcherFn(), cache the result, and return it.
   */
  getOrFetch(
    key: string,
    version: string,
    fetcherFn: () => Promise<ArrayBuffer>,
    options?: { priority?: 'high' | 'medium' | 'low' },
  ): Promise<ArrayBuffer>;
}

// ---------------------------------------------------------------------------
// AudioBackendFactory & backends
// ---------------------------------------------------------------------------

/** Options for AudioBackendFactory.create(). */
export interface AudioBackendCreateOptions {
  /** URL to audio-worklet-processor.js. Default: './audio-worklet-processor.js'. */
  workletUrl?: string;
  /** Output sample rate. Default: 48000. */
  sampleRate?: number;
}

/** Common interface for all audio playback backends. */
export interface AudioBackend {
  /** Backend type identifier. */
  readonly type: 'audioworklet' | 'scriptprocessor' | 'htmlaudio';
  /** Play a full audio buffer. */
  play(audioData: Float32Array): Promise<void>;
  /** Push an audio chunk for streaming playback. */
  pushChunk(chunk: Float32Array): void;
  /** Stop current playback. */
  stop(): void;
  /** Release all resources. */
  dispose(): void | Promise<void>;
}

/** Creates the best available audio playback backend with automatic fallback. */
export class AudioBackendFactory {
  /**
   * Create the best available audio backend.
   * Fallback chain: AudioWorklet -> ScriptProcessor -> HTMLAudioElement.
   */
  static create(options?: AudioBackendCreateOptions): Promise<AudioBackend>;
}

// ---------------------------------------------------------------------------
// TypedArrayPool
// ---------------------------------------------------------------------------

/** Supported typed-array type names. */
export type TypedArrayType =
  | 'float32'
  | 'float64'
  | 'int8'
  | 'int16'
  | 'int32'
  | 'uint8'
  | 'uint16'
  | 'uint32'
  | 'bigint64'
  | 'biguint64';

/** Union of all TypedArray constructors. */
export type TypedArray =
  | Float32Array
  | Float64Array
  | Int8Array
  | Int16Array
  | Int32Array
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | BigInt64Array
  | BigUint64Array;

/** Pool statistics. */
export interface TypedArrayPoolStats {
  hits: number;
  misses: number;
  evictions: number;
  totalPools: number;
}

/** Options for the TypedArrayPool constructor. */
export interface TypedArrayPoolOptions {
  /** Maximum age in milliseconds before an entry is eligible for cleanup. Default: 60000. */
  maxAgeMs?: number;
}

/** Reusable typed-array memory pool. */
export class TypedArrayPool {
  static MAX_POOL_SIZE: number;

  constructor(options?: TypedArrayPoolOptions);

  /** Return a typed array of the requested type and length. Reuses a pooled buffer when available. */
  getArray(type: TypedArrayType, length: number): TypedArray;

  /** Return an array to the pool for future reuse. The array is zero-cleared before storing. */
  returnArray(type: TypedArrayType, length: number, array: TypedArray): void;

  /** Remove all pool entries older than maxAgeMs. */
  cleanup(): void;

  /** Return pool statistics. */
  getStats(): TypedArrayPoolStats;
}

// ---------------------------------------------------------------------------
// SSML (re-exported from `@piper-plus/g2p`)
// ---------------------------------------------------------------------------

/**
 * A single segment produced by SSML parsing. Mirrors `SsmlSegment` in the
 * Python/Rust/Go/C# runtimes (text + post-segment silence + length_scale).
 */
export interface SsmlSegment {
  /** Text to phonemize; empty for silence-only segments. */
  text: string;
  /** Silence duration (ms) to insert AFTER this segment. */
  breakMs: number;
  /** `length_scale` multiplier (`>1.0` = slower, `<1.0` = faster). */
  rate: number;
}

/**
 * Whether `text` is an SSML document: after any leading Unicode White_Space,
 * `<speak` followed by a Unicode White_Space character or `>`
 * (case-sensitive; `<speak/>` is not SSML).
 */
export function isSsml(text: string): boolean;

/**
 * Parse an SSML string into a list of {@link SsmlSegment}.
 *
 * For non-SSML input, returns a single segment containing the input text.
 * On XML parse error, falls back to tag-stripped plain text so the caller
 * always receives audible content (never silence).
 *
 * @throws {RangeError} when an SSML input has more than 100000 Unicode code points.
 */
export function parseSsml(ssmlText: string): SsmlSegment[];

/** Convenience static class wrapping `isSsml` and `parseSsml`. */
export class SsmlParser {
  static isSsml(text: string): boolean;
  static parse(text: string): SsmlSegment[];
}

/**
 * Strip control characters from a text by the rule every runtime shares
 * (`docs/spec/input-sanitize-contract.toml`): `\n`, `\t` and `\r` stay; VT,
 * FF and NEL become a space; every other control character (Unicode category
 * Cc) is removed. Every `synthesize*` method and `findDroppedSymbols` apply
 * it first, before SSML detection, the language detection and sentence
 * splitting, so a text of only control characters is an empty text.
 */
export function stripControlChars(text: string): string;

// ===========================================================================
// AUTO-GENERATED CONSTANTS START — do not edit by hand
//
// Generated from src/index.js by scripts/regenerate-types-constants.mjs
// To update: edit src/index.js, then run `npm run regenerate:types`.
// CI gates this via `npm run check:types` in test-webassembly.yml.

/** STFT hop length used by VITS medium-quality models (alias of DEFAULT_HOP_LENGTH). */
export const DEFAULT_HOP_SIZE: number;

/** length_scale fed when neither the caller nor config.json inference.length_scale gives one. */
export const DEFAULT_LENGTH_SCALE: number;

/** noise_scale fed when neither the caller nor config.json inference.noise_scale gives one. */
export const DEFAULT_NOISE_SCALE: number;

/** noise_w fed when neither the caller nor config.json inference.noise_w (or noise_scale_w) gives one. */
export const DEFAULT_NOISE_W: number;

/** Minimum body length required to apply Strategy A padding. */
export const MIN_BODY_FOR_STRATEGY_A: number;

/** Minimum total phoneme-id sequence length before Strategy A padding kicks in. */
export const MIN_PHONEME_IDS: number;

/** Maximum number of trailing frames trimmed when collapsing EOS silence. */
export const TRIM_EOS_MAX_FRAMES: number;

/** BOS token id seeded into warmup phoneme sequences. */
export const WARMUP_BOS_TOKEN: number;

/** Default number of warmup runs after session creation. */
export const WARMUP_DEFAULT_RUNS: number;

/** Phoneme id used to fill warmup phoneme positions between BOS/EOS. */
export const WARMUP_DUMMY_PHONEME: number;

/** EOS token id seeded into warmup phoneme sequences. */
export const WARMUP_EOS_TOKEN: number;

/** length_scale value used in warmup forward passes. */
export const WARMUP_LENGTH_SCALE: number;

/** noise_scale value used in warmup forward passes. */
export const WARMUP_NOISE_SCALE: number;

/** noise_w value used in warmup forward passes. */
export const WARMUP_NOISE_W: number;

/** Phoneme sequence length used by warmup runs (excludes BOS/EOS). */
export const WARMUP_PHONEME_LENGTH: number;

// AUTO-GENERATED CONSTANTS END
// ===========================================================================
