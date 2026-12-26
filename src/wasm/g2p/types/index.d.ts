// Type definitions for @piper-plus/g2p
// Multilingual G2P (Grapheme-to-Phoneme) for TTS -- eSpeak-ng free, MIT licensed

// ---------------------------------------------------------------------------
// ZH-EN code-switching loanword data (TICKET-04 W4, Issue #384)
// ---------------------------------------------------------------------------

/**
 * Schema of the bundled `data/zh_en_loanword.json` file. Maps English
 * tokens (acronyms / loanwords / individual letters) to Mandarin pinyin
 * syllables for ZH-EN code-switching.
 *
 * Byte-for-byte identical to `src/python/g2p/piper_plus_g2p/data/zh_en_loanword.json`
 * (CI gate: `scripts/check_loanword_consistency.py`).
 *
 * Forward-compatible: a future `schema_version: 2` may rename `version` or
 * add unknown top-level fields. The Python / Rust / Go / C++ / C# loaders all
 * tolerate a missing `version` (falling back to `schema_version`, then
 * defaulting to `1`); this TypeScript declaration mirrors that lenient
 * contract by marking `version` optional. Consumers that need the extra
 * context can still read unknown fields from the parsed object via
 * type assertions.
 */
export interface LoanwordData {
    /** Schema version (currently 1; absent in some future schema_v2 manifests). */
    version?: number;
    /** Forward-compat alias used by future schema_v2 files. */
    schema_version?: number;
    /** Uppercase acronyms (e.g. `"GPS" -> ["ji4", "pi4", "ai1", "si4"]`). */
    acronyms: Record<string, string[]>;
    /** Case-sensitive loanwords (e.g. `"Python" -> ["pai4", "sen1"]`). */
    loanwords: Record<string, string[]>;
    /** Per-letter A-Z fallback. */
    letter_fallback: Record<string, string[]>;
}

// ---------------------------------------------------------------------------
// Basic types
// ---------------------------------------------------------------------------

/** Supported language codes (`pt-PT` is European Portuguese, `pt` Brazilian). */
export type Language = 'ja' | 'en' | 'zh' | 'ko' | 'es' | 'fr' | 'pt' | 'pt-PT' | 'sv';

/**
 * Codes accepted where a language is given: the supported codes and the other
 * spellings of docs/spec/pt-dialect-contract.toml [language_codes]
 * (`pt-BR` / `pt-br` = `pt`, `pt-pt` = `pt-PT`).
 */
export type LanguageCode = Language | 'pt-BR' | 'pt-br' | 'pt-pt';

/**
 * Prosody features extracted from OpenJTalk full-context labels.
 *
 * These correspond to the A1/A2/A3 accent features used by Piper TTS
 * for duration prediction and naturalness improvement.
 */
export interface ProsodyInfo {
    /** Accent type -- relative position to accent nucleus. */
    a1: number;
    /** Position within accent phrase (1-indexed from start). */
    a2: number;
    /** Position within accent phrase (1-indexed from end). */
    a3: number;
}

/**
 * Result of a phonemize operation.
 *
 * Contains IPA token arrays and optional per-token prosody information.
 * Tokens are returned as IPA strings (no PUA encoding).
 */
export interface PhonemizeResult {
    /** IPA phoneme tokens (e.g. ["k", "o", "N_n", "n", "i", "ch", "i", "h", "a"]). */
    tokens: string[];
    /**
     * Parallel array of prosody info per token.
     * ProsodyInfo for actual phonemes, null for prosody markers and pauses.
     * Only populated by phonemizeWithProsody() for Japanese and for Chinese
     * (pinyin dictionary mode); other languages return null for all entries.
     */
    prosody: (ProsodyInfo | null)[];
    /** Language of the phonemized text. */
    language: Language;
}

/**
 * Result of encoding IPA tokens to Piper-compatible phoneme IDs.
 *
 * Includes BOS/EOS/inter-phoneme padding inserted by the encoder.
 */
export interface EncodeResult {
    /** Piper-compatible phoneme ID sequence with BOS/EOS/padding. */
    phonemeIds: number[];
    /**
     * Flattened prosody features aligned to phonemeIds.
     * Each group of 3 values represents [a1, a2, a3] for the corresponding phoneme ID.
     * null when the source PhonemizeResult has no prosody data.
     */
    prosodyFlat: number[] | null;
    /**
     * Tokens missing from the phoneme ID map, left out of phonemeIds (each
     * listed once, in first-seen order). Empty in strict mode, which throws.
     */
    droppedSymbols: string[];
}

// ---------------------------------------------------------------------------
// G2P (high-level unified API)
// ---------------------------------------------------------------------------

/** Options for G2P.create(). */
export interface G2POptions {
    /** Languages to load. Defaults to all supported languages. */
    languages?: LanguageCode[];
    /**
     * Pre-loaded OpenJTalk WASM module instance.
     * When omitted, the module is loaded automatically (requires WASM files).
     */
    openjtalkModule?: any;
    /**
     * Pre-loaded Japanese dictionary data.
     * When provided, skips dictionary download during initialization.
     */
    jaDict?: JaDictData;
    /** Custom dictionaries for pronunciation overrides. */
    customDicts?: CustomDictionary[];
    /**
     * English pronunciation dictionary (lowercase word -> ARPAbet string,
     * e.g. `{ hello: "HH AH0 L OW1" }`) to use instead of the bundled CMU
     * dictionary. When English is enabled and this is omitted,
     * `G2P.create()` loads the bundled `data/cmudict_data.json` (~3.7 MB);
     * it is not loaded when `languages` leaves English out.
     */
    cmuDict?: CmuDictData;
    /**
     * Pinyin dictionaries for Chinese (Issue #829). When omitted and `zh` is
     * enabled, `create()` loads the dictionaries bundled with the package
     * (about 2.7 MB of JSON, once per process); they are not loaded when `zh`
     * is not in `languages`.
     */
    pinyinDict?: PinyinDictionary | PinyinDictionaryData;
}

/**
 * English pronunciation dictionary: lowercase word -> ARPAbet string
 * (`"hello" -> "HH AH0 L OW1"`), as in `data/cmudict_data.json`.
 */
export type CmuDictData = Record<string, string> | Map<string, string>;

/** Options for `new EnglishG2P()` / `EnglishG2P.create()`. */
export interface EnglishG2POptions {
    /** Dictionary to use instead of the bundled CMU dictionary. */
    cmuDict?: CmuDictData;
}

/** Options for phonemize and encode methods. */
export interface PhonemizeOptions {
    /**
     * Target language. When omitted or `''`, language is auto-detected from
     * text. A combined code such as `en-es` is not a language code.
     */
    language?: LanguageCode | '';
}

/**
 * High-level G2P API that orchestrates language detection, phonemization,
 * and encoding across all supported languages.
 *
 * @example
 * ```js
 * const g2p = await G2P.create({ languages: ['ja', 'en'] });
 *
 * const result = g2p.phonemize('Hello, world!');
 * // result.tokens => ["h", "ʌ", "l", "oʊ", ",", " ", "w", "ɜː", "l", "d", "!"]
 *
 * const jaResult = g2p.phonemize('こんにちは');
 * // jaResult.tokens => ["k", "o", "N_n", "n", "i", "ch", "i", "h", "a"]
 *
 * g2p.dispose();
 * ```
 */
export class G2P {
    /**
     * Create and initialize a G2P instance.
     *
     * Loads the required language modules and, for Japanese, initializes the
     * OpenJTalk WASM module and downloads the dictionary if needed.
     *
     * @param options - Configuration options.
     * @returns Fully initialized G2P instance.
     */
    static create(options?: G2POptions): Promise<G2P>;

    /**
     * Convert text to IPA phoneme tokens.
     *
     * Language is auto-detected from text when not specified in options.
     *
     * @param text - Input text to phonemize.
     * @param options - Optional language specification.
     * @returns Phonemize result with IPA tokens and language.
     * @throws {Error} If the instance has been disposed via `dispose()`.
     * @throws {Error} If the detected/specified language was not initialised in `G2P.create()`.
     */
    phonemize(text: string, options?: PhonemizeOptions): PhonemizeResult;

    /**
     * Convert text to IPA phoneme tokens with prosody features.
     *
     * For Japanese, returns A1/A2/A3 accent features per token.
     * For other languages, prosody entries are null.
     *
     * @param text - Input text to phonemize.
     * @param options - Optional language specification.
     * @returns Phonemize result with IPA tokens, prosody info, and language.
     * @throws {Error} If the instance has been disposed via `dispose()`.
     * @throws {Error} If the detected/specified language was not initialised in `G2P.create()`.
     */
    phonemizeWithProsody(text: string, options?: PhonemizeOptions): PhonemizeResult;

    /**
     * Convert text to Piper-compatible phoneme IDs.
     *
     * Combines phonemization and encoding in a single call:
     * phonemize -> PUA mapping -> ID lookup -> BOS/EOS/padding insertion.
     *
     * @param text - Input text.
     * @param phonemeIdMap - Phoneme-to-ID mapping from Piper model config.
     * @param options - Optional language specification.
     * @returns Encoded phoneme IDs and optional flattened prosody features.
     * @throws {Error} If the instance has been disposed via `dispose()`.
     * @throws {Error} If the detected/specified language was not initialised in `G2P.create()`.
     */
    encode(text: string, phonemeIdMap: Record<string, number[]>, options?: PhonemizeOptions): EncodeResult;

    /**
     * Detect the language of the given text using Unicode script analysis.
     *
     * Detection priority: JA (Hiragana/Katakana) > ZH (CJK without Kana) >
     * language-specific scripts > EN (default fallback).
     *
     * @param text - Text to analyze.
     * @returns Detected language code.
     * @throws {Error} If the instance has been disposed via `dispose()`.
     */
    detectLanguage(text: string): Language;

    /**
     * Segment text into language-homogeneous chunks.
     *
     * Splits mixed-language text (e.g. "Hello, こんにちは") into segments
     * with consistent language labels.
     *
     * @param text - Mixed-language text to segment.
     * @returns Array of segments with language and text.
     * @throws {Error} If the instance has been disposed via `dispose()`.
     */
    segmentText(text: string): Array<{ language: Language; text: string }>;

    /**
     * Release all resources held by this instance.
     *
     * Disposes OpenJTalk WASM module and per-language G2P instances.
     * The instance must not be used after calling dispose().
     */
    dispose(): void;
}

// ---------------------------------------------------------------------------
// DictLoader
// ---------------------------------------------------------------------------

/**
 * Japanese dictionary data loaded by DictLoader.
 *
 * Contains the 8 MeCab dictionary files required by OpenJTalk.
 */
export interface JaDictData {
    /**
     * MeCab dictionary files keyed by filename.
     * Required files: char.bin, matrix.bin, sys.dic, unk.dic,
     * left-id.def, pos-id.def, rewrite.def, right-id.def.
     */
    dictFiles: Record<string, ArrayBuffer>;
}

/** Options for DictLoader.loadJaDict(). */
export interface DictLoadOptions {
    /**
     * Custom tar.gz URL for the dictionary archive.
     * Defaults to the pinned pyopenjtalk-plus 0.4.1.post9 sdist on PyPI
     * (SHA-256 verified; custom URLs are not hash-checked).
     */
    dictUrl?: string;
    /**
     * Progress callback invoked during download.
     * Called with `{ loaded, total }` in bytes.
     */
    onProgress?: (info: { loaded: number; total: number }) => void;
}

/**
 * Dictionary loader for Japanese G2P.
 *
 * Downloads OpenJTalk MeCab dictionary files from the pinned pyopenjtalk-plus
 * 0.4.1.post9 sdist on PyPI, verifies the SHA-256 hash, and caches them in IndexedDB for instant subsequent loads.
 *
 * @example
 * ```js
 * const loader = new DictLoader();
 * const { dictFiles } = await loader.loadJaDict({
 *   onProgress: ({ loaded, total }) => console.log(`${loaded}/${total}`),
 * });
 * ```
 */
export class DictLoader {
    /**
     * @param options - Configuration options.
     * @param options.cachePrefix - IndexedDB database name. Default: 'piper-g2p-dict'.
     */
    constructor(options?: { cachePrefix?: string });

    /**
     * Download (or retrieve from cache) Japanese dictionary files.
     *
     * On the first call the full tar.gz is downloaded, its SHA-256 is verified,
     * and individual dictionary files are cached in IndexedDB. Subsequent calls
     * return instantly from the cache.
     *
     * @param options - Download options.
     * @returns Dictionary data with MeCab files.
     */
    loadJaDict(options?: DictLoadOptions): Promise<JaDictData>;

    /**
     * Check whether all dictionary files are already cached in IndexedDB.
     *
     * @returns true if all 8 MeCab dictionary files are in the cache.
     */
    isCached(): Promise<boolean>;

    /**
     * Remove all cached dictionary data from IndexedDB.
     */
    clearCache(): Promise<void>;

    /**
     * Close the IndexedDB connection and release resources.
     *
     * Safe to call multiple times. After calling `destroy()`, subsequent
     * operations (e.g. `loadJaDict()`) will re-open the database connection
     * as needed.
     */
    destroy(): void;
}

// ---------------------------------------------------------------------------
// Per-language G2P classes
// ---------------------------------------------------------------------------

/**
 * Japanese G2P using OpenJTalk WASM.
 *
 * Provides high-quality Japanese phonemization with prosody features,
 * context-dependent N variants (N_m, N_n, N_ng, N_uvular), and
 * Kurihara-method prosody markers.
 *
 * @example
 * ```js
 * import { JapaneseG2P } from '@piper-plus/g2p/ja';
 * import { DictLoader } from '@piper-plus/g2p/dict';
 *
 * const loader = new DictLoader();
 * const jaDict = await loader.loadJaDict();
 * const ja = new JapaneseG2P({ jaDict });
 * await ja.initialize();
 *
 * const result = ja.phonemize('こんにちは');
 * // result.tokens => ["k", "o", "N_n", "n", "i", "ch", "i", "h", "a"]
 * ```
 */
export class JapaneseG2P {
    /**
     * @param options - Configuration options.
     * @param options.openjtalkModule - Pre-loaded OpenJTalk WASM module.
     * @param options.jaDict - Pre-loaded dictionary data from DictLoader.
     */
    constructor(options?: { openjtalkModule?: any; jaDict?: JaDictData });

    /**
     * Initialize the OpenJTalk WASM module and load dictionaries.
     *
     * Must be called before phonemize(). No-op if already initialized.
     *
     * @param options - Reserved for future use.
     */
    initialize(options?: {}): Promise<void>;

    /**
     * Convert Japanese text to IPA phoneme tokens.
     *
     * @param text - Japanese text to phonemize.
     * @returns Phonemize result with IPA tokens (no PUA, no BOS/EOS).
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert Japanese text to IPA phoneme tokens with A1/A2/A3 prosody features.
     *
     * @param text - Japanese text to phonemize.
     * @returns Phonemize result with IPA tokens and per-token ProsodyInfo.
     */
    phonemizeWithProsody(text: string): PhonemizeResult;

    /** Whether the OpenJTalk module has been initialized and is ready to use. */
    readonly initialized: boolean;

    /**
     * Release the OpenJTalk WASM module resources.
     * The instance must not be used after calling dispose().
     */
    dispose(): void;
}

/**
 * English G2P following Python's g2p_en: text normalization (numbers,
 * accents, `e.g.` / `i.e.`), the bundled CMU Pronouncing Dictionary, a
 * suffix fallback, and spelling for words missing from the dictionary.
 * Function word stress reduction is applied automatically.
 *
 * The dictionary (~3.7 MB) is loaded on demand: by `initialize()` /
 * `EnglishG2P.create()` (and `G2P.create()` when English is enabled), or,
 * in Node, synchronously on the first `phonemize()`. Elsewhere (a browser)
 * `phonemize()` on an uninitialised instance throws.
 *
 * @example
 * ```js
 * import { EnglishG2P } from '@piper-plus/g2p/en';
 *
 * const en = await EnglishG2P.create();
 * const result = en.phonemize('Hello, world!');
 * // result.tokens => ["h", "ə", "l", "ˈ", "o", "ʊ", ",", " ", "w", ...]
 * ```
 */
export class EnglishG2P {
    constructor(options?: EnglishG2POptions);

    /** Create an instance with its dictionary loaded. */
    static create(options?: EnglishG2POptions): Promise<EnglishG2P>;

    /**
     * Load the bundled CMU dictionary unless this instance already has one.
     * Safe to call more than once.
     */
    initialize(): Promise<EnglishG2P>;

    /** Whether this instance has its dictionary. */
    readonly isInitialized: boolean;

    /**
     * Convert English text to IPA phoneme tokens.
     *
     * @param text - English text to phonemize.
     * @returns Phonemize result with IPA tokens and stress markers.
     * @throws Error when the dictionary is not loaded and cannot be read
     *   synchronously (outside Node, before `initialize()`).
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert English text to IPA phoneme tokens with prosody features.
     *
     * Returns ProsodyInfo(a1=0, a2=stress_level, a3=word_phoneme_count)
     * for each phoneme token, as Python's english.py does.
     *
     * @param text - English text to phonemize.
     * @returns Phonemize result with IPA tokens and prosody info.
     */
    phonemizeWithProsody(text: string): PhonemizeResult;
}

/**
 * Load the bundled CMU dictionary (`data/cmudict_data.json`). Resolves to
 * the same Map on every call.
 */
export function loadCmuDict(): Promise<Map<string, string>>;

/** Whether the bundled CMU dictionary has been loaded. */
export function isCmuDictLoaded(): boolean;

/**
 * g2p_en's number normalization (`123` -> `one hundred twenty-three`,
 * `$5` -> `five dollars`, `2nd` -> `second`).
 */
export function normalizeNumbers(text: string): string;

/**
 * g2p_en's preprocessing and tokenization (numbers, accents, character
 * filter, `i.e.` / `e.g.`, TweetTokenizer). The words keep their case.
 */
export function normalizeAndTokenize(text: string): string[];

/**
 * Pinyin dictionary data in the format of the bundled
 * `data/pinyin_single.json` / `data/pinyin_phrases.json` (generated by
 * `scripts/build_pinyin_dicts.py`, tones as digits 1-5). Each part may be the
 * parsed JSON object, its JSON text, or its UTF-8 bytes.
 */
export interface PinyinDictionaryData {
    /** `{ "<decimal codepoint>": "yi1,yi2,yi4", ... }` */
    single: Record<string, string | string[]> | string | Uint8Array | ArrayBuffer;
    /** `{ "<phrase>": [["yi1"], ["ding1"], ...] | ["yi1", ...] | "yi1 ding1", ... }` */
    phrases: Record<string, string | string[] | string[][]> | string | Uint8Array | ArrayBuffer;
}

/** Pinyin dictionaries used by `ChineseG2P` (Issue #829). */
export class PinyinDictionary {
    constructor(single: Record<string, unknown>, phrases: Record<string, unknown>);
    /** First reading of a character, e.g. `"hao3"` for 好, or null. */
    lookupChar(codepoint: number): string | null;
    /** Readings of a phrase, one per character, or null. */
    lookupPhrase(phrase: string): string[] | null;
}

/**
 * Build a `PinyinDictionary` from data the caller loaded (a
 * `PinyinDictionary` is returned as it is).
 *
 * @throws TypeError when `single` or `phrases` is not a JSON object.
 */
export function createPinyinDictionary(
    data: PinyinDictionary | PinyinDictionaryData
): PinyinDictionary;

/**
 * Load the pinyin dictionaries bundled with the package. The first call
 * imports `data/pinyin_single.json` and `data/pinyin_phrases.json`; later
 * calls return the same instance.
 */
export function loadPinyinDictionary(): Promise<PinyinDictionary>;

/** Whether the bundled pinyin dictionaries have been loaded in this process. */
export function isPinyinDictionaryLoaded(): boolean;

/**
 * Chinese (Mandarin) G2P.
 *
 * With the pinyin dictionaries (`await initialize()`, the `pinyinDict`
 * option, or `G2P.create()` with `zh`), it follows the Rust and Python G2P:
 * longest phrase match, tone sandhi (T3+T3, 一, 不), pinyin -> IPA. Without
 * them (`new ChineseG2P()` before `initialize()`), each character is passed
 * through as a token (`mode === 'fallback'`).
 *
 * @example
 * ```js
 * import { ChineseG2P } from '@piper-plus/g2p/zh';
 *
 * const zh = await new ChineseG2P().initialize();
 * zh.phonemize('你好').tokens;
 * // => ['n', 'i', 'tone2', 'x', 'aʊ', 'tone3']
 * ```
 */
export class ChineseG2P {
    /**
     * @param options - Configuration options.
     * @param options.phonemeIdMap - Phoneme-to-ID mapping for character-based fallback.
     * @param options.wasmPhonemizer - Optional WASM-backed phonemizer (Rust `WasmPhonemizer`).
     * @param options.pinyinDict - Pinyin dictionaries (switches to `dictionary` mode).
     */
    constructor(options?: {
        phonemeIdMap?: Record<string, number[]>;
        wasmPhonemizer?: object;
        pinyinDict?: PinyinDictionary | PinyinDictionaryData;
    });

    /**
     * Load the bundled pinyin dictionaries (shared by all instances) unless a
     * dictionary is already set, and resolve to this instance.
     */
    initialize(): Promise<this>;

    /** Set or replace the pinyin dictionaries; `null` returns to fallback mode. */
    setPinyinDictionary(pinyinDict: PinyinDictionary | PinyinDictionaryData | null): void;

    /** `'wasm'` with a WASM phonemizer, `'dictionary'` with pinyin dictionaries, else `'fallback'`. */
    readonly mode: 'wasm' | 'dictionary' | 'fallback';

    /** The last WASM phonemization error, or null. */
    readonly lastError: string | null;

    /**
     * Convert Chinese text to phoneme tokens.
     *
     * @param text - Chinese text to phonemize.
     * @returns Phonemize result with phoneme tokens (prosody entries are null).
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert Chinese text to phoneme tokens with prosody features.
     *
     * In `dictionary` mode a syllable's tokens carry a1 = tone, a2 = position
     * in the run of Chinese characters, a3 = run length; spaces {0,0,0},
     * letters and digits {0,0,1}, punctuation null. The other modes give
     * {0,0,0} to every token.
     *
     * @param text - Chinese text to phonemize.
     */
    phonemizeWithProsody(text: string): PhonemizeResult;

    /**
     * Read English embedded in Chinese text as Mandarin pinyin with the
     * bundled ZH-EN loanword dictionary (loanwords, acronyms, then letter by
     * letter). Digits, punctuation and spaces are dropped. Prosody entries are null.
     */
    phonemizeEmbeddedEnglish(text: string): PhonemizeResult;

    /** `phonemizeEmbeddedEnglish()` with prosody a1 = tone, a2 = a3 = 1. */
    phonemizeEmbeddedEnglishWithProsody(text: string): PhonemizeResult;

    /**
     * Toggle ZH-EN code-switching dispatch (Issue #384, TICKET-04 W3).
     *
     * Forwarded to the WASM phonemizer when one is attached. In `dictionary`
     * mode it decides whether `G2P` reads English next to Chinese with the
     * loanword dictionary (default on) or with the English G2P. No effect in
     * `fallback` mode.
     *
     * The argument is coerced to boolean via `Boolean(enabled)` before being
     * forwarded, so any truthy/falsy value is accepted at runtime even though
     * the TypeScript signature requires `boolean`. This matches the Rust /
     * C# / Go / Python / C++ runtime contract where the toggle is strictly
     * 2-valued. The implicit coercion is *only* a runtime safety net; new
     * call sites should still pass a real boolean for type-level safety.
     *
     * @param enabled - Whether to enable ZH-EN dispatch.
     */
    setZhEnDispatch(enabled: boolean): void;

    /**
     * Whether ZH-EN dispatch is enabled: the WASM phonemizer's value when one
     * is attached (`null` if it lacks the API), the `dictionary`-mode toggle
     * otherwise, and `null` in `fallback` mode.
     */
    isZhEnDispatchEnabled(): boolean | null;
}

/**
 * Spanish G2P using rule-based phonemization.
 *
 * Converts Spanish text to IPA phoneme sequences.
 * No external dependencies required.
 */
export class SpanishG2P {
    /**
     * @param options - Configuration options.
     * @param options.phonemeIdMap - Phoneme-to-ID mapping for character-based fallback.
     */
    constructor(options?: { phonemeIdMap?: Record<string, number[]> });

    /**
     * Convert Spanish text to phoneme tokens.
     *
     * @param text - Spanish text to phonemize.
     * @returns Phonemize result with phoneme tokens.
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert Spanish text to phoneme tokens with prosody features.
     *
     * @param text - Spanish text to phonemize.
     * @returns Phonemize result with phoneme tokens (prosody entries are null).
     */
    phonemizeWithProsody(text: string): PhonemizeResult;
}

/**
 * French G2P using rule-based phonemization.
 *
 * Converts French text to IPA phoneme sequences.
 * No external dependencies required.
 */
export class FrenchG2P {
    /**
     * @param options - Configuration options.
     * @param options.phonemeIdMap - Phoneme-to-ID mapping for character-based fallback.
     */
    constructor(options?: { phonemeIdMap?: Record<string, number[]> });

    /**
     * Convert French text to phoneme tokens.
     *
     * @param text - French text to phonemize.
     * @returns Phonemize result with phoneme tokens.
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert French text to phoneme tokens with prosody features.
     *
     * @param text - French text to phonemize.
     * @returns Phonemize result with phoneme tokens (prosody entries are null).
     */
    phonemizeWithProsody(text: string): PhonemizeResult;
}

/**
 * Portuguese G2P using rule-based phonemization.
 *
 * Converts Portuguese text to IPA phoneme sequences.
 * No external dependencies required.
 */
export class PortugueseG2P {
    /**
     * @param options - Configuration options.
     * @param options.phonemeIdMap - Phoneme-to-ID mapping for character-based fallback.
     */
    constructor(options?: { phonemeIdMap?: Record<string, number[]> });

    /**
     * Convert Portuguese text to phoneme tokens.
     *
     * @param text - Portuguese text to phonemize.
     * @returns Phonemize result with phoneme tokens.
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert Portuguese text to phoneme tokens with prosody features.
     *
     * @param text - Portuguese text to phonemize.
     * @returns Phonemize result with phoneme tokens (prosody entries are null).
     */
    phonemizeWithProsody(text: string): PhonemizeResult;
}

/**
 * European Portuguese (pt-PT) G2P.
 *
 * Runs the Brazilian rules of {@link PortugueseG2P}, then the European
 * post-processing of `docs/spec/pt-dialect-contract.toml` (t/d before final
 * e, final e as ɨ, coda s as ʃ / ʒ, coda l as ɫ, h as ʁ).
 */
export class EuropeanPortugueseG2P {
    /**
     * @param options - Configuration options.
     * @param options.phonemeIdMap - Phoneme-to-ID mapping for character-based fallback.
     */
    constructor(options?: { phonemeIdMap?: Record<string, number[]> });

    /** Language code: `'pt-PT'`. */
    readonly languageCode: string;

    /**
     * Convert European Portuguese text to phoneme tokens.
     *
     * @param text - Portuguese text to phonemize.
     * @returns Phonemize result with phoneme tokens (prosody entries are null).
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert European Portuguese text to phoneme tokens with prosody features.
     *
     * @param text - Portuguese text to phonemize.
     * @returns Phonemize result with phoneme tokens and the A1/A2/A3 of the
     *   Brazilian rules (every EU rewrite keeps the token count).
     */
    phonemizeWithProsody(text: string): PhonemizeResult;
}

/**
 * Swedish G2P using rule-based phonemization.
 *
 * Converts Swedish text to IPA phoneme sequences with stress markers.
 * Features: complementary quantity (9 long/short vowel pairs), soft k/g rules,
 * retroflex assimilation (rt/rd/rs/rn/rl), loanword suffix rules, and
 * stress detection with prosody (A1=0, A2=stress, A3=syllable count).
 * No external dependencies required.
 *
 * @example
 * ```js
 * import { SwedishG2P } from '@piper-plus/g2p/sv';
 *
 * const sv = new SwedishG2P();
 * const result = sv.phonemize('Hej, hur m\u00e5r du?');
 * // result.tokens => ["\u02c8", "h", "e\u02d0", "j", ...]
 * ```
 */
export class SwedishG2P {
    constructor(options?: {});

    /**
     * Convert Swedish text to phoneme tokens.
     *
     * @param text - Swedish text to phonemize.
     * @returns Phonemize result with IPA tokens and stress markers.
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert Swedish text to phoneme tokens with prosody features.
     *
     * Returns ProsodyInfo(a1=0, a2=stress_level, a3=word_phoneme_count)
     * for each phoneme token. a2=2 for primary stress markers.
     *
     * @param text - Swedish text to phonemize.
     * @returns Phonemize result with IPA tokens and prosody info.
     */
    phonemizeWithProsody(text: string): PhonemizeResult;
}

/**
 * Korean G2P using Hangul decomposition and IPA mapping.
 *
 * Decomposes Hangul syllables into jamo, maps to IPA phonemes, and applies
 * basic liaison rules (연음법칙). Supports tense consonants, aspirated
 * consonants, and unreleased finals with PUA codepoints.
 * No external dependencies required.
 *
 * @example
 * ```js
 * import { KoreanG2P } from '@piper-plus/g2p/ko';
 *
 * const ko = new KoreanG2P();
 * const result = ko.phonemize('안녕하세요');
 * ```
 */
export class KoreanG2P {
    constructor(options?: {});

    /** Language code for this G2P instance. */
    readonly languageCode: string;

    /**
     * Convert Korean text to phoneme tokens.
     *
     * @param text - Korean text to phonemize.
     * @returns Phonemize result with IPA tokens.
     */
    phonemize(text: string): PhonemizeResult;

    /**
     * Convert Korean text to phoneme tokens with prosody features.
     *
     * Korean prosody: A1=0, A2=0, A3=0 (fixed).
     *
     * @param text - Korean text to phonemize.
     * @returns Phonemize result with IPA tokens and prosody info.
     */
    phonemizeWithProsody(text: string): PhonemizeResult;
}

// ---------------------------------------------------------------------------
// UnicodeLanguageDetector
// ---------------------------------------------------------------------------

/**
 * Language detector using Unicode script-based heuristics.
 *
 * Detects language by analyzing Unicode code points in the text.
 * Detection priority: JA (Hiragana/Katakana) > ZH (CJK without Kana) >
 * language-specific scripts > EN (default fallback).
 *
 * Also supports segmenting mixed-language text into homogeneous chunks
 * for per-segment phonemization.
 *
 * @example
 * ```js
 * import { UnicodeLanguageDetector } from '@piper-plus/g2p/detect';
 *
 * const detector = new UnicodeLanguageDetector(['ja', 'en', 'zh']);
 * detector.detectLanguage('こんにちは'); // => 'ja'
 * detector.detectLanguage('Hello');      // => 'en'
 *
 * detector.segmentText('Hello, こんにちは');
 * // => [{ language: 'en', text: 'Hello, ' }, { language: 'ja', text: 'こんにちは' }]
 * ```
 */
export class UnicodeLanguageDetector {
    /**
     * @param languages - Supported language codes. Defaults to all supported languages.
     */
    constructor(languages?: Language[]);

    /**
     * Detect the primary language of the given text.
     *
     * @param text - Text to analyze.
     * @returns Detected language code.
     */
    detectLanguage(text: string): Language;

    /**
     * Segment text into language-homogeneous chunks.
     *
     * Adjacent characters of the same detected language are grouped together.
     *
     * @param text - Mixed-language text to segment.
     * @returns Array of segments, each with a language code and text content.
     */
    segmentText(text: string): Array<{ language: Language; text: string }>;
}

/**
 * Rewrite CJK punctuation in Latin-script text as ASCII (Issue #823).
 *
 * Fullwidth ASCII symbols and digits become their ASCII forms, 、 and 。 (and
 * their halfwidth forms) become `,` and `.`, and any other CJK punctuation
 * becomes a space. Other characters are left as they are. `G2P` applies this
 * to text for en / es / fr / pt / pt-PT / sv before phonemizing it.
 *
 * @param text - Latin-script text.
 * @returns The text with CJK punctuation rewritten.
 */
export function normalizeCjkPunctuationForLatin(text: string): string;

// ---------------------------------------------------------------------------
// SSML (docs/spec/ssml-contract.toml)
// ---------------------------------------------------------------------------

/**
 * One segment produced by SSML parsing (text + post-segment silence +
 * length_scale). Mirrors `SSMLSegment` of the Python canonical parser.
 */
export interface SsmlSegment {
    /** Text to phonemize; empty for silence-only segments. */
    text: string;
    /** Silence (ms) to insert AFTER this segment; at most 60000 per break. */
    breakMs: number;
    /** `length_scale` multiplier (`>1.0` = slower, `<1.0` = faster), at most 5.0. */
    rate: number;
}

/**
 * Whether `text` is an SSML document: after any leading Unicode White_Space,
 * `<speak` followed by a Unicode White_Space character or `>`
 * (case-sensitive; `<speak/>` is not SSML).
 */
export function isSsml(text: string): boolean;

/**
 * Whether sentence splitters hand `text` on as one SSML unit: after any
 * leading Unicode White_Space, the lowercase `<speak` followed by Unicode
 * White_Space, `>` or `/` (unlike {@link isSsml}, `<speak/>` counts).
 * Mirrors the Python canonical `is_ssml_envelope`.
 */
export function isSsmlEnvelope(text: string): boolean;

/**
 * Parse an SSML string into a list of {@link SsmlSegment}.
 *
 * Non-SSML input gives one segment with the input text. A document that is
 * not well-formed XML falls back to its tag-stripped text.
 *
 * @throws {RangeError} when an SSML input has more than 100000 Unicode code points.
 */
export function parseSsml(ssmlText: string): SsmlSegment[];

/** Static wrapper around {@link isSsml} and {@link parseSsml}. */
export class SsmlParser {
    static isSsml(text: string): boolean;
    static parse(text: string): SsmlSegment[];
}

/**
 * Strip control characters from a text before it is read, by the rule every
 * runtime shares (`docs/spec/input-sanitize-contract.toml`).
 *
 * `\n`, `\t` and `\r` stay; VT, FF and NEL (U+000B, U+000C, U+0085) become a
 * space; every other control character (Unicode category Cc) is removed.
 * Format characters, separators, NBSP and lone surrogates stay. Idempotent.
 * `G2P` and every language class apply this at the start of each public
 * reading method.
 *
 * @param text - Any text.
 * @returns The text without control characters (a non-string is returned as it is).
 */
export function stripControlChars(text: string): string;

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/**
 * Encodes IPA phoneme tokens to Piper-compatible phoneme ID sequences.
 *
 * Handles PUA mapping, phoneme-to-ID lookup, and BOS/EOS/inter-phoneme
 * padding insertion required by Piper TTS models.
 *
 * @example
 * ```js
 * import { Encoder } from '@piper-plus/g2p/encode';
 *
 * const encoder = new Encoder(config.phoneme_id_map);
 * const { phonemeIds } = encoder.encode(tokens);
 * const { phonemeIds, prosodyFlat } = encoder.encodeWithProsody(tokens, prosody);
 * ```
 */
export class Encoder {
    /**
     * @param phonemeIdMap - Phoneme-to-ID mapping from Piper model config (config.json).
     */
    constructor(phonemeIdMap: Record<string, number[]>);

    /**
     * Encode IPA tokens to phoneme IDs.
     *
     * Applies PUA mapping for multi-character tokens, looks up IDs from the
     * phoneme_id_map, and inserts BOS/EOS/inter-phoneme padding in the
     * training layout `BOS, PAD, (id, PAD)..., EOS`: no PAD after an ID that
     * is itself PAD (the pause `_`), and none for a dropped token.
     *
     * @param tokens - IPA phoneme token array from a phonemize() call.
     * @returns Object containing the phoneme ID sequence.
     */
    encode(tokens: string[]): { phonemeIds: number[]; droppedSymbols: string[] };

    /**
     * Encode IPA tokens to phoneme IDs with aligned prosody features.
     *
     * Inserts null/zero prosody entries at padding positions to maintain
     * alignment between phonemeIds and prosody data.
     *
     * @param tokens - IPA phoneme token array.
     * @param prosody - Parallel prosody info array from phonemizeWithProsody().
     * @returns Encoded phoneme IDs and flattened prosody features.
     */
    encodeWithProsody(tokens: string[], prosody: (ProsodyInfo | null)[]): EncodeResult;
}

// ---------------------------------------------------------------------------
// CustomDictionary
// ---------------------------------------------------------------------------

/**
 * Custom dictionary for pronunciation overrides.
 *
 * Supports JSON v1.0/v2.0 format (compatible with Rust/C++ implementations)
 * for user-defined pronunciation rules. Entries are applied as text
 * replacements before phonemization.
 *
 * @example
 * ```js
 * import { CustomDictionary } from '@piper-plus/g2p/custom-dict';
 *
 * // From inline entries
 * const dict = new CustomDictionary({ 'GUI': ['g', 'uː', 'iː'] });
 *
 * // From JSON file
 * const dict = await CustomDictionary.fromJSON('/path/to/dict.json');
 *
 * const { text, replacements } = dict.apply('Open the GUI');
 * ```
 */
export class CustomDictionary {
    /**
     * @param entries - Dictionary entries mapping surface forms to phoneme token arrays.
     */
    constructor(entries?: Record<string, string[]>);

    /**
     * Load a custom dictionary from a JSON file (v1.0 or v2.0 format).
     *
     * Fetches the JSON from the given path or URL and parses entries.
     *
     * @param pathOrUrl - Path or URL to the JSON dictionary file.
     * @returns Loaded CustomDictionary instance.
     */
    static fromJSON(pathOrUrl: string): Promise<CustomDictionary>;

    /**
     * Apply dictionary entries to the input text.
     *
     * Matches surface forms in the text and records their phoneme replacements.
     *
     * @param text - Input text to process.
     * @returns Object with the (possibly modified) text and a map of replacements applied.
     * @deprecated Use {@link applyToText} instead for cross-language API consistency.
     */
    apply(text: string): { text: string; replacements: Map<string, string[]> };

    /**
     * Apply dictionary entries to the input text.
     *
     * Recommended method name, consistent with Python (`apply_to_text()`)
     * and Rust (`apply_to_text()`).
     *
     * @param text - Input text to process.
     * @returns Object with the (possibly modified) text and a map of replacements applied.
     */
    applyToText(text: string): { text: string; replacements: Map<string, string[]> };
}

// ---------------------------------------------------------------------------
// PUA mapping utilities
// ---------------------------------------------------------------------------

/**
 * PUA (Private Use Area) mapping table.
 *
 * Maps multi-character IPA tokens to single Unicode PUA codepoints for
 * compatibility with Piper TTS phoneme_id_map. Must match
 * token_mapper.py FIXED_PUA_MAPPING exactly.
 *
 * @example
 * ```js
 * PUA_MAP['a:']      // => '\ue000'
 * PUA_MAP['ch']      // => '\ue00e'
 * PUA_MAP['N_uvular'] // => '\ue01c'
 * ```
 */
export const PUA_MAP: Record<string, string>;

/**
 * Map a multi-character IPA token to its PUA single codepoint.
 *
 * Returns the original token unchanged if no PUA mapping exists.
 *
 * @param token - IPA token (e.g. "ch", "N_m", "a:").
 * @returns PUA codepoint or original token.
 */
export function mapToken(token: string): string;

/**
 * Reverse-map a PUA codepoint back to its multi-character IPA token.
 *
 * Returns the original character unchanged if it is not a PUA codepoint.
 *
 * @param puaChar - PUA codepoint character.
 * @returns Original multi-character IPA token or the input character.
 */
export function unmapToken(puaChar: string): string;

// ---------------------------------------------------------------------------
// phoneme-extract utilities (Japanese)
// ---------------------------------------------------------------------------

/**
 * Extract phonemes and prosody info from OpenJTalk full-context labels.
 *
 * Replicates the Python phonemize_japanese() logic:
 * - Kurihara-method prosody markers: `[`, `]`, `#`
 * - `pau` to `_` conversion
 * - Context-dependent N variants (N_m, N_n, N_ng, N_uvular)
 * - PUA mapping for multi-character tokens
 * - A1/A2/A3 prosody feature extraction
 *
 * @param labels - Full-context labels from OpenJTalk (newline-separated).
 * @returns Object with PUA-mapped token array and parallel prosody array.
 */
export function extractPhonemesFromLabels(labels: string): {
    tokens: string[];
    prosody: (ProsodyInfo | null)[];
};

/**
 * Apply context-dependent N phoneme rules.
 *
 * Replaces generic "N" tokens with context-specific variants based on
 * the following phoneme:
 * - N_m: before bilabials (m, my, b, by, p, py)
 * - N_n: before alveolars (n, ny, t, ty, d, dy, ts, ch)
 * - N_ng: before velars (k, ky, kw, g, gy, gw)
 * - N_uvular: word-final or before vowels
 *
 * Matches _apply_n_phoneme_rules() in japanese.py.
 *
 * @param tokens - Array of phoneme tokens potentially containing "N".
 * @returns New array with "N" replaced by contextual variants.
 */
export function applyNPhonemeRules(tokens: string[]): string[];

/**
 * Map multi-character IPA tokens to PUA single codepoints.
 *
 * Applies the PUA_MAP to each token in the array. Single-character tokens
 * and tokens without a PUA mapping are passed through unchanged.
 *
 * Matches map_sequence() in token_mapper.py.
 *
 * @param tokens - Array of phoneme tokens.
 * @returns New array with multi-character tokens replaced by PUA codepoints.
 */
export function mapToPUA(tokens: string[]): string[];
