/**
 * StreamingTTSPipeline & supporting classes
 * Phase 3: ストリーミング再生
 */

import { throwIfAborted, validateAbortSignal } from "./abort.js";

// --- TextChunker ---

// The rules below are the ones of docs/spec/text-splitter-contract.toml, the
// same for every language (Issue #1079).

// The 7 sentence terminators of [[sentence_terminators]]: . ! ? 。 ！ ？ ．
export const SENTENCE_TERMINATORS = Object.freeze([
  ".",
  "!",
  "?",
  "\u3002", // 。
  "\uFF01", // ！
  "\uFF1F", // ？
  "\uFF0E", // ．
]);
const TERMINATOR_SET = new Set(SENTENCE_TERMINATORS);

// The 14 characters of [[closing_punctuation]]. Those right after a run of
// terminators belong to the sentence the run ends (post-consume).
export const CLOSING_PUNCTUATION = Object.freeze([
  '"', // U+0022
  "'", // U+0027
  ")", // U+0029
  "]", // U+005D
  "}", // U+007D
  "\u00BB", // »
  "\u2019", // ’
  "\u201D", // ”
  "\u300D", // 」
  "\u300F", // 』
  "\u3011", // 】
  "\uFF09", // ）
  "\uFF3D", // ］
  "\uFF63", // ｣
]);
const CLOSING_SET = new Set(CLOSING_PUNCTUATION);

// Issue #831: g2p_en reads these full stops as part of the text around them
// ("e.g." is "for example", "i.e." is "that is"), and the training data is
// phonemized without splitting, so they do not end a sentence. See
// [[non_terminating_abbreviations]] in docs/spec/text-splitter-contract.toml.
export const NON_TERMINATING_ABBREVIATIONS = Object.freeze(["e.g.", "i.e."]);

const isDigit = (ch) => (ch >= "0" && ch <= "9") || (ch >= "０" && ch <= "９");
const isAsciiAlnum = (ch) => /^[0-9A-Za-z]$/.test(ch);

/**
 * Whether the full stop at text[i] does not end a sentence (Issue #831): it
 * sits between two digits ("3.14"), or it is one of the full stops of a
 * NON_TERMINATING_ABBREVIATIONS entry (ASCII case-insensitive) that starts
 * the text or follows a character other than an ASCII letter or digit.
 * @param {string} text
 * @param {number} i
 * @returns {boolean}
 */
function isNonTerminatingFullStop(text, i) {
  if (text[i] !== "." && text[i] !== "．") {
    return false;
  }
  if (i > 0 && i + 1 < text.length && isDigit(text[i - 1]) && isDigit(text[i + 1])) {
    return true;
  }
  for (const abbr of NON_TERMINATING_ABBREVIATIONS) {
    for (let j = 0; j < abbr.length; j++) {
      if (abbr[j] !== ".") {
        continue;
      }
      const start = i - j;
      const end = start + abbr.length;
      if (start < 0 || end > text.length) {
        continue;
      }
      if (text.slice(start, end).replace(/[A-Z]/g, (c) => c.toLowerCase()) !== abbr) {
        continue;
      }
      if (start === 0 || !isAsciiAlnum(text[start - 1])) {
        return true;
      }
    }
  }
  return false;
}

/**
 * The `[[ ]]` inline phoneme blocks of text as a Map from start index to end
 * index (Issue #1016). A block runs from `[[` to the first `]` after it when
 * that `]` starts `]]`, the blocks the `[[ ]]` parsers of the other runtimes
 * find (C# InlinePhonemeParser). A `[[` whose first `]` is a lone `]`, or
 * that has no `]` after it, is text. The WASM runtime does not read the
 * notation yet, but splits where the runtimes that do read it split.
 * @param {string} text
 * @returns {Map<number, number>}
 */
function inlinePhonemeBlockEnds(text) {
  const ends = new Map();
  let position = 0;
  for (;;) {
    const start = text.indexOf("[[", position);
    if (start < 0) {
      return ends;
    }
    const close = text.indexOf("]", start + 2);
    if (close < 0) {
      return ends;
    }
    if (text[close + 1] === "]") {
      ends.set(start, close + 2);
      position = close + 2;
    } else {
      // Every "[[" before `close` would stop at the same lone "]".
      position = close + 1;
    }
  }
}

// Unicode White_Space (25 code points), docs/spec/ssml-contract.toml
// [whitespace]. Spelled out: JavaScript's `\s` / `trim()` include U+FEFF and
// leave U+0085.
const UNICODE_WHITE_SPACE = new Set(
  "\t\n\v\f\r \x85\xa0\u1680" +
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a" +
    "\u2028\u2029\u202f\u205f\u3000"
);

/** `text` without leading and trailing Unicode White_Space. */
function trimWhiteSpace(text) {
  let start = 0;
  let end = text.length;
  while (start < end && UNICODE_WHITE_SPACE.has(text[start])) {
    start++;
  }
  while (end > start && UNICODE_WHITE_SPACE.has(text[end - 1])) {
    end--;
  }
  return text.slice(start, end);
}

/**
 * Whether `text` is handed on as one SSML unit instead of being split into
 * sentences (docs/spec/ssml-contract.toml [ssml_envelope], #1080): after any
 * leading Unicode White_Space it starts with the lowercase `<speak` followed
 * by Unicode White_Space, `>` or `/`. `<speaker>` and a bare `<speak` are
 * plain text. It differs from `isSsml` (whether the SSML parser reads the
 * text) only in accepting `/`. The one rule for every place that keeps an
 * SSML text whole: `TextChunker.split` and so
 * `PiperPlus.synthesizeStreaming`. Same as `isSsmlEnvelope` of
 * `@piper-plus/g2p` and the Python canonical `is_ssml_envelope`; kept here
 * so this package does not need a newer `@piper-plus/g2p` than its
 * dependency range allows.
 * @param {string} text
 * @returns {boolean}
 */
export function isSsmlEnvelope(text) {
  if (typeof text !== "string") {
    return false;
  }
  let start = 0;
  while (start < text.length && UNICODE_WHITE_SPACE.has(text[start])) {
    start++;
  }
  if (!text.startsWith("<speak", start)) {
    return false;
  }
  const after = text.charAt(start + "<speak".length);
  return after !== "" && (UNICODE_WHITE_SPACE.has(after) || after === ">" || after === "/");
}

export class TextChunker {
  /**
   * Split text into sentence chunks by the rules of
   * docs/spec/text-splitter-contract.toml, which are the same for every
   * language (Issue #1079):
   * - A chunk ends at one of the SENTENCE_TERMINATORS, except a full stop
   *   between two digits ("3.14") or in "e.g." / "i.e." (Issue #831).
   * - The terminators right after it, and then the CLOSING_PUNCTUATION right
   *   after those, are part of the same boundary: "Wait... what?" gives
   *   ["Wait...", "what?"], "本当？」！" gives ["本当？」", "！"].
   *   Whitespace ends the run.
   * - Nothing inside a `[[ ]]` inline phoneme block ends a chunk (Issue #1016).
   * - Each chunk is trimmed, and empty chunks are dropped.
   * - An SSML envelope ({@link isSsmlEnvelope}) is not split: it is one
   *   chunk, trimmed of Unicode White_Space (#1080).
   * @param {string} text
   * @param {string} [_lang] - Ignored. Kept so callers that pass the language
   *   keep working; the rules do not depend on it.
   * @returns {string[]}
   */
  static split(text, _lang) {
    if (!text) {
      return [];
    }
    if (isSsmlEnvelope(text)) {
      return [trimWhiteSpace(text)];
    }
    const chunks = [];
    const push = (chunk) => {
      const trimmed = chunk.trim();
      if (trimmed) {
        chunks.push(trimmed);
      }
    };
    const blockEnds = text.includes("[[") ? inlinePhonemeBlockEnds(text) : new Map();
    let chunkStart = 0;
    let i = 0;
    while (i < text.length) {
      const blockEnd = blockEnds.get(i);
      if (blockEnd !== undefined) {
        i = blockEnd;
        continue;
      }
      if (!TERMINATOR_SET.has(text[i]) || isNonTerminatingFullStop(text, i)) {
        i++;
        continue;
      }
      // Only the first terminator of a run needs the full-stop check: one
      // right after another terminator has no digit or letter before it.
      i++;
      while (i < text.length && TERMINATOR_SET.has(text[i])) {
        i++;
      }
      while (i < text.length && CLOSING_SET.has(text[i])) {
        i++;
      }
      push(text.slice(chunkStart, i));
      chunkStart = i;
    }
    push(text.slice(chunkStart));
    return chunks;
  }
}

// --- RingBuffer ---

export class RingBuffer {
  /**
   * @param {number} capacity - Maximum number of items
   */
  constructor(capacity) {
    this._capacity = capacity;
    this._buffer = new Array(capacity);
    this._head = 0; // read position
    this._tail = 0; // write position
    this._count = 0;
  }

  /**
   * Add an item. If full, overwrite the oldest.
   * @param {Float32Array} item
   */
  enqueue(item) {
    if (this._count === this._capacity) {
      // Overwrite oldest: advance head
      this._buffer[this._tail] = item;
      this._tail = (this._tail + 1) % this._capacity;
      this._head = (this._head + 1) % this._capacity;
    } else {
      this._buffer[this._tail] = item;
      this._tail = (this._tail + 1) % this._capacity;
      this._count++;
    }
  }

  /**
   * Remove and return the oldest item, or null if empty.
   * @returns {Float32Array|null}
   */
  dequeue() {
    if (this._count === 0) {
      return null;
    }
    const item = this._buffer[this._head];
    this._buffer[this._head] = undefined;
    this._head = (this._head + 1) % this._capacity;
    this._count--;
    return item;
  }

  /**
   * @returns {number} Current number of items
   */
  size() {
    return this._count;
  }
}

// --- ChunkCrossfader ---

export class ChunkCrossfader {
  /**
   * @param {number} crossfadeMs - Crossfade duration in milliseconds
   * @param {number} sampleRate - Audio sample rate
   */
  constructor(crossfadeMs, sampleRate) {
    this._crossfadeMs = crossfadeMs;
    this._sampleRate = sampleRate;
    this._prevTail = null;
  }

  /**
   * Add a chunk and return the crossfaded result.
   * @param {Float32Array} chunk
   * @returns {Float32Array}
   */
  addChunk(chunk) {
    if (chunk.length === 0) {
      return new Float32Array(0);
    }

    const fadeLen = Math.ceil((this._sampleRate * this._crossfadeMs) / 1000);

    if (this._prevTail === null || fadeLen === 0) {
      // First chunk or no crossfade: store tail and return a copy
      this._storeTail(chunk, fadeLen);
      return new Float32Array(chunk);
    }

    // Crossfade the overlap region
    const prev = this._prevTail;
    const actualFadeLen = Math.min(fadeLen, prev.length, chunk.length);
    const output = new Float32Array(chunk.length);

    const fadeDenom = actualFadeLen > 1 ? actualFadeLen - 1 : 1;
    for (let i = 0; i < actualFadeLen; i++) {
      const t = actualFadeLen === 1 ? 0.5 : i / fadeDenom;
      output[i] = prev[i] * (1 - t) + chunk[i] * t;
    }

    // Copy the rest of the chunk after the fade region
    for (let i = actualFadeLen; i < chunk.length; i++) {
      output[i] = chunk[i];
    }

    this._storeTail(chunk, fadeLen);
    return output;
  }

  /**
   * Store the tail of the chunk for next crossfade.
   * @param {Float32Array} chunk
   * @param {number} fadeLen
   */
  _storeTail(chunk, fadeLen) {
    if (fadeLen === 0 || chunk.length === 0) {
      this._prevTail = null;
      return;
    }
    const start = Math.max(0, chunk.length - fadeLen);
    this._prevTail = chunk.slice(start);
  }
}

// --- StreamingTTSPipeline ---

export class StreamingTTSPipeline {
  /**
   * `synthesize` receives what `phonemize` returned for the same chunk, as
   * is: phoneme ids, or an object that also carries their prosody rows
   * (PiperPlus.synthesizeStreaming passes `{ phonemeIds, prosodyFeatures,
   * language }`).
   *
   * @param {Object} opts
   * @param {function(string): Promise<*>} opts.phonemize
   * @param {function(*): Promise<Float32Array>} opts.synthesize
   * @param {function(Float32Array): void} opts.onAudioChunk
   */
  constructor({ phonemize, synthesize, onAudioChunk }) {
    if (typeof phonemize !== "function") {
      throw new TypeError("phonemize must be a function");
    }
    if (typeof synthesize !== "function") {
      throw new TypeError("synthesize must be a function");
    }
    if (typeof onAudioChunk !== "function") {
      throw new TypeError("onAudioChunk must be a function");
    }
    this._phonemize = phonemize;
    this._synthesize = synthesize;
    this._onAudioChunk = onAudioChunk;
  }

  /**
   * Split text, then pipeline: phonemize chunk N+1 while synthesizing chunk N.
   *
   * `options.signal` is checked at chunk boundaries only: before the first
   * chunk, before each inference and before each chunk is handed over. An
   * inference that has started runs to its end. Once the signal aborts, no
   * further chunk is inferred or handed over (the one phonemized ahead is
   * dropped) and the Promise rejects with `signal.reason`, as fetch() does
   * (docs/spec/streaming-api-contract.toml `[error_handling.cancellation]`).
   *
   * @param {string} text
   * @param {string} lang
   * @param {Object} [options]
   * @param {AbortSignal} [options.signal]
   */
  async synthesizeAndPlay(text, lang, options = {}) {
    const signal = validateAbortSignal(options.signal, "options.signal");
    throwIfAborted(signal);
    const chunks = TextChunker.split(text, lang);
    if (chunks.length === 0) {
      return;
    }

    // Phonemize the first chunk
    let nextPhonemeIds = await this._phonemize(chunks[0]);

    for (let i = 0; i < chunks.length; i++) {
      const currentIds = nextPhonemeIds;
      throwIfAborted(signal);

      // Pipeline: synthesize current chunk while phonemizing next chunk
      const synthesizePromise = this._synthesize(currentIds);
      const phonemizePromise =
        i + 1 < chunks.length ? this._phonemize(chunks[i + 1]) : Promise.resolve(null);

      const [audio, nextIds] = await Promise.all([synthesizePromise, phonemizePromise]);

      throwIfAborted(signal);
      this._onAudioChunk(audio);
      nextPhonemeIds = nextIds;
    }
  }
}
