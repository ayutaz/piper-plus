/**
 * AudioResult - TTS output audio wrapper
 *
 * Wraps raw Float32Array samples from the ONNX inference pipeline and
 * provides convenience methods for playback, WAV encoding, and download.
 *
 * Browser-only: relies on AudioContext, Blob, and URL.createObjectURL.
 */

/** @type {AudioContext | null} */
let sharedAudioContext = null;

/**
 * Return a lazily-created AudioContext, reusing it across calls.
 * Creation is deferred until the first invocation so the context is
 * always constructed after a user interaction (required by browsers).
 * @returns {AudioContext}
 */
function getAudioContext() {
  if (!sharedAudioContext) {
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AudioCtx) {
      throw new Error("AudioContext is not available in this environment");
    }
    sharedAudioContext = new AudioCtx();
  }
  // Resume if the context was suspended (auto-play policy).
  if (sharedAudioContext.state === "suspended") {
    void sharedAudioContext.resume().catch((err) => {
      if (typeof console !== "undefined" && console.warn) {
        console.warn("[piper-plus] AudioContext.resume() failed:", err);
      }
    });
  }
  return sharedAudioContext;
}

/**
 * The peak that {@link floatToPcm16} scales by: the largest finite |x| of
 * the samples (NaN and ±Infinity left out, as in Go), 0 for no samples.
 *
 * @param {ArrayLike<number>} samples
 * @returns {number}
 */
export function audioPeak(samples) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (Number.isFinite(a) && a > peak) {
      peak = a;
    }
  }
  return peak;
}

/**
 * Convert model output to PCM16 bit for bit like the canonical
 * `audio_float_to_int16` in src/python/piper_train/vits/utils.py
 * (docs/spec/audio-parity-contract.toml [int16_conversion]):
 * `scale = float32(32767 / max(0.01, peak))`, `y = float32(x * scale)`,
 * clamp to ±32767 and truncate toward zero. Each step is rounded to float32
 * with Math.fround (a double division or product of float32 values, rounded
 * once, equals the float32 operation), so samples whose float64 product
 * truncates to a different integer match the other runtimes. The shared
 * cases are tests/fixtures/int16_conversion/cases.json.
 * NaN and ±Infinity are left out of the peak, as in Go; NaN becomes 0 and
 * ±Infinity ±32767. Without the peak scaling a WAV was as quiet as the raw
 * model output (the zs-v1 base reads Chinese at a peak of about 0.04).
 *
 * `peak` is the peak of the whole model output when `samples` is a part of
 * it: the Python runtime converts the whole output to int16 first and cuts
 * the post-trim from the int16 audio (`_synthesize_ids_core`), so the part
 * that stays keeps the scale of the whole (#1084,
 * tests/fixtures/short_text/post_trim_cases.json). Omitted, it is the peak
 * of `samples`.
 *
 * @param {Float32Array} samples
 * @param {number|null} [peak] - Peak of the model output `samples` was cut
 *   from (see {@link audioPeak}); defaults to the peak of `samples`.
 * @returns {Int16Array}
 */
export function floatToPcm16(samples, peak = null) {
  if (peak === null || peak === undefined) {
    peak = audioPeak(samples);
  }
  // 0.01 is compared as a double, as numpy compares it with the float32 peak.
  const scale = Math.fround(32767 / Math.max(0.01, peak));
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.fround(samples[i] * scale);
    // Int16Array stores NaN as 0; the clamp keeps ±Infinity in range.
    out[i] = Math.trunc(Math.max(-32767, Math.min(32767, v)));
  }
  return out;
}

/**
 * The int16 audio of samples joined from several syntheses, as the Python
 * runtime writes it (`PiperVoice.synthesize`): each segment
 * `[start, end)` is converted by {@link floatToPcm16} with the peak of its
 * own model output, so every sentence keeps its own scale, and the samples
 * outside every segment (the sentence silences) are 0.
 *
 * @param {Float32Array} samples
 * @param {ReadonlyArray<{start: number, end: number, peak: number}>} segments
 * @returns {Int16Array}
 */
function segmentsToPcm16(samples, segments) {
  const out = new Int16Array(samples.length);
  for (const { start, end, peak } of segments) {
    out.set(floatToPcm16(samples.subarray(start, end), peak), start);
  }
  return out;
}

/**
 * Encode PCM 16-bit mono samples into a WAV ArrayBuffer.
 *
 * @param {Int16Array} pcm
 * @param {number}     sampleRate
 * @returns {ArrayBuffer}
 */
function encodeWav(pcm, sampleRate) {
  const numChannels = 1;
  const bitsPerSample = 16;
  const bytesPerSample = bitsPerSample / 8;
  const dataByteLength = pcm.length * bytesPerSample;
  // 44 bytes: RIFF header (12) + fmt sub-chunk (24) + data sub-chunk header (8)
  const headerByteLength = 44;
  const buffer = new ArrayBuffer(headerByteLength + dataByteLength);
  const view = new DataView(buffer);

  // --- RIFF header ---
  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + dataByteLength, true); // file size - 8
  writeString(view, 8, "WAVE");

  // --- fmt sub-chunk ---
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true); // sub-chunk size (PCM = 16)
  view.setUint16(20, 1, true); // audio format (1 = PCM)
  view.setUint16(22, numChannels, true); // number of channels
  view.setUint32(24, sampleRate, true); // sample rate
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true); // byte rate
  view.setUint16(32, numChannels * bytesPerSample, true); // block align
  view.setUint16(34, bitsPerSample, true); // bits per sample

  // --- data sub-chunk ---
  writeString(view, 36, "data");
  view.setUint32(40, dataByteLength, true);

  const offset = headerByteLength;
  for (let i = 0; i < pcm.length; i++) {
    view.setInt16(offset + i * bytesPerSample, pcm[i], true);
  }

  return buffer;
}

/**
 * Write an ASCII string into a DataView at the given byte offset.
 * @param {DataView} view
 * @param {number}   offset
 * @param {string}   str
 */
function writeString(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

/**
 * Deep freeze a TimingResult object so callers cannot accidentally mutate it
 * via `result.timing.phonemes[0].start_ms = ...`. The freeze is shallow at the
 * outer object level plus one level into the `phonemes` array (since each
 * phoneme is a plain object with only primitive fields).
 * @param {object} timing
 * @returns {object}
 */
function deepFreezeTiming(timing) {
  if (timing && Array.isArray(timing.phonemes)) {
    for (const p of timing.phonemes) {
      Object.freeze(p);
    }
    Object.freeze(timing.phonemes);
  }
  return Object.freeze(timing);
}

/**
 * Set by AudioResult's static block: attaches the per-sentence segments to a
 * result. Not part of the package API (src/index.js does not re-export it).
 * @type {(result: AudioResult, segments: Array<{start: number, end: number, peak: number}>) => AudioResult}
 */
let attachSegments;

/**
 * Give `result` the sentence segments its `toWav()` converts one by one
 * (see segmentsToPcm16): `[start, end)` sample ranges in order, each with
 * the peak of its sentence's model output before the post-trim. For
 * `PiperPlus` only (Issue #1503); the public AudioResult API is unchanged.
 *
 * @param {AudioResult} result
 * @param {Array<{start: number, end: number, peak: number}>} segments
 * @returns {AudioResult} `result`
 */
export function withSentenceSegments(result, segments) {
  return attachSegments(result, segments);
}

export class AudioResult {
  /** @type {Float32Array} */
  #samples;
  /** @type {number} */
  #sampleRate;
  /** @type {object | null} Phoneme timing result (TimingResult from timing.js) */
  #timing;
  /** @type {number | null} Peak of the model output the samples were cut from */
  #peak;
  /**
   * Sentences joined into the samples, each converted to int16 by its own
   * peak (withSentenceSegments). Null: one conversion by #peak.
   * @type {ReadonlyArray<{start: number, end: number, peak: number}> | null}
   */
  #segments = null;

  static {
    attachSegments = (result, segments) => {
      const copy = segments.map(({ start, end, peak }) => {
        if (
          !Number.isInteger(start) ||
          !Number.isInteger(end) ||
          start < 0 ||
          end < start ||
          end > result.#samples.length ||
          !(typeof peak === "number" && peak >= 0)
        ) {
          throw new RangeError("segment must be 0 <= start <= end <= samples.length, peak >= 0");
        }
        return Object.freeze({ start, end, peak });
      });
      result.#segments = Object.freeze(copy);
      return result;
    };
  }

  /**
   * @param {Float32Array} samples    - Audio sample data (range: -1.0 to 1.0)
   * @param {number}       [sampleRate=22050] - Sample rate in Hz
   * @param {object|null}  [timing=null] - Phoneme timing result (TimingResult) or null if unavailable
   * @param {number|null}  [peak=null] - Peak of the whole model output when
   *   `samples` is what is left after the post-trim; toWav() scales by it, as
   *   the Python runtime converts the whole output to int16 before the trim.
   *   Null: the peak of `samples`.
   */
  constructor(samples, sampleRate = 22050, timing = null, peak = null) {
    if (!(samples instanceof Float32Array)) {
      throw new TypeError("samples must be a Float32Array");
    }
    if (typeof sampleRate !== "number" || sampleRate <= 0) {
      throw new TypeError("sampleRate must be a positive number");
    }
    if (peak !== null && peak !== undefined && !(typeof peak === "number" && peak >= 0)) {
      throw new TypeError("peak must be a non-negative number or null");
    }
    this.#samples = samples;
    this.#sampleRate = sampleRate;
    // Deep freeze the timing result to prevent accidental mutations.
    // Callers reading `result.timing` get a stable, immutable snapshot.
    this.#timing = timing != null ? deepFreezeTiming(timing) : null;
    this.#peak = peak ?? null;
  }

  /** Audio sample data. */
  get samples() {
    return this.#samples;
  }

  /** Sample rate in Hz. */
  get sampleRate() {
    return this.#sampleRate;
  }

  /** Duration of the audio in seconds. */
  get duration() {
    return this.#samples.length / this.#sampleRate;
  }

  /**
   * Phoneme timing information, or null when the model does not output durations.
   * @returns {object|null}
   */
  get timing() {
    return this.#timing;
  }

  /**
   * Whether phoneme timing information is available for this result.
   * @returns {boolean}
   */
  get hasTimingInfo() {
    return this.#timing != null;
  }

  /**
   * Play the audio through the browser's audio output.
   *
   * The AudioContext is created lazily on the first call so it always
   * follows a user-interaction event (required by autoplay policies).
   *
   * @returns {Promise<void>} Resolves when playback finishes.
   */
  async play() {
    const ctx = getAudioContext();
    const audioBuffer = ctx.createBuffer(1, this.#samples.length, this.#sampleRate);
    audioBuffer.copyToChannel(this.#samples, 0);

    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(ctx.destination);

    return new Promise((resolve) => {
      source.onended = () => resolve();
      source.start();
    });
  }

  /**
   * Generate a WAV Blob (audio/wav).
   * @returns {Blob}
   */
  toBlob() {
    const wavBuffer = this.toWav();
    return new Blob([wavBuffer], { type: "audio/wav" });
  }

  /**
   * Generate a WAV ArrayBuffer (PCM 16-bit, mono), peak-normalized by the
   * peak given to the constructor (the whole model output's) or else by the
   * peak of the samples. The audio of several sentences from
   * `PiperPlus.synthesize()` is normalized sentence by sentence, each by the
   * peak of its own model output, with the sentence silences 0, as the
   * Python runtime writes it.
   * Pure ArrayBuffer operation -- no AudioContext required.
   * @returns {ArrayBuffer}
   */
  toWav() {
    const pcm =
      this.#segments !== null
        ? segmentsToPcm16(this.#samples, this.#segments)
        : floatToPcm16(this.#samples, this.#peak);
    return encodeWav(pcm, this.#sampleRate);
  }

  /**
   * Trigger a file download of the audio as a WAV file.
   * @param {string} [filename='output.wav']
   */
  download(filename = "output.wav") {
    const blob = this.toBlob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    // Clean up after a short delay so the browser has time to start the download.
    setTimeout(() => {
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }, 100);
  }
}
