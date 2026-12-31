/**
 * Short-text mitigation (Strategy A + B) and the Issue #499 EOS-region trim.
 *
 * Imports only `./audio-result.js` (which has no imports and needs no
 * browser API until a method such as play() is called), so that
 * `bin/piper-cli.js` (the Node parity / RTF surface, which installs only
 * onnxruntime-node) applies the same post-processing as
 * `PiperPlus.synthesize()`. `index.js` re-exports the public names, so the
 * public API is unchanged.
 */

import { audioPeak, floatToPcm16 } from "./audio-result.js";

// Short-text mitigation constants (keep in sync with other runtimes —
// docs/spec/short-text-contract.toml).
//
// Issue #356: MIN_PHONEME_IDS was 40, but tsukuyomi 6lang testing showed
// synthesis is stable down to ~8 IDs. 40 caused Strategy A to fire on
// already-stable inputs and leak padding artifacts. 15 keeps Strategy A
// active for genuinely tiny inputs only. MIN_BODY_FOR_STRATEGY_A = 3
// additionally bypasses Strategy A when the body (= phoneme IDs minus
// BOS/EOS) is too small for padding to outweigh content (e.g. 「あ。」).
export const MIN_PHONEME_IDS = 15;
export const MIN_BODY_FOR_STRATEGY_A = 3;
// Number of EOS frames retained by the durations-based Strategy A trim.
// 0 = drop the entire EOS region (issue #356).
export const TRIM_EOS_MAX_FRAMES = 0;
// Default hop length when config.json does not declare audio.hop_size.
export const DEFAULT_HOP_SIZE = 256;
const TRIM_THRESHOLD_RMS = 0.01;
const TRIM_MIN_SAMPLES = 2205; // 22050 Hz * 0.1 s
const TRIM_WINDOW_SIZE = 256;

// ---------------------------------------------------------------------------
// Short-text mitigation helpers (Strategy A + B)
// ---------------------------------------------------------------------------

/**
 * Strategy A: Pad short phoneme ID sequences with silence tokens.
 *
 * Inserts pause tokens (ID = 0) evenly after BOS and before EOS until the
 * sequence reaches MIN_PHONEME_IDS length.  Also pads prosodyFeatures with
 * zero triplets at matching positions when present.
 *
 * Strategy A is skipped when the body (= phoneme IDs minus BOS / EOS) is
 * shorter than MIN_BODY_FOR_STRATEGY_A — see issue #356.
 *
 * The returned object now also carries `frontPad` / `backPad` (the number
 * of pad tokens inserted on each side) so the durations-based post-trim
 * can locate the padding precisely. Existing callers that only consumed
 * `phonemeIds` / `prosodyFeatures` / `wasPadded` continue to work
 * unchanged (object extension, not breaking).
 *
 * @param {number[]} phonemeIds
 * @param {number[][]|null} prosodyFeatures
 * @returns {{ phonemeIds: number[], prosodyFeatures: number[][]|null, wasPadded: boolean, frontPad: number, backPad: number }}
 */
export function padPhonemeIds(phonemeIds, prosodyFeatures) {
  const n = phonemeIds.length;
  const bodyLen = n - 2; // exclude BOS / EOS
  if (bodyLen < MIN_BODY_FOR_STRATEGY_A) {
    return { phonemeIds, prosodyFeatures, wasPadded: false, frontPad: 0, backPad: 0 };
  }
  if (n >= MIN_PHONEME_IDS) {
    return { phonemeIds, prosodyFeatures, wasPadded: false, frontPad: 0, backPad: 0 };
  }

  const padTotal = MIN_PHONEME_IDS - n;
  const padFront = Math.floor(padTotal / 2);
  const padBack = padTotal - padFront;

  // phonemeIds layout: [BOS, ...body..., EOS]
  const bos = phonemeIds.slice(0, 1);
  const body = phonemeIds.slice(1, -1);
  const eos = phonemeIds.slice(-1);

  const padded = [
    ...bos,
    ...new Array(padFront).fill(0),
    ...body,
    ...new Array(padBack).fill(0),
    ...eos,
  ];

  let paddedProsody = null;
  if (prosodyFeatures != null) {
    const pBos = prosodyFeatures.slice(0, 1);
    const pBody = prosodyFeatures.slice(1, -1);
    const pEos = prosodyFeatures.slice(-1);
    paddedProsody = [
      ...pBos,
      ...new Array(padFront).fill(null).map(() => [0, 0, 0]),
      ...pBody,
      ...new Array(padBack).fill(null).map(() => [0, 0, 0]),
      ...pEos,
    ];
  }

  return {
    phonemeIds: padded,
    prosodyFeatures: paddedProsody,
    wasPadded: true,
    frontPad: padFront,
    backPad: padBack,
  };
}

/**
 * Strategy A precise post-trim using the model's duration output.
 * Mirrors the Python reference (src/python_run/piper_plus/voice.py
 * `_trim_padding_by_durations`) so all runtimes produce byte-equal output
 * for the same inputs (issue #356).
 *
 * Padded layout: `[BOS, pad×frontPad, ...body..., pad×backPad, EOS]`.
 *
 * Trimming policy:
 *   - BOS + front padding: stripped completely
 *   - Back padding: stripped completely
 *   - EOS: keep only `eosMaxFrames` frames (default 0 — drop the entire EOS)
 *
 * All frame→sample conversions use `Math.trunc()` (truncation toward zero),
 * matching `int()` in Python and `as i64` in Rust. `Math.round()` is *not*
 * used because it would diverge from the other runtimes.
 *
 * @param {Float32Array} audio  Audio samples in the range -1.0 to 1.0
 * @param {number[]|Float32Array|null} durations  Per-phoneme frame counts
 * @param {number} frontPad
 * @param {number} backPad
 * @param {number} hopSize  VITS hop length (samples per frame)
 * @param {number} [eosMaxFrames=TRIM_EOS_MAX_FRAMES]
 * @returns {Float32Array} Trimmed audio (or the original if inputs are inconsistent)
 */
export function trimPaddingByDurations(
  audio,
  durations,
  frontPad,
  backPad,
  hopSize,
  eosMaxFrames = TRIM_EOS_MAX_FRAMES
) {
  const range = paddingTrimRange(audio.length, durations, frontPad, backPad, hopSize, eosMaxFrames);
  // subarray() avoids a copy; subscribers that mutate must already clone.
  return range === null ? audio : audio.subarray(range[0], range[1]);
}

/**
 * The range [start, end) of a model output of `total` samples that
 * {@link trimPaddingByDurations} keeps, or null when it keeps all of it
 * (inconsistent arguments, or a cut that would leave nothing). `start` is
 * the front cut: the samples of BOS + the front padding, which the phoneme
 * timing shifts back by (phoneme-timing-contract.toml
 * [calculation.post_trim_offset], Issue #1447).
 *
 * @returns {[number, number]|null}
 */
function paddingTrimRange(total, durations, frontPad, backPad, hopSize, eosMaxFrames) {
  if (frontPad <= 0 && backPad <= 0) {
    return null;
  }
  if (durations == null || hopSize <= 0) {
    return null;
  }
  const expectedLen = 1 + frontPad + backPad + 1; // BOS + pads + EOS
  if (durations.length < expectedLen) {
    return null;
  }

  // Front: BOS + front padding samples (truncated).
  let frontSum = 0;
  for (let i = 0; i < 1 + frontPad; i++) {
    frontSum += durations[i];
  }
  const frontSamples = Math.trunc(frontSum * hopSize);

  // Back: back padding samples + EOS excess (over eosMaxFrames).
  let backPadSum = 0;
  if (backPad > 0) {
    // Equivalent to durations[-(1+backPad) : -1] in Python.
    const start = durations.length - 1 - backPad;
    for (let i = start; i < durations.length - 1; i++) {
      backPadSum += durations[i];
    }
  }
  const backPadSamples = Math.trunc(backPadSum * hopSize);
  const eosFrames = durations[durations.length - 1];
  const eosExcess = Math.max(0, eosFrames - eosMaxFrames);
  const backSamples = backPadSamples + Math.trunc(eosExcess * hopSize);

  const start = Math.max(0, frontSamples);
  let end = total - backSamples;
  if (end < start) {
    end = start;
  }
  if (start >= total || end <= 0 || start >= end) {
    return null;
  }
  return [start, end];
}

/**
 * Tier 1 workaround for Issue #499: trim the EOS region from the tail for
 * **every** inference path (long-text included).
 *
 * `VitsModel.infer()` expands attention with `ceil(w)` but exposes the raw
 * float `w` as the `durations` output. The EOS frame(s) generated under
 * `ceil` carry decoder leakage that sounds like the final syllable was
 * repeated — clearly audible on fine-tuned models such as
 * `piper-plus-tsukuyomi-chan`. {@link trimPaddingByDurations} already drops
 * the EOS region only when Strategy A short-text padding was applied; this
 * helper applies the same drop to every other inference path so long-text
 * outputs do not retain the audible doubled tail.
 *
 * Mirrors `src/python_run/piper_plus/voice.py::_trim_eos_region` so all runtimes
 * produce byte-equal output for the same `(audio, durations[-1], hopSize,
 * eosMaxFrames)` tuple. The sample-count conversion uses `Math.trunc()` to
 * match Python's `int(...)` semantics — cross-runtime contract (Issue #499).
 *
 * @param {Float32Array} audio  Audio samples in the range -1.0 to 1.0
 * @param {number[]|Float32Array|null} durations  Per-phoneme frame counts
 * @param {number} hopSize  VITS hop length (samples per frame)
 * @param {number} [eosMaxFrames=TRIM_EOS_MAX_FRAMES]
 * @returns {Float32Array} Trimmed audio (or the original if inputs are inconsistent)
 */
export function trimEosRegion(audio, durations, hopSize, eosMaxFrames = TRIM_EOS_MAX_FRAMES) {
  if (hopSize <= 0 || durations == null || durations.length === 0) {
    return audio;
  }
  const eosFrames = durations[durations.length - 1];
  const eosCeil = Math.ceil(eosFrames);
  const eosExcess = Math.max(0, eosCeil - eosMaxFrames);
  if (eosExcess <= 0) {
    return audio;
  }
  // Math.trunc() makes the frame→sample conversion explicit so the truncation
  // contract holds even when `hopSize` (or any intermediate product) ends up
  // non-integer — matches Python `int(...)` and Rust `as i64`. Without this
  // the implementation would rely on TypedArray.subarray()'s implicit index
  // coercion, which diverges around boundary float values.
  const trimSamples = Math.trunc(eosExcess * hopSize);
  if (trimSamples >= audio.length) {
    return audio;
  }
  // subarray() avoids a copy; subscribers that mutate must already clone.
  return audio.subarray(0, audio.length - trimSamples);
}

/**
 * The range [start, end) that the RMS silence trim keeps, read from
 * peak-normalised int16 audio. Same rule as `_trim_silence` of
 * src/python_run/piper_plus/voice.py (docs/spec/short-text-contract.toml
 * `[trim]`, fixture tests/fixtures/short_text/rms_trim_cases.json):
 *
 * - length <= TRIM_MIN_SAMPLES (2205): keep everything.
 * - Non-overlapping windows from sample 0; floor(length / windowSize)
 *   windows, the remainder is not judged.
 * - A window is sound when sqrt(mean((s / 32768.0)^2)) > 0.01.
 * - No sound window: keep the first TRIM_MIN_SAMPLES.
 * - Otherwise keep from the first sound window to the end of the last one,
 *   widened around its centre to TRIM_MIN_SAMPLES when shorter.
 *
 * @param {Int16Array|ArrayLike<number>} pcm16 - Peak-normalised int16 samples
 * @param {number} [windowSize=256] - RMS window size in samples
 * @returns {[number, number]} start and end sample (end exclusive)
 */
export function rmsTrimRange(pcm16, windowSize = TRIM_WINDOW_SIZE) {
  const n = pcm16.length;
  if (n <= TRIM_MIN_SAMPLES) {
    return [0, n];
  }

  const nWindows = Math.floor(n / windowSize);
  let firstAbove = -1;
  let lastAbove = -1;
  for (let w = 0; w < nWindows; w++) {
    const offset = w * windowSize;
    let sumSq = 0;
    for (let j = 0; j < windowSize; j++) {
      const s = pcm16[offset + j] / 32768.0;
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / windowSize);
    if (rms > TRIM_THRESHOLD_RMS) {
      if (firstAbove < 0) {
        firstAbove = w;
      }
      lastAbove = w;
    }
  }

  if (firstAbove < 0) {
    // All silence — keep the minimum length from the start.
    return [0, TRIM_MIN_SAMPLES];
  }

  let startSample = firstAbove * windowSize;
  let endSample = Math.min((lastAbove + 1) * windowSize, n);

  // Ensure minimum length
  if (endSample - startSample < TRIM_MIN_SAMPLES) {
    const center = Math.floor((startSample + endSample) / 2);
    startSample = Math.max(0, center - Math.floor(TRIM_MIN_SAMPLES / 2));
    endSample = Math.min(n, startSample + TRIM_MIN_SAMPLES);
    startSample = Math.max(0, endSample - TRIM_MIN_SAMPLES);
  }
  return [startSample, endSample];
}

/**
 * Strategy A (post-step): Trim leading and trailing silence from model
 * output when the model gives no durations.
 *
 * The decision is made on the peak-normalised int16 samples the WAV writer
 * stores (see {@link rmsTrimRange}), so it matches the Python runtime and
 * does not depend on the model's output level; the cut is applied to the
 * float samples. Keeps at least TRIM_MIN_SAMPLES to avoid empty audio.
 *
 * @param {Float32Array} audio - Model output samples (before normalisation)
 * @param {number} [windowSize=256] - RMS window size in samples
 * @returns {Float32Array}
 */
export function trimSilence(audio, windowSize = TRIM_WINDOW_SIZE) {
  if (audio.length <= TRIM_MIN_SAMPLES) {
    return audio;
  }
  const [startSample, endSample] = rmsTrimRange(floatToPcm16(audio), windowSize);
  return audio.slice(startSample, endSample);
}

/**
 * The hop size the trims and the timing convert frames with:
 * `audio.hop_size` of config.json, or DEFAULT_HOP_SIZE (256) when it is
 * missing or not a positive whole number (tests/fixtures/short_text/contract.json
 * `trim.hop_size_cases`). `PiperPlus._hopSize()` and bin/piper-cli.js both
 * read it here.
 *
 * @param {object|null|undefined} config - Parsed config.json
 * @returns {number}
 */
export function resolveHopSize(config) {
  const hopSize = config?.audio?.hop_size;
  return Number.isInteger(hopSize) && hopSize > 0 ? hopSize : DEFAULT_HOP_SIZE;
}

/**
 * The post-trim of one inference, in the order of `_synthesize_ids_core` of
 * src/python_run/piper_plus/voice.py (`_apply_post_trim`): a padded input is
 * cut by its durations ({@link trimPaddingByDurations}) or, without
 * durations, by the RMS trim ({@link trimSilence}); an unpadded input with
 * durations loses its EOS region ({@link trimEosRegion}).
 *
 * Python converts the whole model output to int16 before it cuts, so the
 * part that stays keeps the scale of the whole output even when the peak is
 * in the part that is cut (#1084, tests/fixtures/short_text/post_trim_cases.json).
 * The float samples are cut as they are; `peak` is the peak of the whole
 * output, to be given to `floatToPcm16(audio, peak)` or
 * `new AudioResult(audio, sampleRate, timing, peak)`.
 *
 * @param {Float32Array} audio - Model output
 * @param {number[]|Float32Array|null} durations - Model durations, or null
 * `frontTrimSamples` is the number of samples the durations-based padding
 * trim cut from the START of the output (BOS + the front padding), else 0
 * (the EOS-region trim only shortens the tail; the RMS trim runs only
 * without durations, so without timing). The phoneme timing of the
 * inference shifts back by it (phoneme-timing-contract.toml
 * [calculation.post_trim_offset], Issue #1447).
 *
 * @param {{ wasPadded: boolean, frontPad: number, backPad: number, hopSize: number }} opts
 * @returns {{ audio: Float32Array, peak: number, frontTrimSamples: number }}
 */
export function applyPostTrim(audio, durations, { wasPadded, frontPad, backPad, hopSize }) {
  const peak = audioPeak(audio);
  const hasDurations = durations !== null && durations !== undefined;
  let out = audio;
  let frontTrimSamples = 0;
  if (wasPadded) {
    // Prefer the durations-based precise trim (issue #356); fall back to the
    // RMS trim only when durations are unavailable.
    if (hasDurations) {
      const range = paddingTrimRange(
        audio.length,
        durations,
        frontPad,
        backPad,
        hopSize,
        TRIM_EOS_MAX_FRAMES
      );
      if (range !== null) {
        // subarray() avoids a copy; subscribers that mutate must already clone.
        out = audio.subarray(range[0], range[1]);
        frontTrimSamples = range[0];
      }
    } else {
      out = trimSilence(audio);
    }
  } else if (hasDurations) {
    // Tier 1 workaround for Issue #499: even without short-text padding,
    // the EOS region carries decoder leakage that sounds like the final
    // syllable was repeated.
    out = trimEosRegion(audio, durations, hopSize);
  }
  return { audio: out, peak, frontTrimSamples };
}

/**
 * Strategy B: Adjust noise scales for short inputs.
 *
 * For inputs shorter than MIN_PHONEME_IDS, attenuate noiseScale and noiseW
 * proportionally while keeping lengthScale unchanged.
 *
 * @param {number} phonemeCount - Number of phoneme IDs
 * @param {number} noiseScale
 * @param {number} noiseW
 * @returns {{ noiseScale: number, noiseW: number }}
 */
export function adjustScalesForShortInput(phonemeCount, noiseScale, noiseW) {
  if (phonemeCount >= MIN_PHONEME_IDS) {
    return { noiseScale, noiseW };
  }

  const ratio = Math.min(1.0, phonemeCount / MIN_PHONEME_IDS);
  return {
    noiseScale: noiseScale * Math.max(0.5, ratio),
    noiseW: noiseW * Math.max(0.4, ratio),
  };
}
