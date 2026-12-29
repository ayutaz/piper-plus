/**
 * SpeakerEncoder — Browser-based voice cloning via compatible ECAPA-TDNN or
 * CAM++ ONNX models.
 *
 * Loads a speaker encoder model, computes mel spectrograms from AudioBuffer
 * or Float32Array input, and extracts speaker embeddings for voice cloning.
 *
 * Mel spectrogram parameters (unified across all runtimes — see
 * docs/reference/speaker-encoder-contract.md):
 *   sr=16000, n_fft=400 (Kaldi 25ms@16kHz), hop=160, n_mels=80,
 *   fmin=20, fmax=7600. Layout is frame-major (CAM++ expects [batch, T, 80]).
 *   Per-band CMVN (mean subtraction) is applied after log-mel.
 *
 * `frontEnd: "kaldi-fbank"` instead reproduces the recipe the public zs-v1
 * base was verified with (scripts/public_base_runtime.py): kaiser_best
 * resample -> torchaudio Kaldi fbank -> mean subtraction -> CAM++ -> L2
 * normalization (see ./kaldi-fbank.js). The default front end does not match
 * that recipe, so use this option for the zs-v1 base.
 *
 * Mirrors (default front end):
 *   - Python: src/python/piper_train/speaker_encoder/audio_utils.py
 *   - Rust:   src/rust/piper-core/src/speaker_encoder.rs
 *   - Go:     src/go/piperplus/speaker_encoder.go
 *   - C#:     src/csharp/PiperPlus.Core/Inference/SpeakerEncoder.cs
 *
 * @module speaker-encoder
 */

import { kaldiFbank, resampleKaiserBest } from "./kaldi-fbank.js";

const MEL_SAMPLE_RATE = 16000;
const MEL_N_FFT = 400; // Kaldi frame_length=25ms at 16kHz = 400 samples
const MEL_HOP_LENGTH = 160;
const MEL_N_MELS = 80;
const MEL_FMIN = 20;
const MEL_FMAX = 7600;

const FRONT_ENDS = new Set(["mel", "kaldi-fbank"]);

export class SpeakerEncoder {
  /** @private */
  constructor() {
    this._session = null;
    this._ort = null;
    this._frontEnd = "mel";
  }

  /**
   * Initialize the speaker encoder with an ONNX model.
   *
   * @param {Object} options
   * @param {string} [options.modelUrl] - URL to the speaker encoder ONNX model.
   * @param {ArrayBuffer|Uint8Array} [options.modelData] - Model bytes, used
   *   instead of modelUrl (e.g. after verifying a download's hash).
   * @param {"mel"|"kaldi-fbank"} [options.frontEnd="mel"] - Feature front
   *   end. "kaldi-fbank" matches the public zs-v1 base's CAM++ recipe and
   *   returns L2-normalized embeddings.
   * @param {Object} [options.ort] - onnxruntime-web instance (defaults to globalThis.ort).
   * @returns {Promise<SpeakerEncoder>}
   */
  static async initialize(options = {}) {
    const instance = new SpeakerEncoder();
    const ort = options.ort || globalThis.ort;
    if (!ort) {
      throw new Error("onnxruntime-web is required. Pass it via options.ort or load it globally.");
    }
    instance._ort = ort;

    const frontEnd = options.frontEnd ?? "mel";
    if (!FRONT_ENDS.has(frontEnd)) {
      throw new Error(`options.frontEnd must be "mel" or "kaldi-fbank", got ${frontEnd}`);
    }
    instance._frontEnd = frontEnd;

    const model = options.modelData ?? options.modelUrl;
    if (!model) {
      throw new Error("options.modelUrl or options.modelData is required for SpeakerEncoder");
    }

    // ONNX Runtime 1.24-1.28 graph optimizations (even the basic level)
    // change CAM++ output (cosine 0.998 against the unoptimized and 1.29+
    // result), and the peer range allows those versions; the encoder runs
    // once per reference, so the unoptimized graph costs little.
    instance._session = await ort.InferenceSession.create(model, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: frontEnd === "kaldi-fbank" ? "disabled" : "all",
    });

    return instance;
  }

  /**
   * Encode audio into a speaker embedding vector.
   *
   * @param {AudioBuffer|Float32Array} audio - Audio data to encode.
   *   AudioBuffer: several channels are averaged to one (as the Rust / Go / C#
   *   WAV readers do); auto-resamples from buffer's sample rate.
   *   Float32Array: assumed to be mono 16kHz PCM.
   * @param {number} [sampleRate] - Sample rate when audio is Float32Array (default: 16000).
   * @returns {Promise<Float32Array>} Speaker embedding (typically 192 or 256 dimensions).
   */
  async encode(audio, sampleRate) {
    if (!this._session) {
      throw new Error("SpeakerEncoder not initialized. Call SpeakerEncoder.initialize() first.");
    }

    let samples;
    let rate;

    if (typeof AudioBuffer !== "undefined" && audio instanceof AudioBuffer) {
      samples = mixToMono(audio);
      rate = audio.sampleRate;
    } else if (audio instanceof Float32Array) {
      samples = audio;
      rate = sampleRate || MEL_SAMPLE_RATE;
    } else {
      throw new TypeError("audio must be an AudioBuffer or Float32Array");
    }

    if (samples.length === 0) {
      throw new Error("Audio samples cannot be empty");
    }

    const kaldi = this._frontEnd === "kaldi-fbank";
    // Resample to 16kHz if needed
    let resampled = samples;
    if (rate !== MEL_SAMPLE_RATE) {
      resampled = kaldi
        ? resampleKaiserBest(samples, rate, MEL_SAMPLE_RATE)
        : resampleLinear(samples, rate, MEL_SAMPLE_RATE);
    }

    // Compute features (frame-major layout: [n_frames * n_mels])
    const mel = kaldi ? subtractBandMeans(kaldiFbank(resampled)) : computeMelSpectrogram(resampled);
    const nFrames = mel.length / MEL_N_MELS;

    if (nFrames === 0) {
      throw new Error("Audio is too short for mel spectrogram computation");
    }

    // Create input tensor: [1, n_frames, n_mels] — CAM++ expects time-first
    // (Fbank) layout, matching Rust/Go/C# canonical runtimes.
    const ort = this._ort;
    const melTensor = new ort.Tensor("float32", mel, [1, nFrames, MEL_N_MELS]);

    // Read first input/output name dynamically (CAM++ uses "feats", not "input")
    const inputName = (this._session.inputNames && this._session.inputNames[0]) || "feats";

    const results = await this._session.run({ [inputName]: melTensor });
    const outputTensor = results.output || results[Object.keys(results)[0]];
    const embedding = new Float32Array(outputTensor.data);

    return kaldi ? l2Normalize(embedding) : embedding;
  }

  /**
   * Release all resources held by this encoder.
   */
  dispose() {
    if (this._session) {
      if (typeof this._session.release === "function") {
        this._session.release();
      }
      this._session = null;
    }
    this._ort = null;
  }
}

// ---------------------------------------------------------------------------
// Audio processing helpers (internal)
// ---------------------------------------------------------------------------

// Average the channels to one, the way the Rust / Go / C# WAV readers and
// the Python inference do (Issue #1522): sum in channel order in float32,
// then divide by the channel count. A mono buffer is passed through as is.
function mixToMono(buffer) {
  const channels = buffer.numberOfChannels;
  if (channels <= 1) {
    return buffer.getChannelData(0);
  }
  const data = [];
  for (let ch = 0; ch < channels; ch++) {
    data.push(buffer.getChannelData(ch));
  }
  const mono = new Float32Array(buffer.length);
  for (let i = 0; i < mono.length; i++) {
    let sum = 0;
    for (let ch = 0; ch < channels; ch++) {
      sum = Math.fround(sum + data[ch][i]);
    }
    mono[i] = Math.fround(sum / channels);
  }
  return mono;
}

// features -= features.mean(dim=0) on a frame-major [frames * 80] array.
function subtractBandMeans(feats) {
  const frames = feats.length / MEL_N_MELS;
  for (let m = 0; m < MEL_N_MELS; m++) {
    let sum = 0;
    for (let f = 0; f < frames; f++) {
      sum += feats[f * MEL_N_MELS + m];
    }
    const mean = sum / frames;
    for (let f = 0; f < frames; f++) {
      feats[f * MEL_N_MELS + m] -= mean;
    }
  }
  return feats;
}

function l2Normalize(embedding) {
  let sumSquares = 0;
  for (const v of embedding) {
    sumSquares += v * v;
  }
  const norm = Math.sqrt(sumSquares);
  if (!Number.isFinite(norm) || norm === 0) {
    throw new Error("Speaker encoder returned a zero or non-finite embedding");
  }
  return embedding.map((v) => v / norm);
}

/**
 * Resample audio via linear interpolation.
 * @param {Float32Array} samples
 * @param {number} fromRate
 * @param {number} toRate
 * @returns {Float32Array}
 */
function resampleLinear(samples, fromRate, toRate) {
  if (fromRate === toRate) {
    return samples;
  }

  const ratio = fromRate / toRate;
  const outputLen = Math.ceil(samples.length / ratio);
  const output = new Float32Array(outputLen);

  for (let i = 0; i < outputLen; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;

    if (idx + 1 < samples.length) {
      output[i] = samples[idx] * (1 - frac) + samples[idx + 1] * frac;
    } else if (idx < samples.length) {
      output[i] = samples[idx];
    }
  }

  return output;
}

/**
 * Compute log mel spectrogram with per-band CMVN (mean subtraction).
 *
 * @param {Float32Array} samples - Mono 16kHz audio.
 * @returns {Float32Array} Flattened [n_frames * n_mels] in frame-major order.
 *   Layout matches CAM++'s expected input shape [batch, T, 80].
 *   Index: mel_spec[frame_idx * MEL_N_MELS + mel_idx].
 */
// fr32 forces a value to its nearest float32 representation. Used at every
// arithmetic step so the JS path matches Python's float32 semantics
// byte-for-byte (see test/generate_speaker_encoder_golden.py — F32 alias).
// This includes the DFT angle math — Python/Rust canonical both use
// fully-f32 angles, which CMVN preserves enough variation to give the
// expected non-zero log-mel values. Switching to f64 angles (as Go does)
// produces near-zero values for pure sines because the cleaner DFT
// flattens the per-frame energy that CMVN then subtracts away.
const fr32 = Math.fround;

export function computeMelSpectrogram(samples) {
  const melFilters = createMelFilterbank();
  const window = hannWindow(MEL_N_FFT);

  const nFrames =
    samples.length >= MEL_N_FFT ? Math.floor((samples.length - MEL_N_FFT) / MEL_HOP_LENGTH) + 1 : 0;

  const fftBins = Math.floor(MEL_N_FFT / 2) + 1;
  // Frame-major layout: melSpec[frameIdx * MEL_N_MELS + melIdx]
  const melSpec = new Float32Array(nFrames * MEL_N_MELS);

  for (let frameIdx = 0; frameIdx < nFrames; frameIdx++) {
    const start = frameIdx * MEL_HOP_LENGTH;

    // Power spectrum via DFT — fully f32 arithmetic (fr32 at every step).
    // Mirrors Python golden generator (test/generate_speaker_encoder_golden.py)
    // and Rust canonical (src/rust/piper-core/src/speaker_encoder.rs) which
    // both use f32 angles. The accumulated f32 truncation introduces the
    // per-frame variation that CMVN preserves; f64 angles produce a cleaner
    // DFT that CMVN flattens to zero (Go workaround diverges from layer-1
    // golden parity by ~2-4 abs log-mel).
    const powerSpec = new Float32Array(fftBins);
    for (let k = 0; k < fftBins; k++) {
      let real = fr32(0);
      let imag = fr32(0);
      const freq = fr32((fr32(-2 * Math.PI) * fr32(k)) / fr32(MEL_N_FFT));
      for (let n = 0; n < MEL_N_FFT; n++) {
        const winSample =
          start + n < samples.length ? fr32(fr32(samples[start + n]) * fr32(window[n])) : fr32(0);
        const angle = fr32(freq * fr32(n));
        real = fr32(real + fr32(winSample * fr32(Math.cos(angle))));
        imag = fr32(imag + fr32(winSample * fr32(Math.sin(angle))));
      }
      powerSpec[k] = fr32(fr32(real * real) + fr32(imag * imag));
    }

    // Apply mel filterbank — frame-major storage.
    for (let melIdx = 0; melIdx < MEL_N_MELS; melIdx++) {
      let energy = fr32(0);
      for (let k = 0; k < fftBins; k++) {
        energy = fr32(energy + fr32(melFilters[melIdx * fftBins + k] * powerSpec[k]));
      }
      // np.log accepts a Python float (f64); the output is then cast to f32
      // when stored in mel_spec (which is dtype=F32). Match that here.
      melSpec[frameIdx * MEL_N_MELS + melIdx] = fr32(Math.log(Math.max(fr32(energy), 1e-10)));
    }
  }

  // CMVN: subtract per-band mean across all frames (global mean normalisation).
  // Matches Rust/Go/C# / Python (test/generate_speaker_encoder_golden.py).
  if (nFrames > 0) {
    for (let melIdx = 0; melIdx < MEL_N_MELS; melIdx++) {
      let sum = fr32(0);
      for (let frameIdx = 0; frameIdx < nFrames; frameIdx++) {
        sum = fr32(sum + melSpec[frameIdx * MEL_N_MELS + melIdx]);
      }
      const mean = fr32(sum / fr32(nFrames));
      for (let frameIdx = 0; frameIdx < nFrames; frameIdx++) {
        melSpec[frameIdx * MEL_N_MELS + melIdx] = fr32(
          melSpec[frameIdx * MEL_N_MELS + melIdx] - mean
        );
      }
    }
  }

  return melSpec;
}

export function hannWindow(length) {
  const window = new Float32Array(length);
  for (let n = 0; n < length; n++) {
    window[n] = fr32(fr32(0.5) * fr32(1 - Math.cos((fr32(2 * Math.PI) * fr32(n)) / fr32(length))));
  }
  return window;
}

export function createMelFilterbank() {
  const fftBins = Math.floor(MEL_N_FFT / 2) + 1;
  const filterbank = new Float32Array(MEL_N_MELS * fftBins);

  const melFmin = hzToMel(fr32(MEL_FMIN));
  const melFmax = hzToMel(fr32(MEL_FMAX));

  const melPoints = [];
  for (let i = 0; i <= MEL_N_MELS + 1; i++) {
    // Python: F32(mel_fmin) + (mel_fmax - mel_fmin) * F32(i) / F32(N_MELS + 1)
    melPoints.push(
      fr32(melFmin + fr32((fr32(melFmax - melFmin) * fr32(i)) / fr32(MEL_N_MELS + 1)))
    );
  }

  const binPoints = melPoints.map((m) =>
    fr32((fr32(melToHz(m)) * fr32(MEL_N_FFT)) / fr32(MEL_SAMPLE_RATE))
  );

  for (let m = 0; m < MEL_N_MELS; m++) {
    // Convert to integer bin indices (matching Python's np.floor().astype(int))
    const left = Math.floor(binPoints[m]);
    let center = Math.floor(binPoints[m + 1]);
    let right = Math.floor(binPoints[m + 2]);

    // Edge case: if the triangle collapses to a single bin, widen it to
    // guarantee a non-zero response (matches Python reference).
    if (left === center && center === right) {
      center = Math.min(center + 1, fftBins - 1);
      right = Math.min(right + 2, fftBins - 1);
    } else if (left === center) {
      center = Math.min(center + 1, fftBins - 1);
    }
    if (center === right) {
      right = Math.min(right + 1, fftBins - 1);
    }

    // Rising slope — float32 arithmetic.
    for (let k = left; k < center; k++) {
      if (center > left) {
        filterbank[m * fftBins + k] = fr32(fr32(k - left) / fr32(center - left));
      }
    }

    // Falling slope.
    for (let k = center; k < right; k++) {
      if (right > center) {
        filterbank[m * fftBins + k] = fr32(fr32(right - k) / fr32(right - center));
      }
    }

    // Ensure center bin always has weight >= 1.0 (the Python reference
    // upcasts to f64 inside max() and stores the f64 1.0 as f32 1.0).
    if (center < fftBins) {
      filterbank[m * fftBins + center] = Math.max(filterbank[m * fftBins + center], 1.0);
    }
  }

  return filterbank;
}

export function hzToMel(hz) {
  return fr32(fr32(2595) * fr32(Math.log10(fr32(1 + fr32(hz) / fr32(700)))));
}

export function melToHz(mel) {
  return fr32(fr32(700) * fr32(Math.pow(10, fr32(mel) / fr32(2595)) - 1));
}

export function resampleLinearForTesting(samples, fromRate, toRate) {
  return resampleLinear(samples, fromRate, toRate);
}

// Aggregator for cross-runtime golden-fixture parity tests
// (test/js/test-speaker-encoder-parity.js). Bundles the constants and
// internal helpers the test harness destructures, so callers see one
// stable shape rather than touching ten named imports.
export const _internalForTesting = {
  MEL_SAMPLE_RATE,
  MEL_N_FFT,
  MEL_HOP_LENGTH,
  MEL_N_MELS,
  MEL_FMIN,
  MEL_FMAX,
  hannWindow,
  createMelFilterbank,
  computeMelSpectrogram,
  resampleLinear,
  hzToMel,
  melToHz,
};
