/**
 * PiperPlus.synthesize() of plain text goes sentence by sentence, as the
 * Python runtime's PiperVoice.synthesize (= synthesize_stream_raw joined)
 * does (Issue #1503, docs/spec/streaming-api-contract.toml [non_streaming]):
 *
 * - The text is split by TextChunker.split (text-splitter-contract.toml);
 *   each sentence is phonemized and inferred once, in order, so a case of
 *   `split_cases` (tests/fixtures/text_splitter/contract.json, the sentences
 *   made by the canonical Python splitter) takes len(expected) inferences.
 * - The samples are, for every sentence: its audio (its own Strategy A / B
 *   and post-trim), then trunc(sentenceSilence * sample_rate) zeros, after
 *   the last sentence too. sentenceSilence defaults to 0.2 s; 0 adds none.
 *   WASM has no Strategy C (short-text-contract.toml), so nothing surrounds
 *   a sentence's audio.
 * - toWav() converts each sentence to int16 by the peak of that sentence's
 *   model output (Python's audio_float_to_int16 per sentence); the sentence
 *   silence is 0.
 * - The timing joins the sentences by phoneme-timing-contract.toml
 *   [concatenation]: each sentence's entries are shifted by the samples
 *   handed over before it (sentence silence included), and
 *   total_duration_ms is the length of the returned audio.
 * - synthesizeWithVoiceCloning (and synthesizeFromReferenceAudio, which
 *   calls synthesize) take plain text the same way.
 * - Unchanged: an SSML text is one unit (synthesizeSsml).
 *
 * Before #1503 synthesize() inferred the whole text once and added no
 * silence, so a two-sentence text had another phoneme count and length than
 * in Python and C++ (#1442).
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { PiperPlus, TextChunker } from "../../src/index.js";

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const SAMPLE_RATE = 22050;
const HOP = 256;
const FRAMES_PER_ID = 4;
const INPUTS = ["input", "input_lengths", "scales"];
const SPEAKER_INPUTS = ["input", "input_lengths", "scales", "speaker_embedding"];
const SPEAKER_METADATA = [
  { name: "speaker_embedding", isTensor: true, type: "float32", shape: [1, 4] },
];

const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "..", "..");
// The shared cases of docs/spec/text-splitter-contract.toml.
const SPLIT_CASES = JSON.parse(
  readFileSync(join(REPO_ROOT, "tests", "fixtures", "text_splitter", "contract.json"), "utf8")
).split_cases;

/**
 * Body length of the k-th sentence: at least 20 ids, so no sentence is
 * short enough for Strategy A / B and only the EOS-region trim runs, and a
 * different length for every position so the order is visible in the audio.
 */
const bodyLength = (k) => 20 + k;

/**
 * A PiperPlus wired as `_init()` wires it. The session returns
 * FRAMES_PER_ID frames per id, each frame filled with `marker + (i + 1) /
 * 1000` (`marker` from the first body id, so every sentence's audio is
 * distinct), and FRAMES_PER_ID durations per id. The phonemizer gives the
 * k-th distinct sentence it sees `bodyLength(k)` body ids and records the
 * texts it was asked for.
 */
function makePiper({ inputNames = INPUTS, inputMetadata = [] } = {}) {
  const runs = [];
  const phonemized = [];
  const bodies = new Map();
  const piper = new PiperPlus();
  piper._ort = { Tensor: FakeTensor };
  piper._config = {
    audio: { sample_rate: SAMPLE_RATE, hop_size: HOP },
    language_id_map: { ja: 0, en: 1 },
    inference: { noise_scale: 0.667, length_scale: 1, noise_w: 0.8 },
    phoneme_id_map: { _: [0], "^": [1], $: [2] },
  };
  piper._session = {
    inputNames,
    inputMetadata,
    run: async (feeds) => {
      runs.push(feeds);
      const ids = [...feeds.input.data].map(Number);
      const n = ids.length;
      const marker = ids[1] / 10;
      const audio = new Float32Array(n * FRAMES_PER_ID * HOP);
      for (let i = 0; i < n; i++) {
        audio.fill(marker + (i + 1) / 1000, i * FRAMES_PER_ID * HOP, (i + 1) * FRAMES_PER_ID * HOP);
      }
      return {
        output: { data: audio, dims: [1, 1, audio.length] },
        durations: { data: new Float32Array(n).fill(FRAMES_PER_ID), dims: [1, n] },
      };
    },
  };
  piper._phonemizer = {
    detectLanguage: () => "en",
    encode: (text) => {
      phonemized.push(text);
      if (!bodies.has(text)) {
        bodies.set(text, bodyLength(bodies.size));
      }
      const length = bodies.get(text);
      // First body id 10 * (k + 1): the marker of the k-th distinct sentence.
      const first = 10 * bodies.size;
      const phonemeIds = [1, ...Array.from({ length }, (_, i) => first + i), 2];
      return { phonemeIds, prosodyFeatures: null };
    },
    dispose: () => {},
  };
  piper._initialized = true;
  return { piper, runs, phonemized };
}

/**
 * The audio the fake session gives a sentence of `length` body ids whose
 * first body id is `first`, after the EOS-region trim (the EOS frames go).
 */
function sentenceAudio(length, first) {
  const n = length + 2;
  const marker = first / 10;
  const out = new Float32Array((n - 1) * FRAMES_PER_ID * HOP);
  for (let i = 0; i < n - 1; i++) {
    out.fill(marker + (i + 1) / 1000, i * FRAMES_PER_ID * HOP, (i + 1) * FRAMES_PER_ID * HOP);
  }
  return out;
}

/** The samples of `sentences` joined with `silence` zeros after each one. */
function expectedSamples(sentences, silence) {
  const parts = sentences.map((_, k) => sentenceAudio(bodyLength(k), 10 * (k + 1)));
  const total = parts.reduce((sum, p) => sum + p.length + silence, 0);
  const out = new Float32Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.length + silence;
  }
  return out;
}

const frameMs = (HOP / SAMPLE_RATE) * 1000;

describe("synthesize() of plain text runs one inference per sentence (Issue #1503)", () => {
  for (const { input, expected } of SPLIT_CASES) {
    it(`${JSON.stringify(input)} -> ${expected.length} inference(s)`, async () => {
      // The shared split agrees with the fixture, so a failure below is the
      // synthesis path, not the splitter.
      assert.deepEqual(TextChunker.split(input), expected, "TextChunker.split");
      const { piper, runs, phonemized } = makePiper();
      const result = await piper.synthesize(input, { language: "en" });
      assert.equal(runs.length, expected.length, "inferences");
      assert.deepEqual(phonemized, expected, "sentences phonemized, in order");
      // 0.2 s by default: trunc(0.2 * 22050) = 4410 zeros after every sentence.
      assert.deepEqual(result.samples, expectedSamples(expected, 4410), "samples");
    });
  }
});

describe("synthesize() ends every sentence with sentenceSilence seconds of zeros", () => {
  const text = "Hello. World! Bye.";
  const sentences = ["Hello.", "World!", "Bye."];

  // trunc, not round: 0.03 * 22050 = 661.5 -> 661 (Python int()).
  for (const [options, silence] of [
    [{}, 4410],
    [{ sentenceSilence: 0.5 }, 11025],
    [{ sentenceSilence: 0.03 }, 661],
    [{ sentenceSilence: 0 }, 0],
  ]) {
    it(`${JSON.stringify(options)} -> ${silence} samples after each sentence`, async () => {
      const { piper, runs } = makePiper();
      const result = await piper.synthesize(text, { language: "en", ...options });
      assert.equal(runs.length, 3);
      assert.deepEqual(result.samples, expectedSamples(sentences, silence));
    });
  }

  it("is the concatenation of the synthesizeStreaming chunks", async () => {
    for (const options of [{}, { sentenceSilence: 0.03 }, { sentenceSilence: 0 }]) {
      const streamed = makePiper();
      const chunks = [];
      await streamed.piper.synthesizeStreaming(text, {
        language: "en",
        ...options,
        onChunk: (chunk) => chunks.push(chunk),
      });
      const whole = await makePiper().piper.synthesize(text, { language: "en", ...options });
      const joined = new Float32Array(chunks.reduce((sum, c) => sum + c.length, 0));
      let offset = 0;
      for (const c of chunks) {
        joined.set(c, offset);
        offset += c.length;
      }
      assert.deepEqual(whole.samples, joined, JSON.stringify(options));
    }
  });

  it("refuses a negative or non-finite sentenceSilence before any inference", async () => {
    for (const sentenceSilence of [-0.1, Number.NaN, Number.POSITIVE_INFINITY, "0.2"]) {
      const { piper, runs } = makePiper();
      await assert.rejects(piper.synthesize(text, { language: "en", sentenceSilence }), RangeError);
      assert.equal(runs.length, 0);
    }
  });
});

describe("synthesize() timing joins the sentences by [concatenation]", () => {
  const text = "Hello. World! Bye.";
  const sentences = ["Hello.", "World!", "Bye."];

  for (const [options, silence] of [
    [{}, 4410],
    [{ sentenceSilence: 0.03 }, 661],
    [{ sentenceSilence: 0 }, 0],
  ]) {
    it(`offsets are the samples handed over before the sentence (${JSON.stringify(options)})`, async () => {
      const { piper } = makePiper();
      const result = await piper.synthesize(text, { language: "en", ...options });
      assert.ok(result.timing, "the fake model has durations");

      const expected = [];
      let emitted = 0;
      for (let k = 0; k < sentences.length; k++) {
        const offsetMs = (emitted / SAMPLE_RATE) * 1000;
        // BOS (position 0) and EOS give no entry; body id j is at position j + 1.
        for (let j = 0; j < bodyLength(k); j++) {
          const startMs = (j + 1) * FRAMES_PER_ID * frameMs;
          expected.push({
            start_ms: startMs + offsetMs,
            end_ms: startMs + FRAMES_PER_ID * frameMs + offsetMs,
            duration_ms: FRAMES_PER_ID * frameMs,
          });
        }
        emitted += sentenceAudio(bodyLength(k), 10 * (k + 1)).length + silence;
      }
      const got = result.timing.phonemes.map(({ start_ms, end_ms, duration_ms }) => ({
        start_ms,
        end_ms,
        duration_ms,
      }));
      assert.equal(got.length, expected.length, "entries");
      for (let i = 0; i < expected.length; i++) {
        for (const key of ["start_ms", "end_ms", "duration_ms"]) {
          assert.ok(
            Math.abs(got[i][key] - expected[i][key]) < 1e-9,
            `entry ${i} ${key}: ${got[i][key]} != ${expected[i][key]}`
          );
        }
      }
      // The length of the stream handed over, the last sentence silence included.
      assert.equal(emitted, result.samples.length);
      assert.ok(
        Math.abs(result.timing.total_duration_ms - (emitted / SAMPLE_RATE) * 1000) < 1e-9,
        "total_duration_ms"
      );
      assert.equal(result.timing.sample_rate, SAMPLE_RATE);
      assert.ok(Object.isFrozen(result.timing.phonemes[0]), "deep frozen");
    });
  }

  it("a single sentence keeps its 0-based timing", async () => {
    const { piper } = makePiper();
    const result = await piper.synthesize("Hello.", { language: "en", sentenceSilence: 0 });
    assert.equal(result.timing.phonemes.length, bodyLength(0));
    assert.ok(Math.abs(result.timing.phonemes[0].start_ms - FRAMES_PER_ID * frameMs) < 1e-9);
  });
});

/** The int16 samples of a 44-byte-header PCM WAV. */
const wavPcm = (wav) => new Int16Array(wav.slice(44));

/**
 * Equal int16 arrays, reported by the first differing index (deepEqual's
 * diff of ~100k samples takes tens of seconds).
 */
function assertSamePcm(actual, expected) {
  assert.equal(actual.length, expected.length, "number of int16 samples");
  const i = actual.findIndex((v, k) => v !== expected[k]);
  assert.equal(i, -1, `first differing int16 sample at ${i}: ${actual[i]} != ${expected[i]}`);
}

describe("toWav() converts each sentence by its own peak, as Python does", () => {
  // Python's synthesize_ids_to_raw converts each sentence's whole model
  // output with audio_float_to_int16 (scale = 32767 / max(0.01, peak) of
  // that output) before the trim, and the sentence silence is zero bytes.
  // The fake model gives the k-th sentence a peak of about k + 1, so one
  // scale for the whole text would make the first sentence half as loud.
  const text = "Hello. World!";
  const sentences = ["Hello.", "World!"];

  for (const [options, silence] of [
    [{}, 4410],
    [{ sentenceSilence: 0.03 }, 661],
    [{ sentenceSilence: 0 }, 0],
  ]) {
    it(`is each sentence's own WAV with ${silence} zeros after it (${JSON.stringify(options)})`, async () => {
      const whole = await makePiper().piper.synthesize(text, { language: "en", ...options });
      // One instance, so each sentence gets the ids it gets in the whole text.
      const { piper: single } = makePiper();
      const parts = [];
      for (const sentence of sentences) {
        const alone = await single.synthesize(sentence, { language: "en", sentenceSilence: 0 });
        parts.push(wavPcm(alone.toWav()));
      }
      const expected = new Int16Array(parts.reduce((sum, p) => sum + p.length + silence, 0));
      let offset = 0;
      for (const p of parts) {
        expected.set(p, offset);
        offset += p.length + silence;
      }
      assertSamePcm(wavPcm(whole.toWav()), expected);
      // Each sentence reaches the int16 peak of its own output's scale.
      assert.ok(Math.abs(parts[0].reduce((m, v) => Math.max(m, Math.abs(v)), 0) - 32735) <= 32);
    });
  }

  it("a single sentence keeps the WAV it had (one peak, the pre-trim one)", async () => {
    const { piper } = makePiper();
    const result = await piper.synthesize("Hello.", { language: "en", sentenceSilence: 0 });
    // The model output of the sentence: 22 ids, EOS frames trimmed; the
    // pre-trim peak is that of the EOS frame (1 + 22 / 1000).
    const prePeak = Math.fround(1 + 22 / 1000);
    const scale = Math.fround(32767 / Math.max(0.01, prePeak));
    const expected = Int16Array.from(result.samples, (x) =>
      Math.trunc(Math.max(-32767, Math.min(32767, Math.fround(x * scale))))
    );
    assertSamePcm(wavPcm(result.toWav()), expected);
  });

  it("toBlob() carries the same WAV", async () => {
    const result = await makePiper().piper.synthesize(text, { language: "en" });
    const blob = result.toBlob();
    assert.deepEqual(new Uint8Array(await blob.arrayBuffer()), new Uint8Array(result.toWav()));
  });
});

describe("the other plain-text entry points go sentence by sentence too", () => {
  const text = "Hello. World! Bye.";
  const sentences = ["Hello.", "World!", "Bye."];
  const speakerEmbedding = new Float32Array([0.5, 0.5, 0.5, 0.5]);

  it("synthesizeWithVoiceCloning", async () => {
    const { piper, runs, phonemized } = makePiper({
      inputNames: SPEAKER_INPUTS,
      inputMetadata: SPEAKER_METADATA,
    });
    const result = await piper.synthesizeWithVoiceCloning(text, speakerEmbedding, {
      language: "en",
    });
    assert.equal(runs.length, 3);
    assert.deepEqual(phonemized, sentences);
    for (const feeds of runs) {
      assert.deepEqual([...feeds.speaker_embedding.data], [...speakerEmbedding]);
    }
    assert.deepEqual(result.samples, expectedSamples(sentences, 4410));
    const plain = await makePiper({
      inputNames: SPEAKER_INPUTS,
      inputMetadata: SPEAKER_METADATA,
    }).piper.synthesize(text, { language: "en", speakerEmbedding });
    assert.deepEqual(result.timing, plain.timing);
  });

  it("synthesizeFromReferenceAudio", async () => {
    const { piper, runs } = makePiper({
      inputNames: SPEAKER_INPUTS,
      inputMetadata: SPEAKER_METADATA,
    });
    const encoder = { encode: async () => speakerEmbedding };
    const result = await piper.synthesizeFromReferenceAudio({
      text,
      referenceWav: new Float32Array(16000),
      encoder,
      options: { language: "en", sentenceSilence: 0 },
    });
    assert.equal(runs.length, 3);
    assert.deepEqual(result.samples, expectedSamples(sentences, 0));
  });

  it("an SSML text stays one unit (not split into sentences)", async () => {
    const { piper, phonemized } = makePiper();
    await piper.synthesize("<speak>Hello. World!</speak>", { language: "en" });
    assert.deepEqual(phonemized, ["Hello. World!"]);
  });
});
