/**
 * The per-sentence paths of PiperPlus read a sentence the way synthesize()
 * reads it.
 *
 * - synthesizeStreaming: each sentence gets the short-text handling of
 *   docs/spec/short-text-contract.toml (Strategy B scales, Strategy A
 *   padding and its post-trim, the Issue #499 EOS-region trim), as the
 *   Python runtime does (`PiperVoice.synthesize_stream_raw` runs every
 *   sentence through `synthesize_ids_to_raw`). Before, it ran the bare ids.
 *   It also waits for the warm-up and checks `speakerEmbedding` as
 *   synthesize() does, and ends every chunk with `sentenceSilence` seconds
 *   of silence (default 0.2), as `synthesize_stream_raw` ends every chunk
 *   with `sentence_silence`.
 * - synthesizeSsml (and synthesize() of an SSML text): every text segment
 *   gets `options.speakerEmbedding` and the short-text handling, as
 *   `PiperVoice._synthesize_ssml_segments` runs every segment through
 *   `synthesize_ids_to_raw`. Before, the segments ran the bare ids without
 *   the embedding, so a zero-shot model read them in its default voice (or
 *   failed when its speaker_embedding dimension is dynamic).
 * - synthesizeWithVoiceCloning trims as synthesize() trims (durations-based
 *   padding trim, the EOS-region trim, RMS only without durations), and
 *   builds the timing from the ids before padding, as synthesize() and
 *   `PiperVoice.synthesize_with_timing` (`original_ids`) do.
 * - SSML, as `PiperVoice._synthesize_ssml_segments`: a `<break>` is
 *   round(sample_rate * ms / 1000) samples (Python's round, half to even),
 *   the output ends with round(sentenceSilence * sample_rate) samples of
 *   silence (default 0.2 s), and synthesizeStreaming reads an SSML text as
 *   one chunk instead of splitting the markup into sentences.
 * - synthesizeStreaming runs one inference per sentence of the shared split
 *   cases (tests/fixtures/text_splitter/contract.json), and hands the first
 *   chunk over after one inference (Issue #1089, the #1017 shape).
 * - synthesizeStreaming stops at a sentence boundary when `options.signal`
 *   aborts (Issue #1416, [error_handling.cancellation] of
 *   docs/spec/streaming-api-contract.toml): no sentence after the abort is
 *   inferred, a running inference is not cut (mid_sentence_abort = false),
 *   nothing more is handed over, and the Promise rejects with
 *   `signal.reason`, as fetch() does.
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "node:test";
import assert from "node:assert/strict";

import { PiperPlus } from "../../src/index.js";
import { MIN_PHONEME_IDS } from "../../src/short-text.js";

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const HOP = 256;
const FRAMES_PER_ID = 4;

/**
 * A PiperPlus wired as `_init()` wires it. The session records each run's
 * feeds and returns FRAMES_PER_ID frames per id, each frame filled with the
 * id's position so trims are visible in the samples.
 */
function makePiper({ inputNames, inputMetadata = [], encode, config = {}, onRun = () => {} }) {
  const runs = [];
  const piper = new PiperPlus();
  piper._ort = { Tensor: FakeTensor };
  piper._config = {
    audio: { sample_rate: 22050, hop_size: HOP },
    language_id_map: { ja: 0, en: 1 },
    inference: { noise_scale: 0.667, length_scale: 1, noise_w: 0.8 },
    ...config,
  };
  piper._session = {
    inputNames,
    inputMetadata,
    run: async (feeds) => {
      runs.push(feeds);
      onRun(runs.length);
      const n = feeds.input.dims[1];
      const audio = new Float32Array(n * FRAMES_PER_ID * HOP);
      for (let i = 0; i < n; i++) {
        audio.fill((i + 1) / 100, i * FRAMES_PER_ID * HOP, (i + 1) * FRAMES_PER_ID * HOP);
      }
      return {
        output: { data: audio, dims: [1, 1, audio.length] },
        durations: { data: new Float32Array(n).fill(FRAMES_PER_ID), dims: [1, n] },
      };
    },
  };
  piper._phonemizer = { detectLanguage: () => "ja", encode, dispose: () => {} };
  piper._initialized = true;
  return { piper, runs };
}

/** BOS, `bodyLength` ids, EOS, and a distinct prosody row on each body id. */
function encoded(bodyLength, seed) {
  const phonemeIds = [1, ...Array.from({ length: bodyLength }, (_, i) => 10 + i), 2];
  const prosodyFeatures = phonemeIds.map((_, i) =>
    i === 0 || i === phonemeIds.length - 1 ? [0, 0, 0] : [seed + i, 1, 2]
  );
  return { phonemeIds, prosodyFeatures };
}

const feedSummary = (feeds) => ({
  input: [...feeds.input.data].map(Number),
  scales: [...feeds.scales.data],
  prosody: feeds.prosody_features ? [...feeds.prosody_features.data].map(Number) : null,
});

describe("synthesizeStreaming applies the short-text strategies per sentence", () => {
  // A sentence short enough for Strategy A and B, and one long enough for
  // neither (only the EOS-region trim).
  const sentences = new Map([
    ["はい。", encoded(5, 100)],
    ["今日はとても良い天気ですね。", encoded(30, 200)],
  ]);
  const text = [...sentences.keys()].join("");

  it("each sentence is fed and trimmed as synthesize() feeds and trims it", async () => {
    const inputNames = ["input", "input_lengths", "scales", "lid", "prosody_features"];
    const encode = (sentence) => sentences.get(sentence);

    const streamed = makePiper({ inputNames, encode });
    const chunks = [];
    await streamed.piper.synthesizeStreaming(text, {
      language: "ja",
      sentenceSilence: 0,
      onChunk: (chunk) => chunks.push(chunk),
    });
    assert.equal(chunks.length, sentences.size);

    const single = makePiper({ inputNames, encode });
    let i = 0;
    for (const sentence of sentences.keys()) {
      const result = await single.piper.synthesize(sentence, {
        language: "ja",
        sentenceSilence: 0,
      });
      assert.deepEqual(
        feedSummary(streamed.runs[i]),
        feedSummary(single.runs[i]),
        `feeds of sentence ${i}`
      );
      assert.deepEqual(chunks[i], result.samples, `audio of sentence ${i}`);
      i++;
    }

    // The short sentence was padded (Strategy A) with lowered noise
    // (Strategy B); the long one was not.
    assert.equal(streamed.runs[0].input.dims[1], MIN_PHONEME_IDS);
    assert.ok(streamed.runs[0].scales.data[0] < 0.667 - 1e-6);
    assert.equal(streamed.runs[1].input.dims[1], 32);
    assert.ok(Math.abs(streamed.runs[1].scales.data[0] - 0.667) < 1e-6);
  });
});

describe("synthesizeSsml passes speakerEmbedding to every segment", () => {
  const ssml = '<speak>はい。<break time="100ms"/>いいえ。</speak>';
  const encode = () => encoded(20, 0);

  it("a model with a fixed speaker_embedding dimension reads the given embedding", async () => {
    const { piper, runs } = makePiper({
      inputNames: ["input", "input_lengths", "scales", "speaker_embedding"],
      inputMetadata: [
        { name: "speaker_embedding", isTensor: true, type: "float32", shape: [1, 4] },
      ],
      encode,
    });
    const speakerEmbedding = new Float32Array([0.5, 0.5, 0.5, 0.5]);
    for (const call of [
      () => piper.synthesizeSsml(ssml, { speakerEmbedding }),
      () => piper.synthesize(ssml, { speakerEmbedding }),
    ]) {
      runs.length = 0;
      await call();
      assert.equal(runs.length, 2);
      for (const feeds of runs) {
        assert.deepEqual([...feeds.speaker_embedding.data], [...speakerEmbedding]);
      }
    }
  });

  it("a model with a dynamic dimension reads the width from config.json", async () => {
    // A dynamic width takes config.json's speaker_embedding_dim (Issue #1082).
    const { piper, runs } = makePiper({
      config: { speaker_embedding_dim: 256 },
      inputNames: ["input", "input_lengths", "scales", "speaker_embedding"],
      inputMetadata: [
        {
          name: "speaker_embedding",
          isTensor: true,
          type: "float32",
          shape: ["batch", "embedding_dim"],
        },
      ],
      encode,
    });
    // A symbolic width is config.json's speaker_embedding_dim (Issue #1082;
    // no width is assumed); another width, 192 included, is wrong-dim before
    // any inference.
    const speakerEmbedding = new Float32Array(256).fill(0.1);
    await piper.synthesizeSsml(ssml, { speakerEmbedding });
    assert.equal(runs.length, 2);
    for (const feeds of runs) {
      assert.deepEqual(feeds.speaker_embedding.dims, [1, 256]);
      assert.deepEqual([...feeds.speaker_embedding.data], [...speakerEmbedding]);
    }
    runs.length = 0;
    for (const width of [3, 192]) {
      await assert.rejects(
        piper.synthesizeSsml(ssml, { speakerEmbedding: new Float32Array(width).fill(0.1) }),
        (err) =>
          err.message.startsWith(
            `piper-plus: speaker_embedding: wrong-dim (expected 256 values, got ${width})`
          )
      );
    }
    assert.equal(runs.length, 0);
  });
});

const SAMPLE_RATE = 22050;
const PROSODY_INPUTS = ["input", "input_lengths", "scales", "lid", "prosody_features"];
const SPEAKER_INPUTS = ["input", "input_lengths", "scales", "speaker_embedding"];
const SPEAKER_METADATA = [
  { name: "speaker_embedding", isTensor: true, type: "float32", shape: [1, 4] },
];

describe("synthesizeStreaming sentence silence, warm-up and option checks", () => {
  const sentences = new Map([
    ["はい。", encoded(5, 100)],
    ["今日はとても良い天気ですね。", encoded(30, 200)],
  ]);
  const text = [...sentences.keys()].join("");
  const encode = (sentence) => sentences.get(sentence);

  async function stream(piper, options) {
    const chunks = [];
    await piper.synthesizeStreaming(text, {
      language: "ja",
      ...options,
      onChunk: (chunk) => chunks.push(chunk),
    });
    return chunks;
  }

  it("ends every chunk with 0.2 s of silence by default, like sentence_silence", async () => {
    const bare = await stream(makePiper({ inputNames: PROSODY_INPUTS, encode }).piper, {
      sentenceSilence: 0,
    });
    for (const [options, seconds] of [
      [{}, 0.2],
      [{ sentenceSilence: 0.5 }, 0.5],
    ]) {
      const chunks = await stream(makePiper({ inputNames: PROSODY_INPUTS, encode }).piper, options);
      assert.equal(chunks.length, bare.length);
      // Python: int(sentence_silence * sample_rate) samples after each chunk.
      const silence = Math.trunc(seconds * SAMPLE_RATE);
      chunks.forEach((chunk, i) => {
        assert.equal(chunk.length, bare[i].length + silence, `chunk ${i} length`);
        assert.deepEqual(chunk.subarray(0, bare[i].length), bare[i]);
        assert.ok(chunk.subarray(bare[i].length).every((v) => v === 0));
      });
    }
  });

  it("refuses a negative or non-finite sentenceSilence", async () => {
    const { piper, runs } = makePiper({ inputNames: PROSODY_INPUTS, encode });
    for (const sentenceSilence of [-0.1, Number.NaN, Number.POSITIVE_INFINITY, "0.2"]) {
      await assert.rejects(stream(piper, { sentenceSilence }), RangeError);
    }
    assert.equal(runs.length, 0);
  });

  it("waits for the warm-up before the first run", async () => {
    const { piper, runs } = makePiper({ inputNames: PROSODY_INPUTS, encode });
    let finishWarmup;
    piper._warmupPromise = new Promise((resolve) => {
      finishWarmup = resolve;
    });
    const done = stream(piper, {});
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(runs.length, 0, "a sentence ran before the warm-up finished");
    finishWarmup();
    await done;
    assert.equal(runs.length, sentences.size);
    assert.equal(piper._warmupPromise, null);
  });

  it("refuses a speakerEmbedding that is not a Float32Array, as synthesize() does", async () => {
    const { piper, runs } = makePiper({
      inputNames: SPEAKER_INPUTS,
      inputMetadata: SPEAKER_METADATA,
      encode,
    });
    await assert.rejects(stream(piper, { speakerEmbedding: [0.5, 0.5, 0.5, 0.5] }), {
      name: "TypeError",
      message: /^piper-plus: speaker_embedding: wrong-dtype /,
    });
    assert.equal(runs.length, 0);
  });
});

describe("synthesizeSsml applies the short-text strategies per segment", () => {
  const segments = new Map([
    ["はい。", encoded(5, 100)],
    ["今日はとても良い天気ですね。", encoded(30, 200)],
  ]);
  const encode = (segment) => segments.get(segment);
  const ssml = '<speak>はい。<break time="100ms"/>今日はとても良い天気ですね。</speak>';

  it("each segment is fed and trimmed as synthesize() feeds and trims it", async () => {
    const ssmlPiper = makePiper({ inputNames: PROSODY_INPUTS, encode });
    const result = await ssmlPiper.piper.synthesizeSsml(ssml, {
      language: "ja",
      sentenceSilence: 0,
    });

    const single = makePiper({ inputNames: PROSODY_INPUTS, encode });
    const parts = [];
    let i = 0;
    for (const segment of segments.keys()) {
      parts.push(
        (await single.piper.synthesize(segment, { language: "ja", sentenceSilence: 0 })).samples
      );
      assert.deepEqual(
        feedSummary(ssmlPiper.runs[i]),
        feedSummary(single.runs[i]),
        `feeds of segment ${i}`
      );
      i++;
    }
    const breakSamples = Math.floor(0.1 * SAMPLE_RATE);
    const expected = new Float32Array(parts[0].length + breakSamples + parts[1].length);
    expected.set(parts[0], 0);
    expected.set(parts[1], parts[0].length + breakSamples);
    assert.deepEqual(result.samples, expected);
  });
});

describe("synthesizeWithVoiceCloning trims as synthesize() trims", () => {
  const speakerEmbedding = new Float32Array([0.5, 0.5, 0.5, 0.5]);
  for (const [label, ids] of [
    ["a padded short input", encoded(5, 100)],
    ["a long input (EOS-region trim)", encoded(30, 200)],
  ]) {
    it(label, async () => {
      const make = () =>
        makePiper({
          inputNames: SPEAKER_INPUTS,
          inputMetadata: SPEAKER_METADATA,
          encode: () => ids,
        }).piper;
      const cloned = await make().synthesizeWithVoiceCloning("はい。", speakerEmbedding, {
        language: "ja",
      });
      const plain = await make().synthesize("はい。", { language: "ja", speakerEmbedding });
      assert.deepEqual(cloned.samples, plain.samples);
    });
  }
});

describe("SSML silence and SSML streaming follow PiperVoice._synthesize_ssml_segments", () => {
  const segments = new Map([
    ["はい。", encoded(5, 100)],
    ["今日はとても良い天気ですね。", encoded(30, 200)],
  ]);
  const encode = (segment) => {
    assert.ok(segments.has(segment), `phonemized a text that is not a segment: ${segment}`);
    return segments.get(segment);
  };
  const ssmlWithBreak = (ms) =>
    `<speak>はい。<break time="${ms}ms"/>今日はとても良い天気ですね。</speak>`;

  async function segmentAudio() {
    const { piper } = makePiper({ inputNames: PROSODY_INPUTS, encode });
    const parts = [];
    for (const segment of segments.keys()) {
      parts.push((await piper.synthesize(segment, { language: "ja", sentenceSilence: 0 })).samples);
    }
    return parts;
  }

  // Python: round(sample_rate * silence_ms / 1000), round half to even.
  // 22050 * 10 / 1000 = 220.5 -> 220, 22050 * 30 / 1000 = 661.5 -> 662.
  for (const [ms, samples] of [
    [10, 220],
    [30, 662],
    [100, 2205],
  ]) {
    it(`a ${ms} ms break is ${samples} samples`, async () => {
      const [first, second] = await segmentAudio();
      const { piper } = makePiper({ inputNames: PROSODY_INPUTS, encode });
      const result = await piper.synthesizeSsml(ssmlWithBreak(ms), {
        language: "ja",
        sentenceSilence: 0,
      });
      assert.equal(result.samples.length, first.length + samples + second.length);
    });
  }

  it("ends the output with round(sentenceSilence * sample_rate) samples, 0.2 s by default", async () => {
    const [first, second] = await segmentAudio();
    const bare = first.length + 2205 + second.length;
    // round(0.2 * 22050) = 4410, round(0.5 * 22050) = 11025,
    // round(0.01 * 22050) = round(220.5) = 220 (half to even).
    for (const [options, silence] of [
      [{}, 4410],
      [{ sentenceSilence: 0.5 }, 11025],
      [{ sentenceSilence: 0.01 }, 220],
      [{ sentenceSilence: 0 }, 0],
    ]) {
      const { piper } = makePiper({ inputNames: PROSODY_INPUTS, encode });
      const ssml = ssmlWithBreak(100);
      for (const result of [
        await piper.synthesizeSsml(ssml, { language: "ja", ...options }),
        await piper.synthesize(ssml, { language: "ja", ...options }),
      ]) {
        assert.equal(result.samples.length, bare + silence, JSON.stringify(options));
        assert.ok(result.samples.subarray(bare).every((v) => v === 0));
      }
    }
    const { piper } = makePiper({ inputNames: PROSODY_INPUTS, encode });
    await assert.rejects(
      piper.synthesizeSsml(ssmlWithBreak(100), { sentenceSilence: -1 }),
      RangeError
    );
  });

  it("synthesizeStreaming reads an SSML text as one chunk, as synthesizeSsml reads it", async () => {
    const ssml = ssmlWithBreak(100);
    for (const options of [{}, { sentenceSilence: 0.5 }]) {
      const expected = await makePiper({ inputNames: PROSODY_INPUTS, encode }).piper.synthesizeSsml(
        ssml,
        { language: "ja", ...options }
      );
      const { piper, runs } = makePiper({ inputNames: PROSODY_INPUTS, encode });
      const chunks = [];
      await piper.synthesizeStreaming(ssml, {
        language: "ja",
        ...options,
        onChunk: (chunk) => chunks.push(chunk),
      });
      assert.equal(chunks.length, 1);
      assert.equal(runs.length, segments.size);
      assert.deepEqual(chunks[0], expected.samples);
    }
  });
});

describe("synthesizeWithVoiceCloning timing", () => {
  it("is built from the ids before padding, as synthesize() builds it", async () => {
    const ids = encoded(5, 100);
    const make = () =>
      makePiper({
        inputNames: SPEAKER_INPUTS,
        inputMetadata: SPEAKER_METADATA,
        encode: () => ids,
      }).piper;
    const speakerEmbedding = new Float32Array([0.5, 0.5, 0.5, 0.5]);
    const a = make();
    const b = make();
    for (const piper of [a, b]) {
      piper._config.phoneme_id_map = { _: [0], "^": [1], $: [2] };
    }
    const cloned = await a.synthesizeWithVoiceCloning("はい。", speakerEmbedding, {
      language: "ja",
    });
    const plain = await b.synthesize("はい。", { language: "ja", speakerEmbedding });
    assert.ok(plain.timing, "the mock model has durations");
    assert.deepEqual(cloned.timing, plain.timing);
  });
});

// Issue #1089: one inference per sentence, the first chunk after one. The
// sentences come from the shared split cases of text-splitter-contract.toml
// (TextChunker.split agrees with every case), not from this runtime's output.
const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "..", "..");
const SPLIT_CASES = JSON.parse(
  readFileSync(join(REPO_ROOT, "tests", "fixtures", "text_splitter", "contract.json"), "utf8")
).split_cases;

describe("synthesizeStreaming runs one inference per sentence (Issue #1089)", () => {
  for (const { input, expected } of SPLIT_CASES) {
    it(`${JSON.stringify(input)} -> ${expected.length} inference(s)`, async () => {
      const { piper, runs } = makePiper({
        inputNames: ["input", "input_lengths", "scales"],
        encode: () => encoded(20, 0),
      });
      const runsAtChunk = [];
      await piper.synthesizeStreaming(input, {
        language: "ja",
        sentenceSilence: 0,
        onChunk: () => runsAtChunk.push(runs.length),
      });
      assert.equal(runs.length, expected.length, "inferences");
      assert.equal(runsAtChunk.length, expected.length, "chunks");
      if (expected.length > 0) {
        assert.equal(runsAtChunk[0], 1, "inferences before the first chunk");
      }
    });
  }
});

// Issue #1422: without options.language, a sentence's phoneme ids and lid
// come from that sentence alone, as docs/spec/streaming-api-contract.toml
// [sentence_language] requires of every runtime. The texts and their ids come
// from the shared tests/fixtures/g2p/text_prosody_cases.json (made by the
// training-side Python G2P), as src/cpp/tests/test_streaming_sentence_language
// reads them. The fake phonemizer gives a case's ids only when it is asked in
// that case's language, so a sentence read in another language is visible.
const PROSODY_CASES = JSON.parse(
  readFileSync(join(REPO_ROOT, "tests", "fixtures", "g2p", "text_prosody_cases.json"), "utf8")
).cases;
const fixtureCase = (language, text) => {
  const found = PROSODY_CASES.find(
    (c) => c.config === "multilingual6" && c.language === language && c.text === text
  );
  assert.ok(found, `fixture case ${language} ${text}`);
  return found;
};

describe("synthesizeStreaming takes each sentence's language from that sentence (Issue #1422)", () => {
  const JA = fixtureCase("ja", "こんにちは。");
  const EN = fixtureCase("en", "This is a pen.");
  const LID = { ja: 0, en: 1 };

  function makeLanguagePiper() {
    const made = makePiper({
      inputNames: ["input", "input_lengths", "scales", "lid", "prosody_features"],
      encode: (text, language) => {
        const c = [JA, EN].find((x) => x.text === text.trim() && x.language === language);
        // Another language reads the sentence with other ids, so the test
        // sees which language a sentence was read in.
        const phonemeIds = c ? c.phoneme_ids : [1, 0, 99, 0, 2];
        return { phonemeIds, prosodyFeatures: phonemeIds.map(() => [0, 0, 0]) };
      },
    });
    // Detects by script as the G2P detectors do: kana is Japanese.
    made.piper._phonemizer.detectLanguage = (text) =>
      /[\u3040-\u30ff\u4e00-\u9fff]/.test(text) ? "ja" : "en";
    return made;
  }

  const containsRun = (ids, run) =>
    ids.some((_, start) => run.every((id, k) => ids[start + k] === id));

  const runOf = (feeds) => ({
    input: [...feeds.input.data].map(Number),
    lid: Number(feeds.lid.data[0]),
  });

  async function streamRuns(text, options = {}) {
    const { piper, runs } = makeLanguagePiper();
    await piper.synthesizeStreaming(text, { sentenceSilence: 0, ...options });
    return runs.map(runOf);
  }

  for (const [first, second] of [
    [JA, EN],
    [EN, JA],
  ]) {
    const text = `${first.text} ${second.text}`;
    it(`${JSON.stringify(text)}: each sentence is read as when streamed alone`, async () => {
      const streamed = await streamRuns(text);
      assert.equal(streamed.length, 2, "inferences");
      const alone = [(await streamRuns(first.text))[0], (await streamRuns(second.text))[0]];
      assert.deepEqual(streamed, alone);
      assert.deepEqual(
        streamed.map((r) => r.lid),
        [LID[first.language], LID[second.language]],
        "lid of each sentence"
      );
      // The fixture's ids reach the model (the short-text padding may
      // surround them).
      for (const [i, c] of [first, second].entries()) {
        assert.ok(containsRun(streamed[i].input, c.phoneme_ids), `fixture ids of sentence ${i}`);
      }
    });
  }

  it("a given language is the lid of every sentence", async () => {
    const streamed = await streamRuns(`${JA.text} ${EN.text}`, { language: "ja" });
    assert.deepEqual(
      streamed.map((r) => r.lid),
      [LID.ja, LID.ja]
    );
    // The English sentence is read in Japanese, as before.
    assert.deepEqual(streamed[0], (await streamRuns(JA.text, { language: "ja" }))[0]);
    assert.deepEqual(streamed[1], (await streamRuns(EN.text, { language: "ja" }))[0]);
  });
});

// Issue #1416: options.signal stops the stream at a sentence boundary, as the
// generator close (Python), the SentenceStream drop (Rust), the
// CancellationToken (C#), the ctx (Go) and piper_plus_synth_cancel (C API).
describe("synthesizeStreaming cancellation with options.signal (Issue #1416)", () => {
  const { AbortController, AbortSignal } = globalThis;
  const sentences = new Map([
    ["はい。", encoded(5, 100)],
    ["いいえ。", encoded(6, 200)],
    ["そうです。", encoded(7, 300)],
  ]);
  const text = [...sentences.keys()].join("");

  function setup(onRun) {
    const phonemized = [];
    const made = makePiper({
      inputNames: PROSODY_INPUTS,
      encode: (sentence) => {
        phonemized.push(sentence);
        return sentences.get(sentence);
      },
      onRun,
    });
    return { ...made, phonemized };
  }

  it("synthesizeStreaming stops before the next sentence when the signal aborts", async () => {
    const { piper, runs, phonemized } = setup();
    const controller = new AbortController();
    const reason = new Error("stopped by the caller");
    const chunks = [];
    await assert.rejects(
      piper.synthesizeStreaming(text, {
        language: "ja",
        signal: controller.signal,
        onChunk: (chunk) => {
          chunks.push(chunk);
          controller.abort(reason);
        },
      }),
      (error) => error === reason
    );
    assert.equal(chunks.length, 1, "chunks handed over");
    assert.equal(runs.length, 1, "inferences");
    // The second sentence was phonemized ahead (the pipeline phonemizes the
    // next sentence while the current one runs) but never inferred, and the
    // third was never phonemized.
    assert.deepEqual(phonemized, ["はい。", "いいえ。"]);
  });

  it("rejects with an AbortError when the signal has the default reason", async () => {
    const { piper, runs } = setup();
    const controller = new AbortController();
    await assert.rejects(
      piper.synthesizeStreaming(text, {
        language: "ja",
        signal: controller.signal,
        onChunk: () => controller.abort(),
      }),
      { name: "AbortError" }
    );
    assert.equal(runs.length, 1);
  });

  it("does not cut a running inference and hands nothing over after the abort", async () => {
    const controller = new AbortController();
    const { piper, runs } = setup((count) => {
      if (count === 2) {
        controller.abort();
      }
    });
    const chunks = [];
    await assert.rejects(
      piper.synthesizeStreaming(text, {
        language: "ja",
        signal: controller.signal,
        onChunk: (chunk) => chunks.push(chunk),
      }),
      { name: "AbortError" }
    );
    // The second inference ran to its end, its audio was dropped, and the
    // third sentence never ran.
    assert.equal(runs.length, 2, "inferences");
    assert.equal(chunks.length, 1, "chunks handed over");
  });

  it("an abort while the next sentence is phonemized ahead stops before its inference", async () => {
    const controller = new AbortController();
    const phonemized = [];
    const { piper, runs } = makePiper({
      inputNames: PROSODY_INPUTS,
      encode: (sentence) => {
        phonemized.push(sentence);
        // Phonemizing the second sentence runs while the first is inferred.
        if (sentence === "いいえ。") {
          controller.abort();
        }
        return sentences.get(sentence);
      },
    });
    const chunks = [];
    await assert.rejects(
      piper.synthesizeStreaming(text, {
        language: "ja",
        signal: controller.signal,
        onChunk: (chunk) => chunks.push(chunk),
      }),
      { name: "AbortError" }
    );
    assert.equal(runs.length, 1, "inferences");
    assert.equal(chunks.length, 0, "chunks handed over");
    assert.deepEqual(phonemized, ["はい。", "いいえ。"]);
  });

  it("rejects without any inference when the signal is already aborted", async () => {
    const { piper, runs, phonemized } = setup();
    const reason = new Error("aborted before the call");
    const chunks = [];
    for (const input of [text, '<speak>はい。<break time="100ms"/>いいえ。</speak>']) {
      await assert.rejects(
        piper.synthesizeStreaming(input, {
          language: "ja",
          signal: AbortSignal.abort(reason),
          onChunk: (chunk) => chunks.push(chunk),
        }),
        (error) => error === reason
      );
    }
    assert.equal(runs.length, 0, "inferences");
    assert.equal(phonemized.length, 0, "phonemized sentences");
    assert.equal(chunks.length, 0, "chunks handed over");
  });

  it("an SSML text is one chunk: an abort while it is read hands nothing over", async () => {
    const controller = new AbortController();
    const { piper, runs } = setup(() => controller.abort());
    const chunks = [];
    await assert.rejects(
      piper.synthesizeStreaming('<speak>はい。<break time="100ms"/>いいえ。</speak>', {
        language: "ja",
        signal: controller.signal,
        onChunk: (chunk) => chunks.push(chunk),
      }),
      { name: "AbortError" }
    );
    // Not cut inside the chunk: both segments ran.
    assert.equal(runs.length, 2, "inferences");
    assert.equal(chunks.length, 0, "chunks handed over");
  });

  it("a signal that never aborts changes nothing", async () => {
    const plain = setup();
    const expected = [];
    await plain.piper.synthesizeStreaming(text, {
      language: "ja",
      onChunk: (chunk) => expected.push(chunk),
    });
    const withSignal = setup();
    const chunks = [];
    await withSignal.piper.synthesizeStreaming(text, {
      language: "ja",
      signal: new AbortController().signal,
      onChunk: (chunk) => chunks.push(chunk),
    });
    assert.equal(chunks.length, sentences.size);
    assert.deepEqual(chunks, expected);
    assert.equal(withSignal.runs.length, plain.runs.length);
  });

  it("refuses a signal that is not an AbortSignal, as it refuses a bad speakerEmbedding", async () => {
    const { piper, runs } = setup();
    for (const signal of [true, "abort", {}, { aborted: "no" }]) {
      await assert.rejects(piper.synthesizeStreaming(text, { language: "ja", signal }), {
        name: "TypeError",
        message: "options.signal must be an AbortSignal",
      });
    }
    assert.equal(runs.length, 0);
  });
});
