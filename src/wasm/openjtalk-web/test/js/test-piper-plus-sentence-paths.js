/**
 * The per-sentence paths of PiperPlus read a sentence the way synthesize()
 * reads it.
 *
 * - synthesizeStreaming: each sentence gets the short-text handling of
 *   docs/spec/short-text-contract.toml (Strategy B scales, Strategy A
 *   padding and its post-trim, the Issue #499 EOS-region trim), as the
 *   Python runtime does (`PiperVoice.synthesize_stream_raw` runs every
 *   sentence through `synthesize_ids_to_raw`). Before, it ran the bare ids.
 * - synthesizeSsml (and synthesize() of an SSML text): every text segment
 *   gets `options.speakerEmbedding`. Before, the segments ran without it, so
 *   a zero-shot model read them in its default voice (or failed when its
 *   speaker_embedding dimension is dynamic).
 */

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
function makePiper({ inputNames, inputMetadata = [], encode }) {
  const runs = [];
  const piper = new PiperPlus();
  piper._ort = { Tensor: FakeTensor };
  piper._config = {
    audio: { sample_rate: 22050, hop_size: HOP },
    language_id_map: { ja: 0, en: 1 },
    inference: { noise_scale: 0.667, length_scale: 1, noise_w: 0.8 },
  };
  piper._session = {
    inputNames,
    inputMetadata,
    run: async (feeds) => {
      runs.push(feeds);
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
      onChunk: (chunk) => chunks.push(chunk),
    });
    assert.equal(chunks.length, sentences.size);

    const single = makePiper({ inputNames, encode });
    let i = 0;
    for (const sentence of sentences.keys()) {
      const result = await single.piper.synthesize(sentence, { language: "ja" });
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

  it("a model with a dynamic dimension accepts the embedding", async () => {
    const { piper, runs } = makePiper({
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
    const speakerEmbedding = new Float32Array([0.1, 0.2, 0.3]);
    await piper.synthesizeSsml(ssml, { speakerEmbedding });
    assert.equal(runs.length, 2);
    for (const feeds of runs) {
      assert.deepEqual(feeds.speaker_embedding.dims, [1, 3]);
    }
  });
});
