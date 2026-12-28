/**
 * The `prosody_features` feed of PiperPlus (docs/spec/inference-input-contract.toml
 * [prosody_features]).
 *
 * The rule is that of the Python runtime (`PiperVoice`): a model that
 * declares the `prosody_features` input always gets it, int64 [1, T, 3],
 * holding the A1/A2/A3 rows the G2P gave each phoneme id, and zeros when the
 * G2P gave none. A model without the input never gets it. Before this, the
 * WASM runtime left the input out when the G2P gave no rows (the session
 * then fails on a missing input), dropped the rows of models whose
 * config.json has no `prosody_id_map`, and `synthesizeStreaming` never fed
 * the rows at all.
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { PiperPlus } from "../../src/index.js";

const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "..", "..");
const MODEL = join(REPO_ROOT, "test", "models", "multilingual-test-medium.onnx");
const MODEL_CONFIG = `${MODEL}.json`;
// Phoneme ids with one [a1, a2, a3] row each (the array-form line), shared
// with the JSONL tests (docs/spec/inference-input-contract.toml).
const CLI_JSONL = join(
  REPO_ROOT,
  "tests",
  "fixtures",
  "audio-corpus",
  "parity",
  "prosody_phoneme_ids.jsonl"
);

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const BASE_INPUTS = ["input", "input_lengths", "scales", "lid"];

/**
 * A PiperPlus wired as `_init()` wires it, with a session that records the
 * feeds of every run.
 */
function makePiper({ inputNames, config = {}, encode }) {
  const runs = [];
  const piper = new PiperPlus();
  piper._ort = { Tensor: FakeTensor };
  piper._config = {
    audio: { sample_rate: 22050 },
    language_id_map: { ja: 0, en: 1 },
    ...config,
  };
  piper._session = {
    inputNames,
    inputMetadata: inputNames.map((name) => ({ name, isTensor: true })),
    run: async (feeds) => {
      runs.push(feeds);
      return { output: { data: new Float32Array(256), dims: [1, 1, 256] } };
    },
  };
  piper._phonemizer = {
    detectLanguage: () => "ja",
    encode,
    dispose: () => {},
  };
  piper._initialized = true;
  return { piper, runs };
}

/** Phoneme ids with BOS and EOS, and one distinct prosody row per id. */
function encoded(length, seed) {
  const phonemeIds = new Array(length).fill(7);
  phonemeIds[0] = 1;
  phonemeIds[length - 1] = 2;
  const prosodyFeatures = phonemeIds.map((_, i) =>
    i === 0 || i === length - 1 ? [0, 0, 0] : [seed + i, -(seed + i), i % 5]
  );
  return { phonemeIds, prosodyFeatures };
}

function feedRows(tensor) {
  const rows = [];
  for (let i = 0; i < tensor.data.length; i += 3) {
    rows.push([Number(tensor.data[i]), Number(tensor.data[i + 1]), Number(tensor.data[i + 2])]);
  }
  return rows;
}

const SCALES = { noiseScale: 0.667, lengthScale: 1, noiseW: 0.8, language: "ja" };
const WITH_PROSODY = [...BASE_INPUTS, "prosody_features"];

describe("PiperPlus prosody_features feed (_infer)", () => {
  it("feeds zeros when the model declares the input and there are no rows", async () => {
    const { piper, runs } = makePiper({ inputNames: WITH_PROSODY });
    await piper._infer([1, 0, 7, 0, 2], null, SCALES);
    const tensor = runs[0].prosody_features;
    assert.ok(tensor, "prosody_features must be fed");
    assert.equal(tensor.type, "int64");
    assert.deepEqual(tensor.dims, [1, 5, 3]);
    assert.ok(tensor.data instanceof BigInt64Array);
    assert.deepEqual([...tensor.data], new Array(15).fill(0n));
  });

  it("feeds the rows without a prosody_id_map in config.json", async () => {
    const { piper, runs } = makePiper({ inputNames: WITH_PROSODY });
    const { phonemeIds, prosodyFeatures } = encoded(5, 3);
    await piper._infer(phonemeIds, prosodyFeatures, SCALES);
    assert.deepEqual(runs[0].prosody_features.dims, [1, 5, 3]);
    assert.deepEqual(feedRows(runs[0].prosody_features), prosodyFeatures);
  });

  it("does not feed the input to a model without it", async () => {
    const { piper, runs } = makePiper({ inputNames: BASE_INPUTS });
    const { phonemeIds, prosodyFeatures } = encoded(5, 3);
    await piper._infer(phonemeIds, prosodyFeatures, SCALES);
    assert.equal(runs[0].prosody_features, undefined);
    await piper._infer(phonemeIds, null, SCALES);
    assert.equal(runs[1].prosody_features, undefined);
  });

  it("refuses rows that do not match the phoneme ids", async () => {
    const { piper, runs } = makePiper({ inputNames: WITH_PROSODY });
    await assert.rejects(
      piper._infer([1, 0, 7, 0, 2], [[0, 0, 0]], SCALES),
      /prosody_features: wrong-shape-time-dim/
    );
    assert.equal(runs.length, 0);
  });

  it("warms a model with the input up with zero rows", async () => {
    const { piper, runs } = makePiper({ inputNames: WITH_PROSODY });
    await piper._runWarmup(1);
    assert.equal(runs.length, 1);
    const length = runs[0].input.dims[1];
    assert.deepEqual(runs[0].prosody_features.dims, [1, length, 3]);
    assert.ok([...runs[0].prosody_features.data].every((v) => v === 0n));
  });
});

describe("PiperPlus prosody_features from text", () => {
  it("synthesize feeds the G2P rows", async () => {
    // 45 ids: long enough to skip the short-text padding.
    const result = encoded(45, 10);
    const { piper, runs } = makePiper({ inputNames: WITH_PROSODY, encode: () => result });
    await piper.synthesize("こんにちは", { language: "ja" });
    assert.equal(runs.length, 1);
    assert.deepEqual(feedRows(runs[0].prosody_features), result.prosodyFeatures);
  });

  it("synthesize feeds zeros when the G2P gives no rows", async () => {
    const { phonemeIds } = encoded(45, 10);
    const { piper, runs } = makePiper({
      inputNames: WITH_PROSODY,
      encode: () => ({ phonemeIds, prosodyFeatures: null }),
    });
    await piper.synthesize("hello world", { language: "en" });
    assert.deepEqual(runs[0].prosody_features.dims, [1, 45, 3]);
    assert.ok([...runs[0].prosody_features.data].every((v) => v === 0n));
  });

  it("synthesizeStreaming feeds the G2P rows of each sentence", async () => {
    const bySentence = new Map([
      // At least MIN_PHONEME_IDS ids each, so no short-text padding.
      ["今日は晴れです。", encoded(20, 100)],
      ["明日は雨です。", encoded(16, 200)],
    ]);
    const { piper, runs } = makePiper({
      inputNames: WITH_PROSODY,
      encode: (text) => bySentence.get(text),
    });
    const chunks = [];
    await piper.synthesizeStreaming("今日は晴れです。明日は雨です。", {
      language: "ja",
      onChunk: (chunk) => chunks.push(chunk),
    });
    assert.equal(chunks.length, 2);
    assert.equal(runs.length, 2);
    const expected = [...bySentence.values()];
    for (let i = 0; i < 2; i++) {
      assert.deepEqual([...runs[i].input.data].map(Number), expected[i].phonemeIds);
      assert.deepEqual(feedRows(runs[i].prosody_features), expected[i].prosodyFeatures);
    }
  });

  it("synthesizeStreaming feeds zeros when the G2P gives no rows", async () => {
    const { phonemeIds } = encoded(20, 0);
    const { piper, runs } = makePiper({
      inputNames: WITH_PROSODY,
      encode: () => ({ phonemeIds, prosodyFeatures: null }),
    });
    await piper.synthesizeStreaming("Hello there.", { language: "en" });
    assert.deepEqual(runs[0].prosody_features.dims, [1, 20, 3]);
    assert.ok([...runs[0].prosody_features.data].every((v) => v === 0n));
  });
});

describe("PiperPlus prosody_features with the multilingual test model (ORT Web)", () => {
  it("synthesizeStreaming runs and the G2P rows reach the model", async (t) => {
    if (!existsSync(MODEL) || !existsSync(MODEL_CONFIG)) {
      t.skip(`model not found: ${MODEL}`);
      return;
    }
    let ort;
    try {
      ort = await import("onnxruntime-web");
    } catch {
      t.skip("onnxruntime-web is not installed");
      return;
    }
    ort.env.wasm.numThreads = 1;
    const line = readFileSync(CLI_JSONL, "utf8")
      .split("\n")
      .map((l) => JSON.parse(l || "null"))
      .find((entry) => entry && Array.isArray(entry.prosody_features?.[0]));
    const rows = line.prosody_features;
    assert.ok(
      rows.some((row) => row.some((v) => v !== 0)),
      "the fixture has non-zero rows"
    );

    const session = await ort.InferenceSession.create(readFileSync(MODEL), {
      executionProviders: ["wasm"],
    });
    try {
      assert.ok(session.inputNames.includes("prosody_features"));
      const config = JSON.parse(readFileSync(MODEL_CONFIG, "utf8"));
      const piper = new PiperPlus();
      piper._ort = ort;
      piper._config = config;
      piper._session = session;
      piper._initialized = true;
      let prosody = rows;
      piper._phonemizer = {
        detectLanguage: () => "ja",
        encode: () => ({ phonemeIds: line.phoneme_ids, prosodyFeatures: prosody }),
        dispose: () => {},
      };
      const scales = { language: "ja", noiseScale: 0, noiseW: 0, lengthScale: 1 };
      const stream = async () => {
        const chunks = [];
        await piper.synthesizeStreaming("テスト。", {
          ...scales,
          sentenceSilence: 0,
          onChunk: (chunk) => chunks.push(chunk),
        });
        assert.equal(chunks.length, 1);
        return chunks[0];
      };

      const withRows = await stream();
      prosody = null;
      const withoutRows = await stream();
      prosody = rows;
      const direct = await piper.synthesize("テスト。", { ...scales, sentenceSilence: 0 });

      assert.ok(withRows.length > 0);
      assert.deepEqual(
        withRows,
        direct.samples,
        "streaming must read the sentence as synthesize()"
      );
      assert.notDeepEqual(
        withRows,
        withoutRows,
        "prosody did not reach the model: audio equals the no-prosody run"
      );
    } finally {
      await session.release();
    }
  });
});
