/**
 * config.json interpretation shared by every runtime (Issues #1071, #1082):
 * the scales precedence, phoneme_type and the speaker_embedding width.
 *
 * Expected values come from the cross-runtime fixture
 * tests/fixtures/config/config_interpretation_cases.json (contract:
 * docs/spec/inference-input-contract.toml). Each rule is checked on the
 * helper in src/config-contract.js and through the production entry points:
 * PiperPlus.initialize() + synthesize / synthesizeStreaming / synthesizeSsml,
 * and the Node CLI bin/piper-cli.js.
 *
 * Run with: node --test test/js/test-config-interpretation.js
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  resolveScales,
  resolvePhonemeType,
  resolveSpeakerEmbeddingDim,
} from "../../src/config-contract.js";
import { PiperPlus } from "../../src/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PACKAGE_ROOT = resolve(__dirname, "../..");
const REPO_ROOT = resolve(PACKAGE_ROOT, "../../..");
const FIXTURE_PATH = "tests/fixtures/config/config_interpretation_cases.json";
const FIXTURE = JSON.parse(readFileSync(join(REPO_ROOT, FIXTURE_PATH), "utf8"));
const BIN = join(PACKAGE_ROOT, "bin/piper-cli.js");
const MOCK_ORT_HOOKS = join(PACKAGE_ROOT, "test/helpers/mock-ort-node-hooks.mjs");
const ONNX_FIXTURES = join(PACKAGE_ROOT, "test/fixtures/onnx-inputs");

const SCALES = FIXTURE.scales;
const PHONEME_TYPE = FIXTURE.phoneme_type;
const SPEAKER_DIM = FIXTURE.speaker_embedding_dim;

// 20 phoneme ids: above MIN_PHONEME_IDS (15), so the Strategy B scale
// attenuation of short inputs does not touch the scales under test.
const LONG_IDS = [1, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 4, 0, 5, 0, 6, 0, 7, 2];

/** A deep copy of JSON data. */
function cloneJson(value) {
  return JSON.parse(JSON.stringify(value));
}

/** Compare as float32, as the fixture asks (tolerance 1e-6). */
function assertScales(actual, expected, label) {
  const want = [expected.noise_scale, expected.length_scale, expected.noise_w];
  assert.equal(actual.length, 3, `${label}: scales length`);
  for (let i = 0; i < 3; i++) {
    assert.ok(
      Math.abs(Math.fround(actual[i]) - Math.fround(want[i])) <= 1e-6,
      `${label}: scales[${i}] = ${actual[i]}, expected ${want[i]} (got ${JSON.stringify(Array.from(actual))})`
    );
  }
}

/** fixture `explicit` ({noise_scale,...}) -> the JS option names. */
function explicitOptions(explicit) {
  const options = {};
  if ("noise_scale" in explicit) {
    options.noiseScale = explicit.noise_scale;
  }
  if ("length_scale" in explicit) {
    options.lengthScale = explicit.length_scale;
  }
  if ("noise_w" in explicit) {
    options.noiseW = explicit.noise_w;
  }
  return options;
}

function baseConfig(extra = {}) {
  return {
    audio: { sample_rate: 22050 },
    language_id_map: { en: 0 },
    phoneme_id_map: { _: [0], "^": [1], $: [2], a: [4] },
    ...extra,
  };
}

/** The fixture case's config_inference as config.json (null = no key). */
function configWithInference(configInference, extra = {}) {
  const config = baseConfig(extra);
  if (configInference !== null) {
    config.inference = cloneJson(configInference);
  }
  return config;
}

/** speaker_embedding input metadata for a fixture graph_dim. */
function speakerInputs(graphDim, dynamicForm = "embedding_dim") {
  if (graphDim === null) {
    return [];
  }
  const dim = graphDim === "dynamic" ? dynamicForm : graphDim;
  return [
    { name: "speaker_embedding", isTensor: true, type: "float32", shape: ["batch", dim] },
    { name: "speaker_embedding_mask", isTensor: true, type: "int64", shape: ["batch", 1] },
  ];
}

class MockTensor {
  constructor(type, data, dims) {
    Object.assign(this, { type, data, dims });
  }
}

/**
 * PiperPlus.initialize() with a mocked fetch (the config) and a mocked ORT
 * session that records every feed. Phonemization is the real JS G2P; the
 * tests that need a fixed id count replace `_textToPhonemeIds`.
 */
async function initializePiper(config, extraInputs = []) {
  const runs = [];
  const inputMetadata = [
    { name: "input", isTensor: true, type: "int64", shape: ["batch", "phonemes"] },
    { name: "input_lengths", isTensor: true, type: "int64", shape: ["batch"] },
    { name: "scales", isTensor: true, type: "float32", shape: [3] },
    { name: "lid", isTensor: true, type: "int64", shape: ["batch"] },
    ...extraInputs,
  ];
  const session = {
    inputNames: inputMetadata.map((m) => m.name),
    inputMetadata,
    outputNames: ["output"],
    run: async (feeds) => {
      runs.push(feeds);
      return { output: { data: new Float32Array(2048).fill(0.1), dims: [1, 1, 2048] } };
    },
    release: () => {},
  };
  const savedFetch = globalThis.fetch;
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    json: async () => cloneJson(config),
  });
  try {
    const piper = await PiperPlus.initialize({
      model: "https://models.test/model.onnx",
      ort: { Tensor: MockTensor, InferenceSession: { create: async () => session } },
      // An openjtalk config loads the Rust WASM G2P (Japanese).
      wasmLoader: recordingWasmLoader().wasmLoader,
      showModelNotice: false,
    });
    piper._textToPhonemeIds = async () => ({ phonemeIds: [...LONG_IDS], prosodyFeatures: null });
    return { piper, runs };
  } finally {
    globalThis.fetch = savedFetch;
  }
}

// ---------------------------------------------------------------------------
// The fixture itself
// ---------------------------------------------------------------------------

describe(`fixture ${FIXTURE_PATH}`, () => {
  it("has the fallback 0.4 / 1.0 / 0.5 the runtime uses", async () => {
    const { DEFAULT_NOISE_SCALE, DEFAULT_LENGTH_SCALE, DEFAULT_NOISE_W } =
      await import("../../src/config-contract.js");
    assert.deepEqual(SCALES.fallback, {
      noise_scale: DEFAULT_NOISE_SCALE,
      length_scale: DEFAULT_LENGTH_SCALE,
      noise_w: DEFAULT_NOISE_W,
    });
    assert.ok(SCALES.cases.length > 0);
    assert.ok(PHONEME_TYPE.cases.length > 0);
    assert.ok(SPEAKER_DIM.cases.length > 0);
  });
});

// ---------------------------------------------------------------------------
// scales (#1071)
// ---------------------------------------------------------------------------

describe("scales: resolveScales()", () => {
  for (const c of SCALES.cases) {
    it(c.name, () => {
      const config = configWithInference(c.config_inference);
      const r = resolveScales(config, explicitOptions(c.explicit));
      assertScales([r.noiseScale, r.lengthScale, r.noiseW], c.expected, c.name);
    });
  }
});

describe("scales: PiperPlus.synthesize() feeds the resolved scales", () => {
  for (const c of SCALES.cases) {
    it(c.name, async () => {
      const { piper, runs } = await initializePiper(configWithInference(c.config_inference));
      try {
        await piper.synthesize("hello world", { language: "en", ...explicitOptions(c.explicit) });
        assert.equal(runs.length, 1);
        assertScales(runs[0].scales.data, c.expected, c.name);
      } finally {
        piper.dispose();
      }
    });
  }
});

describe("scales: streaming and SSML entry points", () => {
  for (const name of ["legacy_noise_scale_w_key", "explicit_equal_to_fallback_still_wins"]) {
    const c = SCALES.cases.find((x) => x.name === name);
    it(`synthesizeStreaming: ${name}`, async () => {
      const { piper, runs } = await initializePiper(configWithInference(c.config_inference));
      try {
        await piper.synthesizeStreaming("hello world.", {
          language: "en",
          ...explicitOptions(c.explicit),
          onChunk: () => {},
        });
        assert.ok(runs.length >= 1);
        for (const feeds of runs) {
          assertScales(feeds.scales.data, c.expected, name);
        }
      } finally {
        piper.dispose();
      }
    });
    it(`synthesizeSsml: ${name}`, async () => {
      const { piper, runs } = await initializePiper(configWithInference(c.config_inference));
      try {
        await piper.synthesizeSsml("<speak>hello world</speak>", {
          language: "en",
          ...explicitOptions(c.explicit),
        });
        assert.equal(runs.length, 1);
        assertScales(runs[0].scales.data, c.expected, name);
      } finally {
        piper.dispose();
      }
    });
  }
});

// ---------------------------------------------------------------------------
// phoneme_type (#1082)
// ---------------------------------------------------------------------------

function configWithPhonemeType(c) {
  return c.present ? baseConfig({ phoneme_type: c.value }) : baseConfig();
}

describe("phoneme_type: resolvePhonemeType()", () => {
  for (const c of PHONEME_TYPE.cases) {
    it(c.name, () => {
      const config = configWithPhonemeType(c);
      if (c.expected_error) {
        assert.throws(
          () => resolvePhonemeType(config),
          (e) =>
            e.message.startsWith(PHONEME_TYPE.error_prefix) && e.message.includes(c.expected_error)
        );
      } else {
        assert.equal(resolvePhonemeType(config), c.expected_kind);
      }
    });
  }
  it("rejects a non-string value", () => {
    assert.throws(() => resolvePhonemeType({ phoneme_type: null }), /unsupported-phoneme-type/);
    assert.throws(() => resolvePhonemeType({ phoneme_type: 1 }), /unsupported-phoneme-type/);
  });
});

describe("phoneme_type: PiperPlus.initialize() checks it when the voice is loaded", () => {
  for (const c of PHONEME_TYPE.cases) {
    it(c.name, async () => {
      const config = configWithPhonemeType(c);
      if (c.expected_error) {
        await assert.rejects(
          initializePiper(config),
          (e) =>
            e.message.startsWith(PHONEME_TYPE.error_prefix) && e.message.includes(c.expected_error)
        );
      } else {
        const { piper } = await initializePiper(config);
        try {
          assert.equal(piper.phonemeType, c.expected_kind);
        } finally {
          piper.dispose();
        }
      }
    });
  }
});

// ---------------------------------------------------------------------------
// phoneme_type "openjtalk": the Japanese phonemizer alone (#1082)
// ---------------------------------------------------------------------------

/**
 * A stand-in for the Rust WASM WasmPhonemizer that records what reaches it.
 * Like the multilingual WASM build it detects the language of a text from
 * its script, so the test shows that PiperPlus, not the detector, sends an
 * openjtalk model's text to Japanese.
 */
function recordingWasmLoader() {
  const record = { configs: [], calls: [] };
  class WasmPhonemizer {
    constructor(configJson) {
      this.config = JSON.parse(configJson);
      record.configs.push(this.config);
    }
    phonemize(text, language) {
      record.calls.push({ text, language });
      return {
        phonemeIds: Int32Array.from(LONG_IDS),
        prosodyFeatures: new Int32Array(LONG_IDS.length * 3),
        droppedSymbols: [],
        free() {},
      };
    }
    detectLanguage(text) {
      if (/[\u3040-\u30ff]/.test(text)) {
        return "ja";
      }
      return /[\u4e00-\u9fff]/.test(text) ? "zh" : "en";
    }
    getSupportedLanguages() {
      // As src/rust/piper-wasm: ["ja"] for openjtalk, else language_id_map.
      return this.config.phoneme_type === "openjtalk"
        ? ["ja"]
        : Object.keys(this.config.language_id_map ?? {});
    }
    free() {}
  }
  return { record, wasmLoader: async () => ({ WasmPhonemizer }) };
}

/** PiperPlus.initialize() with the real G2P routing and a recording WASM. */
async function initializeWithG2p(config, options = {}) {
  const runs = [];
  const recording = recordingWasmLoader();
  const record = recording.record;
  const wasmLoader = options.wasmLoader ?? recording.wasmLoader;
  const session = {
    inputNames: ["input", "input_lengths", "scales"],
    inputMetadata: [
      { name: "input", isTensor: true, type: "int64", shape: ["batch", "phonemes"] },
      { name: "input_lengths", isTensor: true, type: "int64", shape: ["batch"] },
      { name: "scales", isTensor: true, type: "float32", shape: [3] },
    ],
    outputNames: ["output"],
    run: async (feeds) => {
      runs.push(feeds);
      return { output: { data: new Float32Array(2048).fill(0.1), dims: [1, 1, 2048] } };
    },
    release: () => {},
  };
  const savedFetch = globalThis.fetch;
  globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => cloneJson(config) });
  try {
    const piper = await PiperPlus.initialize({
      model: "https://models.test/model.onnx",
      ort: { Tensor: MockTensor, InferenceSession: { create: async () => session } },
      wasmLoader,
      showModelNotice: false,
    });
    return { piper, runs, record };
  } finally {
    globalThis.fetch = savedFetch;
  }
}

/**
 * config.json of a single-language openjtalk model (the fixture's
 * "openjtalk" case). piper_train.preprocess writes no language_id_map for it.
 */
function openjtalkConfig() {
  const c = PHONEME_TYPE.cases.find((x) => x.name === "openjtalk");
  assert.equal(c.expected_kind, "openjtalk");
  return {
    audio: { sample_rate: 22050 },
    num_speakers: 1,
    num_languages: 1,
    phoneme_type: c.value,
    phoneme_id_map: { _: [0], "^": [1], $: [2], "?": [3], a: [4] },
  };
}

// The Python runtime (PiperVoice._text_phonemize_one_factory) reads every
// text of an openjtalk model with phonemize_japanese, whatever its script
// and whatever language the caller names; only multilingual / bilingual go
// through MultilingualPhonemizer.
const MIXED_TEXTS = ["hello world", "你好", "今日はgood day", "AIとロボット", "123"];

describe("phoneme_type openjtalk: every text goes to the Japanese phonemizer", () => {
  it("initialize() loads the Rust WASM G2P with the openjtalk config and no JS G2P", async () => {
    const { piper, record } = await initializeWithG2p(openjtalkConfig());
    try {
      assert.equal(piper.phonemeType, "openjtalk");
      assert.equal(record.configs.length, 1);
      assert.equal(record.configs[0].phoneme_type, "openjtalk");
      assert.deepEqual(piper._phonemizer.supportedLanguages, ["ja"]);
    } finally {
      piper.dispose();
    }
  });

  for (const language of [undefined, "en", "zh", "ja"]) {
    it(`synthesize() with language ${language ?? "(none)"}`, async () => {
      const { piper, runs, record } = await initializeWithG2p(openjtalkConfig());
      try {
        for (const text of MIXED_TEXTS) {
          await piper.synthesize(text, language === undefined ? {} : { language });
        }
        assert.deepEqual(
          record.calls,
          MIXED_TEXTS.map((text) => ({ text, language: "ja" }))
        );
        // The ids the Japanese phonemizer returned are what the model gets.
        assert.equal(runs.length, MIXED_TEXTS.length);
        for (const feeds of runs) {
          assert.deepEqual(Array.from(feeds.input.data, Number), LONG_IDS);
        }
      } finally {
        piper.dispose();
      }
    });
  }

  it("synthesizeStreaming() and synthesizeSsml() too", async () => {
    const { piper, record } = await initializeWithG2p(openjtalkConfig());
    try {
      await piper.synthesizeStreaming("hello world. 你好。", { language: "en", onChunk: () => {} });
      await piper.synthesizeSsml("<speak>good day</speak>", { language: "en" });
      assert.ok(record.calls.length >= 2);
      for (const call of record.calls) {
        assert.equal(call.language, "ja", JSON.stringify(call));
      }
    } finally {
      piper.dispose();
    }
  });

  it("fails the load when the Rust WASM G2P cannot be loaded", async () => {
    // There is no other phonemizer to read the text with: no JS fallback.
    await assert.rejects(
      initializeWithG2p(openjtalkConfig(), {
        wasmLoader: async () => {
          throw new Error("no wasm here");
        },
      }),
      /Rust WASM G2P failed to load/
    );
  });

  it("a multilingual config still routes by language", async () => {
    const config = {
      ...openjtalkConfig(),
      phoneme_type: "multilingual",
      num_languages: 2,
      language_id_map: { ja: 0, zh: 1 },
    };
    const { piper, record } = await initializeWithG2p(config);
    try {
      await piper.synthesize("你好", { language: "zh" });
      assert.deepEqual(record.calls, [{ text: "你好", language: "zh" }]);
    } finally {
      piper.dispose();
    }
  });
});

// ---------------------------------------------------------------------------
// speaker_embedding width (#1082)
// ---------------------------------------------------------------------------

function configWithSpeakerDim(c) {
  return c.config_dim === null ? baseConfig() : baseConfig({ speaker_embedding_dim: c.config_dim });
}

describe("speaker_embedding width: resolveSpeakerEmbeddingDim()", () => {
  for (const c of SPEAKER_DIM.cases) {
    const forms = c.graph_dim === "dynamic" ? ["embedding_dim", -1, 0] : [c.graph_dim];
    for (const graphDim of forms) {
      it(`${c.name} (graph ${JSON.stringify(graphDim)})`, () => {
        const config = configWithSpeakerDim(c);
        const resolve = () =>
          resolveSpeakerEmbeddingDim(graphDim, config, { hasInput: c.graph_dim !== null });
        if (c.expected_error) {
          assert.throws(
            resolve,
            (e) =>
              e.message.startsWith(SPEAKER_DIM.error_prefix) && e.message.includes(c.expected_error)
          );
        } else {
          assert.equal(resolve(), c.expected);
        }
      });
    }
  }
});

describe("speaker_embedding width: PiperPlus.initialize() resolves it at load", () => {
  for (const c of SPEAKER_DIM.cases) {
    it(c.name, async () => {
      const config = configWithSpeakerDim(c);
      const inputs = speakerInputs(c.graph_dim);
      if (c.expected_error) {
        await assert.rejects(
          initializePiper(config, inputs),
          (e) =>
            e.message.startsWith(SPEAKER_DIM.error_prefix) && e.message.includes(c.expected_error)
        );
        return;
      }
      const { piper, runs } = await initializePiper(config, inputs);
      try {
        // The zero embedding of mask=0 has the resolved width.
        await piper.synthesize("hello world", { language: "en" });
        if (c.expected === null) {
          assert.equal(runs[0].speaker_embedding, undefined);
          await assert.rejects(
            piper.synthesize("hello world", {
              language: "en",
              speakerEmbedding: new Float32Array(192).fill(0.1),
            }),
            /speaker_embedding/
          );
          return;
        }
        assert.deepEqual(runs[0].speaker_embedding.dims, [1, c.expected]);
        assert.equal(runs[0].speaker_embedding.data.length, c.expected);
        assert.deepEqual(Array.from(runs[0].speaker_embedding_mask.data), [0n]);
        // A caller embedding of that width is fed with mask=1 ...
        const emb = new Float32Array(c.expected).fill(0.1);
        await piper.synthesize("hello world", { language: "en", speakerEmbedding: emb });
        assert.strictEqual(runs[1].speaker_embedding.data, emb);
        assert.deepEqual(Array.from(runs[1].speaker_embedding_mask.data), [1n]);
        // ... and any other width is refused with wrong-dim.
        await assert.rejects(
          piper.synthesize("hello world", {
            language: "en",
            speakerEmbedding: new Float32Array(c.expected + 1).fill(0.1),
          }),
          (e) => e.message.startsWith(SPEAKER_DIM.error_prefix) && e.message.includes("wrong-dim")
        );
      } finally {
        piper.dispose();
      }
    });
  }
});

// ---------------------------------------------------------------------------
// The Node CLI (bin/piper-cli.js)
// ---------------------------------------------------------------------------

/**
 * Run the CLI on one JSONL line. `mockOrt` swaps onnxruntime-node for
 * test/helpers/mock-ort-node.mjs and returns the feeds of each run.
 */
function runCli({ config, flags = [], model, mockOrt = true, inputs }) {
  const dir = mkdtempSync(join(tmpdir(), "piper-cli-config-"));
  const configPath = join(dir, "config.json");
  const feedsPath = join(dir, "feeds.jsonl");
  writeFileSync(configPath, JSON.stringify(config));
  const modelPath = model ?? join(dir, "model.onnx");
  if (!model) {
    writeFileSync(modelPath, "mock");
  }
  const nodeArgs = mockOrt ? ["--import", MOCK_ORT_HOOKS] : [];
  const env = { ...process.env, PIPER_PLUS_TEST_ORT_FEEDS: feedsPath };
  if (inputs) {
    env.PIPER_PLUS_TEST_ORT_INPUTS = JSON.stringify(inputs);
  }
  const out = spawnSync(
    process.execPath,
    [
      ...nodeArgs,
      BIN,
      "--model",
      modelPath,
      "--config",
      configPath,
      "--json-input",
      "--output-file",
      join(dir, "out.wav"),
      ...flags,
    ],
    { input: `${JSON.stringify({ phoneme_ids: LONG_IDS })}\n`, env, timeout: 60_000 }
  );
  const feeds = existsSync(feedsPath)
    ? readFileSync(feedsPath, "utf8")
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((l) => JSON.parse(l))
    : [];
  return { status: out.status, stderr: out.stderr.toString(), feeds };
}

function cliFlags(explicit) {
  const flags = [];
  if ("noise_scale" in explicit) {
    flags.push("--noise-scale", String(explicit.noise_scale));
  }
  if ("length_scale" in explicit) {
    flags.push("--length-scale", String(explicit.length_scale));
  }
  if ("noise_w" in explicit) {
    flags.push("--noise-w", String(explicit.noise_w));
  }
  return flags;
}

describe("CLI bin/piper-cli.js: scales", () => {
  for (const c of SCALES.cases) {
    it(c.name, () => {
      const r = runCli({
        config: configWithInference(c.config_inference),
        flags: cliFlags(c.explicit),
      });
      assert.equal(r.status, 0, r.stderr);
      assert.equal(r.feeds.length, 1, r.stderr);
      assertScales(r.feeds[0].scales, c.expected, c.name);
    });
  }
});

describe("CLI bin/piper-cli.js: phoneme_type", () => {
  for (const c of PHONEME_TYPE.cases) {
    it(c.name, () => {
      const r = runCli({ config: configWithPhonemeType(c) });
      if (c.expected_error) {
        assert.notEqual(r.status, 0);
        assert.match(r.stderr, new RegExp(`${PHONEME_TYPE.error_prefix}${c.expected_error}`));
        assert.equal(r.feeds.length, 0);
      } else {
        assert.equal(r.status, 0, r.stderr);
      }
    });
  }
});

describe("CLI bin/piper-cli.js: speaker_embedding width", () => {
  for (const c of SPEAKER_DIM.cases) {
    it(c.name, () => {
      const inputs = [
        { name: "input", type: "int64", shape: ["batch", "phonemes"] },
        { name: "input_lengths", type: "int64", shape: ["batch"] },
        { name: "scales", type: "float32", shape: [3] },
        ...speakerInputs(c.graph_dim),
      ];
      const r = runCli({ config: configWithSpeakerDim(c), inputs });
      if (c.expected_error) {
        assert.notEqual(r.status, 0);
        assert.match(r.stderr, new RegExp(`${SPEAKER_DIM.error_prefix}${c.expected_error}`));
        assert.equal(r.feeds.length, 0);
        return;
      }
      assert.equal(r.status, 0, r.stderr);
      assert.deepEqual(
        r.feeds[0].speakerEmbeddingDims,
        c.expected === null ? null : [1, c.expected]
      );
      assert.deepEqual(r.feeds[0].speakerEmbeddingMask, c.expected === null ? null : [0]);
    });
  }

  // Real onnxruntime-node on the diagnostic graphs of test/fixtures/onnx-inputs.
  for (const [file, configDim, expected] of [
    ["speaker-192-mask2.onnx", null, "ok"],
    ["speaker-320-mask1.onnx", null, "ok"],
    ["speaker-dynamic-mask2.onnx", 192, "ok"],
    ["speaker-dynamic-mask2.onnx", null, "dim-unknown"],
    ["speaker-192-mask2.onnx", 256, "config-dim-mismatch"],
  ]) {
    it(`real ORT: ${file} config_dim=${configDim}`, () => {
      const config = { audio: { sample_rate: 22050 }, num_languages: 1 };
      if (configDim !== null) {
        config.speaker_embedding_dim = configDim;
      }
      const r = runCli({ config, model: join(ONNX_FIXTURES, file), mockOrt: false });
      if (expected === "ok") {
        assert.equal(r.status, 0, r.stderr);
      } else {
        assert.notEqual(r.status, 0);
        assert.match(r.stderr, new RegExp(`${SPEAKER_DIM.error_prefix}${expected}`));
      }
    });
  }
});
