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
import { RustWasmAdapter } from "../../src/phonemizer/rust-wasm-adapter.js";
import { JsG2pAdapter } from "../../src/phonemizer/js-g2p-adapter.js";
import { defaultPhonemizerLanguages, phonemizerLanguage } from "../../src/language-code.js";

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
const DEFAULT_LANGUAGES = FIXTURE.default_languages;

// 20 phoneme ids: above MIN_PHONEME_IDS (15), so the Strategy B scale
// attenuation of short inputs does not touch the scales under test.
const LONG_IDS = [1, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 4, 0, 5, 0, 6, 0, 7, 2];
// The same length in the openjtalk layout: BOS, id..., EOS with no PAD (0).
const OPENJTALK_IDS = [1, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 2];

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
      // The two warmup runs would be counted as synthesis runs.
      warmup: false,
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

/**
 * config.json of a phoneme_type case: phoneme_type (when present) and the
 * case's optional `config` keys (num_languages, language_id_map, ...).
 */
function configWithPhonemeType(c) {
  const extra = c.config ? cloneJson(c.config) : {};
  return c.present ? baseConfig({ ...extra, phoneme_type: c.value }) : baseConfig(extra);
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
  const record = { configs: [], calls: [], detections: [] };
  class WasmPhonemizer {
    constructor(configJson) {
      this.config = JSON.parse(configJson);
      record.configs.push(this.config);
    }
    phonemize(text, language) {
      record.calls.push({ text, language });
      // As src/rust/piper-wasm: the openjtalk layout (no PAD) for an
      // openjtalk config, the interspersed multilingual one otherwise.
      const ids = this.config.phoneme_type === "openjtalk" ? OPENJTALK_IDS : LONG_IDS;
      return {
        phonemeIds: Int32Array.from(ids),
        prosodyFeatures: new Int32Array(ids.length * 3),
        droppedSymbols: [],
        free() {},
      };
    }
    detectLanguage(text) {
      record.detections.push(text);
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
      // The two warmup runs would be counted as synthesis runs.
      warmup: false,
    });
    return { piper, runs, record };
  } finally {
    globalThis.fetch = savedFetch;
  }
}

/** console.warn calls (joined) while `fn` runs. */
async function captureWarnings(fn) {
  const warnings = [];
  const orig = console.warn;
  console.warn = (...args) => warnings.push(args.join(" "));
  try {
    await fn();
  } finally {
    console.warn = orig;
  }
  return warnings;
}

// The fixture's openjtalk cases: the single-language model
// (piper_train.preprocess writes no language_id_map for it) and one whose
// config also has num_languages / language_id_map for two languages.
const OPENJTALK_CASES = PHONEME_TYPE.cases.filter((c) => c.expected_kind === "openjtalk");
const SINGLE_OPENJTALK_CASE = OPENJTALK_CASES.find((c) => c.name === "openjtalk");

/**
 * config.json of an openjtalk model: phoneme_type and the case's optional
 * `config` keys over a single-language base.
 */
function openjtalkConfig(c = SINGLE_OPENJTALK_CASE) {
  assert.equal(c.expected_kind, "openjtalk");
  return {
    audio: { sample_rate: 22050 },
    num_speakers: 1,
    num_languages: 1,
    phoneme_type: c.value,
    phoneme_id_map: { _: [0], "^": [1], $: [2], "?": [3], a: [4] },
    ...cloneJson(c.config ?? {}),
  };
}

/**
 * The phonemizers PiperPlus built: the Rust WASM G2P for Japanese alone,
 * and no JS G2P (neither routed nor as the fallback or the detector).
 */
function assertJapaneseWasmOnly(piper) {
  const composite = piper._phonemizer;
  assert.deepEqual([...composite._phonemizers.keys()], ["ja"]);
  const wasm = composite._phonemizers.get("ja");
  assert.ok(wasm instanceof RustWasmAdapter, "ja goes to the Rust WASM G2P");
  assert.strictEqual(composite._fallback, wasm, "no JS G2P fallback");
  assert.strictEqual(composite._detector, wasm, "no JS G2P detector");
  assert.deepEqual(composite.supportedLanguages, ["ja"]);
}

// The Python runtime (PiperVoice._text_phonemize_one_factory) reads every
// text of an openjtalk model with phonemize_japanese, whatever its script
// and whatever language the caller names; only multilingual / bilingual go
// through MultilingualPhonemizer.
const MIXED_TEXTS = ["hello world", "你好", "今日はgood day", "AIとロボット", "123"];

describe("phoneme_type openjtalk: every text goes to the Japanese phonemizer", () => {
  it("the fixture has an openjtalk case with two or more languages", () => {
    assert.ok(SINGLE_OPENJTALK_CASE);
    assert.ok(
      OPENJTALK_CASES.some(
        (c) =>
          c.config?.num_languages >= 2 && Object.keys(c.config?.language_id_map ?? {}).length >= 2
      )
    );
  });

  for (const c of OPENJTALK_CASES) {
    describe(c.name, () => {
      it("initialize() loads the Rust WASM G2P with the openjtalk config and no JS G2P", async () => {
        const config = openjtalkConfig(c);
        const { piper, record } = await initializeWithG2p(config);
        try {
          assert.equal(piper.phonemeType, "openjtalk");
          assert.equal(record.configs.length, 1);
          // The Rust WASM gets the config as written (it picks the
          // openjtalk id layout from phoneme_type).
          assert.deepEqual(record.configs[0], config);
          assertJapaneseWasmOnly(piper);
        } finally {
          piper.dispose();
        }
      });

      for (const language of [undefined, "en", "zh", "ja"]) {
        const languageIdMap = openjtalkConfig(c).language_id_map;
        // #1019 (cli-flag-contract.toml [language_resolution]) still holds
        // for an openjtalk model: the code picks the lid, so a code its
        // language_id_map lacks is an error, as in Python's
        // PiperVoice._select_language. Only the phonemizer ignores it.
        if (language !== undefined && languageIdMap && !Object.hasOwn(languageIdMap, language)) {
          it(`synthesize() with language ${language} the map lacks throws`, async () => {
            const { piper, runs, record } = await initializeWithG2p(openjtalkConfig(c));
            try {
              await assert.rejects(
                piper.synthesize(MIXED_TEXTS[0], { language }),
                /piper-plus: language_id: unknown-language-code/
              );
              assert.deepEqual(record.calls, []);
              assert.equal(runs.length, 0);
            } finally {
              piper.dispose();
            }
          });
          continue;
        }
        it(`synthesize() with language ${language ?? "(none)"}`, async () => {
          const { piper, runs, record } = await initializeWithG2p(openjtalkConfig(c));
          try {
            const warnings = await captureWarnings(async () => {
              for (const text of MIXED_TEXTS) {
                await piper.synthesize(text, language === undefined ? {} : { language });
              }
            });
            // A map-less openjtalk model warns once for a given code, and
            // says the text is read in Japanese (#1019 no_map).
            const languageWarnings = warnings.filter((w) => w.includes("language_id_map"));
            if (language !== undefined && !languageIdMap) {
              assert.equal(languageWarnings.length, 1, JSON.stringify(warnings));
              assert.match(languageWarnings[0], /reads the text in Japanese/);
            } else {
              assert.deepEqual(languageWarnings, []);
            }
            assert.deepEqual(
              record.calls,
              MIXED_TEXTS.map((text) => ({ text, language: "ja" }))
            );
            // No language detection either.
            assert.deepEqual(record.detections, []);
            // The ids of the Japanese phonemizer reach the model as they
            // are: BOS, id..., EOS with no PAD put between them.
            assert.equal(runs.length, MIXED_TEXTS.length);
            for (const feeds of runs) {
              const ids = Array.from(feeds.input.data, Number);
              assert.deepEqual(ids, OPENJTALK_IDS);
              assert.ok(!ids.includes(0), `no PAD: ${JSON.stringify(ids)}`);
            }
          } finally {
            piper.dispose();
          }
        });
      }

      it("synthesizeStreaming() and synthesizeSsml() too", async () => {
        const { piper, runs, record } = await initializeWithG2p(openjtalkConfig(c));
        try {
          await piper.synthesizeStreaming("hello world. 你好。", {
            language: "en",
            onChunk: () => {},
          });
          await piper.synthesizeStreaming("good day. 今日は。", { onChunk: () => {} });
          await piper.synthesizeSsml("<speak>good day</speak>", { language: "en" });
          await piper.synthesizeSsml("<speak>hello 你好</speak>");
          assert.ok(record.calls.length >= 4);
          for (const call of record.calls) {
            assert.equal(call.language, "ja", JSON.stringify(call));
          }
          assert.deepEqual(record.detections, []);
          for (const feeds of runs) {
            assert.deepEqual(Array.from(feeds.input.data, Number), OPENJTALK_IDS);
          }
        } finally {
          piper.dispose();
        }
      });

      it("fails the load when the Rust WASM G2P cannot be loaded", async () => {
        // There is no other phonemizer to read the text with: no JS
        // fallback, not even for a language of language_id_map.
        await assert.rejects(
          initializeWithG2p(openjtalkConfig(c), {
            wasmLoader: async () => {
              throw new Error("no wasm here");
            },
          }),
          /Rust WASM G2P failed to load/
        );
      });
    });
  }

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
// default_languages: a config without language_id_map (#1442)
// ---------------------------------------------------------------------------

const SWEDISH = DEFAULT_LANGUAGES.swedish_text;
const LATIN_TEXTS = DEFAULT_LANGUAGES.latin_texts;
// Japanese is read by the Rust WASM G2P (multilingual build, ~30 MB with the
// dictionary), which the package loads only for a model whose
// language_id_map holds ja or zh: a map-less model reads every default
// language but ja (known difference in docs/spec/cli-flag-contract.toml).
const NOT_READ_WITHOUT_MAP = new Set(["ja"]);
// The JS G2P of a map-less "multilingual" model holds both dialects of pt
// (noIdMapJsLanguages); the code picks the one a request is read with, as
// Python swaps pt for pt-PT in its set for the code pt-PT. ko is not read
// (Python's set has no ko).
const PORTUGUESE = new Set(["pt", "pt-PT"]);
const NO_MAP_JAPANESE = /Cannot synthesize "ja": the model has no language_id_map/;

/** config.json of a default_languages case: the case's keys over a minimal config. */
function defaultLanguagesConfig(c) {
  const phonemeIdMap = { _: [0], "^": [1], $: [2] };
  for (const { phonemes } of Object.values(LATIN_TEXTS)) {
    for (const token of phonemes) {
      phonemeIdMap[token] ??= [Object.keys(phonemeIdMap).length];
    }
  }
  return {
    audio: { sample_rate: 22050 },
    num_speakers: 1,
    phoneme_id_map: phonemeIdMap,
    ...cloneJson(c.config),
  };
}

/**
 * The texts a default_languages case reads and what they read as, by the
 * fixture's latin_texts rules:
 *
 * - latin_language has an entry: its text, given the case's code, is read as
 *   its phonemes (`same`);
 * - the code has an entry and latin_language differs (bilingual): its text
 *   is not read as its phonemes;
 * - no code: the Swedish text is not read with the Swedish rules (sv is not
 *   added without the code);
 * - otherwise (en, ja: not pinned) the Swedish text, with no phonemes.
 */
function latinChecks(c) {
  const checks = [];
  const pinned = LATIN_TEXTS[c.latin_language];
  if (pinned) {
    checks.push({ ...pinned, same: true });
  }
  const own = c.language !== undefined ? LATIN_TEXTS[c.language] : undefined;
  if (own && c.latin_language !== c.language) {
    checks.push({ ...own, same: false });
  }
  if (c.language === undefined) {
    checks.push({ ...SWEDISH, same: false });
  }
  if (checks.length === 0) {
    checks.push({ text: SWEDISH.text });
  }
  return checks;
}

/**
 * Record the JS G2P instances PiperPlus creates (their languages) and the
 * language of every text they encode.
 */
function spyJsG2p() {
  const created = [];
  const encoded = [];
  const originalCreate = JsG2pAdapter.create;
  JsG2pAdapter.create = async function (languages, ...rest) {
    const adapter = await originalCreate.call(this, languages, ...rest);
    created.push([...languages]);
    const encode = adapter.encode.bind(adapter);
    adapter.encode = (text, language) => {
      encoded.push({ text, language, languages: [...languages] });
      return encode(text, language);
    };
    return adapter;
  };
  return {
    created,
    encoded,
    restore: () => {
      JsG2pAdapter.create = originalCreate;
    },
  };
}

/** The phoneme tokens of a run's `input`, without PAD / BOS / EOS. */
function fedTokens(feeds, config) {
  const idToToken = new Map(
    Object.entries(config.phoneme_id_map).map(([token, [id]]) => [id, token])
  );
  return Array.from(feeds.input.data, (id) => idToToken.get(Number(id))).filter(
    (token) => token !== undefined && !["_", "^", "$"].includes(token)
  );
}

/** The languages the JS G2P instances read are the case's expected_languages. */
function assertLanguagesRead(c, created) {
  const read = new Set(created.flat());
  const label = `languages read: ${[...read].join(", ")}`;
  const expected = c.expected_languages.filter((l) => !NOT_READ_WITHOUT_MAP.has(l));
  for (const language of expected) {
    assert.ok(read.has(language), `${language} missing; ${label}`);
  }
  // Beyond the set only the other dialect of pt, when the set reads pt.
  const dialects = expected.some((l) => PORTUGUESE.has(l)) ? PORTUGUESE : new Set();
  const extra = [...read].filter((l) => !expected.includes(l) && !dialects.has(l));
  assert.deepEqual(extra, [], label);
  assert.equal(read.has("sv"), c.expected_languages.includes("sv"), label);
}

// The entries that take options.language and read text.
const ENTRIES = {
  synthesize: (p, text, options) => p.synthesize(text, options),
  synthesizeStreaming: (p, text, options) =>
    p.synthesizeStreaming(`${text}.`, { ...options, onChunk: () => {} }),
  synthesizeSsml: (p, text, options) => p.synthesizeSsml(`<speak>${text}</speak>`, options),
};

describe("default_languages: a config without language_id_map (#1442)", () => {
  it("the fixture has the Swedish and Latin cases", () => {
    const sv = DEFAULT_LANGUAGES.cases.filter((c) => c.language === "sv");
    assert.ok(sv.some((c) => c.latin_language === "sv"));
    assert.ok(sv.some((c) => c.latin_language === "en"));
    assert.ok(SWEDISH.text && SWEDISH.phonemes.length > 0);
    assert.deepEqual(LATIN_TEXTS.sv, SWEDISH);
    for (const code of Object.keys(LATIN_TEXTS)) {
      assert.ok(
        DEFAULT_LANGUAGES.cases.some((c) => c.latin_language === code),
        `a case reads ${code}`
      );
    }
    for (const code of ["es", "pt-PT", "sv"]) {
      assert.ok(
        DEFAULT_LANGUAGES.cases.some((c) => c.language === code && c.latin_language === "en"),
        `a bilingual case is given ${code} and reads English`
      );
    }
  });

  for (const c of DEFAULT_LANGUAGES.cases) {
    const options = c.language === undefined ? {} : { language: c.language };
    // The package does not read Japanese without a map (NOT_READ_WITHOUT_MAP),
    // so the code ja fails with the reason rather than reading the text.
    const readsJapanese = c.language === "ja";

    it(`${c.name}: defaultPhonemizerLanguages() is expected_languages`, () => {
      const code = c.language === undefined ? undefined : phonemizerLanguage(c.language);
      const languages = defaultPhonemizerLanguages(defaultLanguagesConfig(c), code);
      assert.deepEqual([...languages].sort(), c.expected_languages);
    });

    for (const [entry, call] of Object.entries(ENTRIES)) {
      for (const check of latinChecks(c)) {
        const what = check.phonemes === undefined ? "" : check.same ? " as" : " not as";
        const title =
          `${c.name}: ${entry}("${check.text}", language ${c.language ?? "(none)"})` +
          `${what} ${check.phonemes?.join(" ") ?? ""}`.trimEnd();
        it(title, async () => {
          const spy = spyJsG2p();
          try {
            const config = defaultLanguagesConfig(c);
            // The config's "language" block (language.code) does not stop the load.
            const { piper, runs } = await initializeWithG2p(config);
            try {
              if (readsJapanese) {
                await assert.rejects(
                  captureWarnings(() => call(piper, check.text, options)),
                  NO_MAP_JAPANESE
                );
                assert.equal(runs.length, 0);
                assertLanguagesRead(c, spy.created);
                return;
              }
              await captureWarnings(() => call(piper, check.text, options));
              assert.equal(runs.length, 1);
              // The G2P instances made at load and for the request (sv).
              assertLanguagesRead(c, spy.created);

              const last = spy.encoded.at(-1);
              if (c.latin_language !== undefined) {
                assert.equal(last.language, c.latin_language, JSON.stringify(last));
              } else {
                assert.notEqual(last.language, "sv", JSON.stringify(last));
              }
              const tokens = fedTokens(runs[0], config);
              if (check.same === true) {
                assert.deepEqual(tokens, check.phonemes);
              } else if (check.same === false) {
                assert.notDeepEqual(tokens, check.phonemes);
              }
            } finally {
              piper.dispose();
            }
          } finally {
            spy.restore();
          }
        });
      }
    }

    if (c.language === undefined) {
      // Without the code, sv is not among the languages, so the per-word
      // Swedish detection does not re-read a word such as "och".
      it(`${c.name}: "och" is not detected as Swedish without the code`, async () => {
        const spy = spyJsG2p();
        try {
          const { piper } = await initializeWithG2p(defaultLanguagesConfig(c));
          try {
            await piper.synthesize("och");
            assert.notEqual(spy.encoded.at(-1).language, "sv");
          } finally {
            piper.dispose();
          }
        } finally {
          spy.restore();
        }
      });
    }
  }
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
          // A caller embedding for a graph without the input is not fed and
          // is not an error; it is warned once (inference-input-contract.toml
          // [speaker_embedding.api] undeclared_input, B-2 D13).
          const warnings = [];
          const savedWarn = console.warn;
          console.warn = (...args) => warnings.push(args.map(String).join(" "));
          try {
            for (let i = 0; i < 2; i++) {
              await piper.synthesize("hello world", {
                language: "en",
                speakerEmbedding: new Float32Array(192).fill(0.1),
              });
            }
          } finally {
            console.warn = savedWarn;
          }
          assert.equal(runs.length, 3);
          assert.equal(runs[1].speaker_embedding, undefined);
          assert.equal(runs[2].speaker_embedding, undefined);
          assert.equal(
            warnings.filter((w) => w.includes("speaker_embedding input")).length,
            1,
            `one warning per voice: ${warnings.join("\n")}`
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
function runCli({ config, flags = [], model, mockOrt = true, inputs, ids = LONG_IDS }) {
  const dir = mkdtempSync(join(tmpdir(), "piper-cli-config-"));
  const configPath = join(dir, "config.json");
  const feedsPath = join(dir, "feeds.jsonl");
  // The CLI refuses a JSONL id the model has no symbol for (the largest
  // phoneme_id_map id + 1 without num_symbols; B-2, inference-input-contract.toml
  // [phoneme_ids.jsonl]): num_symbols covers the ids these cases feed.
  writeFileSync(configPath, JSON.stringify({ num_symbols: Math.max(...ids) + 1, ...config }));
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
    { input: `${JSON.stringify({ phoneme_ids: ids })}\n`, env, timeout: 60_000 }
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
      // An openjtalk line carries ids in the openjtalk layout (no PAD).
      const ids = c.expected_kind === "openjtalk" ? OPENJTALK_IDS : LONG_IDS;
      const r = runCli({ config: configWithPhonemeType(c), ids });
      if (c.expected_error) {
        assert.notEqual(r.status, 0);
        assert.match(r.stderr, new RegExp(`${PHONEME_TYPE.error_prefix}${c.expected_error}`));
        assert.equal(r.feeds.length, 0);
      } else {
        assert.equal(r.status, 0, r.stderr);
        // The bin feeds the JSONL ids as they are, whatever phoneme_type
        // and the number of languages: no PAD put in, no G2P.
        assert.deepEqual(r.feeds[0].input, ids);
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
