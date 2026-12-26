/**
 * Acceptance range of the three synthesis scales (Issue #1084,
 * docs/spec/inference-input-contract.toml [scales]).
 *
 * noise_scale and noise_w are accepted in [0, 5] (0 is deterministic
 * inference) and length_scale in (0, 5]; NaN and the infinities are refused.
 * The value checked is the one the caller gives, after the config.json
 * defaults are filled in, at every public synthesis entry point and in the
 * Node CLI (bin/piper-cli.js). Values the runtime derives itself (the SSML
 * `<prosody rate>` product, the Strategy B short-text reduction) are not
 * checked. A refusal throws a RangeError whose message starts with
 * `piper-plus: scales: <code>` and comes before any inference.
 *
 * Shared cases: tests/fixtures/phoneme_input/scale_range_cases.json
 *
 * Run with: node --test test/js/test-scale-range.js
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { PiperPlus } from "../../src/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..", "..", "..", "..", "..");
const CASES_PATH = join(REPO_ROOT, "tests/fixtures/phoneme_input/scale_range_cases.json");
const BIN = resolve(__dirname, "../../bin/piper-cli.js");

const FIXTURE = JSON.parse(readFileSync(CASES_PATH, "utf8"));
const ERROR_PREFIX = "piper-plus: scales: ";

// fixture scale name -> PiperPlus option name, CLI flag, index in the
// `scales` tensor ([noise_scale, length_scale, noise_w]).
const SCALE_KEYS = {
  noise_scale: { option: "noiseScale", flag: "--noise-scale", index: 0 },
  length_scale: { option: "lengthScale", flag: "--length-scale", index: 1 },
  noise_w: { option: "noiseW", flag: "--noise-w", index: 2 },
};

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const EMBEDDING_DIM = 4;

/**
 * A PiperPlus wired as `_init()` wires it, with a session that records the
 * feeds of every run. The phonemizer gives 20 ids, above MIN_PHONEME_IDS, so
 * Strategy B leaves the scales as they are.
 */
function makePiper({ inference = {} } = {}) {
  const runs = [];
  const piper = new PiperPlus();
  piper._ort = { Tensor: FakeTensor };
  piper._config = {
    audio: { sample_rate: 22050 },
    language_id_map: { ja: 0 },
    inference,
  };
  const inputNames = ["input", "input_lengths", "scales", "lid", "speaker_embedding"];
  piper._session = {
    inputNames,
    inputMetadata: inputNames.map((name) =>
      name === "speaker_embedding"
        ? { name, isTensor: true, type: "float32", shape: [1, EMBEDDING_DIM] }
        : { name, isTensor: true }
    ),
    outputNames: ["output"],
    run: async (feeds) => {
      runs.push(feeds);
      return { output: { data: new Float32Array(256), dims: [1, 1, 256] } };
    },
  };
  let phonemizeCalls = 0;
  piper._phonemizer = {
    detectLanguage: () => "ja",
    encode: () => {
      phonemizeCalls += 1;
      const phonemeIds = new Array(20).fill(7);
      phonemeIds[0] = 1;
      phonemeIds[19] = 2;
      return { phonemeIds, prosodyFeatures: null };
    },
    dispose: () => {},
  };
  piper._initialized = true;
  return { piper, runs, phonemizeCalls: () => phonemizeCalls };
}

const embedding = () => new Float32Array(EMBEDDING_DIM).fill(0.5);

// Every public entry point that takes the scales.
const ENTRY_POINTS = {
  synthesize: (piper, options) => piper.synthesize("テスト", options),
  synthesizeStreaming: (piper, options) =>
    piper.synthesizeStreaming("テスト。", { ...options, onChunk: () => {} }),
  synthesizeStreamingSsml: (piper, options) =>
    piper.synthesizeStreaming("<speak>テスト</speak>", { ...options, onChunk: () => {} }),
  synthesizeSsml: (piper, options) => piper.synthesizeSsml("<speak>テスト</speak>", options),
  synthesizeSsmlAutoDetect: (piper, options) => piper.synthesize("<speak>テスト</speak>", options),
  synthesizeWithVoiceCloning: (piper, options) =>
    piper.synthesizeWithVoiceCloning("テスト", embedding(), options),
  synthesizeFromReferenceAudio: (piper, options) =>
    piper.synthesizeFromReferenceAudio({
      text: "テスト",
      referenceWav: new Float32Array(16000),
      encoder: { encode: async () => embedding() },
      options,
    }),
};

function optionsFor(testCase) {
  const options = {};
  for (const [name, keys] of Object.entries(SCALE_KEYS)) {
    options[keys.option] = name === testCase.scale ? testCase.value : FIXTURE.defaults[name];
  }
  return options;
}

function assertScaleError(err, code) {
  assert.ok(err instanceof RangeError, `expected a RangeError, got ${err}`);
  assert.ok(
    err.message.startsWith(`${ERROR_PREFIX}${code}`),
    `message should start with "${ERROR_PREFIX}${code}": ${err.message}`
  );
  return true;
}

describe("scale_range_cases.json fixture", () => {
  it("has the three scales and both valid and invalid cases", () => {
    assert.equal(FIXTURE.schema_version, 1);
    const scales = new Set(FIXTURE.cases.map((c) => c.scale));
    assert.deepEqual([...scales].sort(), Object.keys(SCALE_KEYS).sort());
    assert.ok(FIXTURE.cases.some((c) => c.valid));
    assert.ok(FIXTURE.cases.some((c) => !c.valid));
  });
});

for (const [entryName, call] of Object.entries(ENTRY_POINTS)) {
  describe(`PiperPlus.${entryName}: scale range (scale_range_cases.json)`, () => {
    for (const testCase of FIXTURE.cases) {
      const { index } = SCALE_KEYS[testCase.scale];
      if (testCase.valid) {
        it(`${testCase.name}: accepts ${testCase.scale}=${testCase.value}`, async () => {
          const { piper, runs } = makePiper();
          await call(piper, optionsFor(testCase));
          assert.ok(runs.length > 0, "inference must run");
          assert.equal(runs[0].scales.data[index], Math.fround(testCase.value));
        });
      } else {
        it(`${testCase.name}: refuses ${testCase.scale}=${testCase.value} with ${testCase.error_code}`, async () => {
          const { piper, runs } = makePiper();
          await assert.rejects(call(piper, optionsFor(testCase)), (err) =>
            assertScaleError(err, testCase.error_code)
          );
          assert.equal(runs.length, 0, "no inference may run");
        });
      }
    }
  });
}

describe("PiperPlus: NaN and infinities", () => {
  for (const [name, { option }] of Object.entries(SCALE_KEYS)) {
    const code = `${name.replaceAll("_", "-")}-out-of-range`;
    for (const value of [NaN, Infinity, -Infinity]) {
      it(`synthesize refuses ${name}=${value} with ${code}`, async () => {
        const { piper, runs } = makePiper();
        await assert.rejects(piper.synthesize("テスト", { [option]: value }), (err) =>
          assertScaleError(err, code)
        );
        assert.equal(runs.length, 0);
      });
    }
  }

  it("the message names the value and the accepted range", async () => {
    const { piper } = makePiper();
    await assert.rejects(piper.synthesize("テスト", { noiseScale: NaN }), {
      message: "piper-plus: scales: noise-scale-out-of-range (noise_scale=NaN, expected [0, 5])",
    });
    await assert.rejects(piper.synthesize("テスト", { lengthScale: 5.01 }), {
      message: "piper-plus: scales: length-scale-out-of-range (length_scale=5.01, expected (0, 5])",
    });
  });

  it("refuses a value that is not a number", async () => {
    const { piper } = makePiper();
    await assert.rejects(piper.synthesize("テスト", { noiseW: "0.5" }), (err) =>
      assertScaleError(err, "noise-w-out-of-range")
    );
  });
});

describe("PiperPlus: which values are checked", () => {
  it("checks a value filled in from config.json inference", async () => {
    const { piper, runs } = makePiper({ inference: { length_scale: 0 } });
    await assert.rejects(piper.synthesize("テスト"), (err) =>
      assertScaleError(err, "length-scale-out-of-range")
    );
    assert.equal(runs.length, 0);
  });

  it("an explicit option overrides an out-of-range config value", async () => {
    const { piper, runs } = makePiper({ inference: { length_scale: 0 } });
    await piper.synthesize("テスト", { lengthScale: 1 });
    assert.equal(runs[0].scales.data[1], 1);
  });

  it("refuses before phonemizing", async () => {
    const { piper, phonemizeCalls } = makePiper();
    await assert.rejects(piper.synthesize("テスト", { noiseScale: -1 }));
    await assert.rejects(piper.synthesizeStreaming("テスト。", { noiseScale: -1 }));
    await assert.rejects(piper.synthesizeWithVoiceCloning("テスト", embedding(), { noiseW: 9 }));
    assert.equal(phonemizeCalls(), 0);
  });

  it("refuses before encoding the reference audio", async () => {
    const { piper } = makePiper();
    let encoded = 0;
    await assert.rejects(
      piper.synthesizeFromReferenceAudio({
        text: "テスト",
        referenceWav: new Float32Array(16000),
        encoder: {
          encode: async () => {
            encoded += 1;
            return embedding();
          },
        },
        options: { lengthScale: 0 },
      }),
      (err) => assertScaleError(err, "length-scale-out-of-range")
    );
    assert.equal(encoded, 0);
  });

  it("does not check the SSML <prosody rate> product", async () => {
    const { piper, runs } = makePiper();
    // x-slow is rate 1.5, so 5 * 1.5 = 7.5 goes to the model.
    await piper.synthesizeSsml('<speak><prosody rate="x-slow">テスト</prosody></speak>', {
      lengthScale: 5,
    });
    assert.equal(runs[0].scales.data[1], Math.fround(7.5));
  });
});

// ---------------------------------------------------------------------------
// Node CLI (bin/piper-cli.js): the flags are checked before the model and the
// config are read, so the refusal needs neither.
// ---------------------------------------------------------------------------

function runBin(args) {
  return spawnSync("node", [BIN, ...args], { input: Buffer.alloc(0), timeout: 30_000 });
}

const MISSING = join(REPO_ROOT, "does-not-exist", "model.onnx");

describe("piper-plus bin: scale range (scale_range_cases.json)", () => {
  for (const testCase of FIXTURE.cases) {
    const { flag } = SCALE_KEYS[testCase.scale];
    const args = ["--model", MISSING, "--config", `${MISSING}.json`, "--json-input"];
    for (const [name, keys] of Object.entries(SCALE_KEYS)) {
      const value = name === testCase.scale ? testCase.value : FIXTURE.defaults[name];
      args.push(keys.flag, String(value));
    }
    if (testCase.valid) {
      it(`${testCase.name}: ${flag} ${testCase.value} passes the check`, () => {
        const out = runBin(args);
        // It goes on to read the missing config and fails there.
        assert.doesNotMatch(out.stderr.toString(), /piper-plus: scales:/);
        assert.notEqual(out.status, 0);
      });
    } else {
      it(`${testCase.name}: ${flag} ${testCase.value} exits 2 with ${testCase.error_code}`, () => {
        const out = runBin(args);
        assert.equal(out.status, 2);
        assert.match(out.stderr.toString(), new RegExp(`${ERROR_PREFIX}${testCase.error_code}`));
      });
    }
  }

  it("refuses NaN (a flag value that does not parse)", () => {
    for (const value of ["nan", "abc", "Infinity"]) {
      const out = runBin([
        "--model",
        MISSING,
        "--config",
        MISSING,
        "--json-input",
        "--noise-w",
        value,
      ]);
      assert.equal(out.status, 2, value);
      assert.match(out.stderr.toString(), /piper-plus: scales: noise-w-out-of-range/);
    }
  });
});
