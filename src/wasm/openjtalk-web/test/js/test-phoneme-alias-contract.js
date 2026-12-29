/**
 * Phoneme aliases in the piper-plus npm package (runtime "WASM npm (TTS)",
 * docs/spec/phoneme-alias-contract.toml).
 *
 * A model trained with phoneme aliases has extra `phoneme_id_map` keys that
 * point at the ids of existing keys (the word-boundary space -> `#`, the
 * punctuation `, . ! ; : —` -> `_`, `ã` -> `ɐ̃`, `ʝ` -> `j`, `ɥ` -> `y`) and
 * `phoneme_id_aliases` (alias key -> canonical key). The expected ids and
 * names come from tests/fixtures/phoneme_aliases/cases.json, generated from
 * the training side; nothing here is copied from the package's own output.
 *
 * Every case goes through the public entry: PiperPlus.initialize() with the
 * config of test/models/multilingual-test-medium.onnx whose phoneme_id_map
 * is the fixture's and with the fixture's phoneme_id_aliases, the real test
 * model run by ONNX Runtime Web (WASM), the Rust WASM G2P from dist/rust-wasm
 * (es / fr / pt / zh, as for any 6-language model) and the JS G2P (en).
 *
 * - [encoding] token_cases: the tokens -> ids of the encoder the JS G2P path
 *   of PiperPlus uses (`@piper-plus/g2p` Encoder with the loaded config's
 *   map). text_cases: the `input` the model is fed by synthesizeSsml (one
 *   unit, the whole text) and, for a text of one sentence, by synthesize().
 * - [reverse_map]: AudioResult.timing names (and timingToTsv) show the
 *   canonical key of an id, never an alias key; buildPhonemeIdToTokenMap
 *   with the aliases gives reverse_map_collisions.
 * - [config]: an invalid phoneme_id_aliases fails initialize() with
 *   `piper-plus: config: phoneme_id_aliases: ...` before the model is read.
 *
 * WASM has no --phoneme-silence ([phoneme_silence] does not apply).
 *
 * Nothing is skipped: a missing WASM build or test model fails. Build the
 * WASM first with `npm run build:wasm:multilingual` (CI: the
 * npm-package-tests job of ci.yml, `npm run test:g2p-golden`).
 *
 * Run: node --test test/js/test-phoneme-alias-contract.js
 */

import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import * as ort from "onnxruntime-web";
import { Encoder } from "@piper-plus/g2p";

import { PiperPlus, TextChunker, buildPhonemeIdToTokenMap, timingToTsv } from "../../src/index.js";

ort.env.wasm.numThreads = 1;

const __dirname = dirname(fileURLToPath(import.meta.url));
// test/js -> test -> openjtalk-web -> wasm -> src -> repo
const REPO_ROOT = join(__dirname, "..", "..", "..", "..", "..");
const WASM_DIR = join(__dirname, "..", "..", "dist", "rust-wasm");
const MODEL_PATH = join(REPO_ROOT, "test", "models", "multilingual-test-medium.onnx");
const MODEL_CONFIG_PATH = `${MODEL_PATH}.json`;

const FIXTURE = JSON.parse(
  readFileSync(join(REPO_ROOT, "tests", "fixtures", "phoneme_aliases", "cases.json"), "utf-8")
);
const ALIASES = FIXTURE.phoneme_id_aliases;
const ERROR_PREFIX = "piper-plus: config: phoneme_id_aliases: ";
const SPECIAL_IDS = new Set([0, 1, 2]);

/** The test model's config with the fixture's map and aliases. */
function aliasConfig() {
  const config = JSON.parse(readFileSync(MODEL_CONFIG_PATH, "utf-8"));
  config.phoneme_id_map = JSON.parse(JSON.stringify(FIXTURE.phoneme_id_map));
  config.phoneme_id_aliases = { ...ALIASES };
  config.num_symbols = FIXTURE.num_symbols;
  return config;
}

// ---------------------------------------------------------------------------
// Browser stand-ins: config.json and package files served from disk, the
// real test model behind a session that records its feeds.
// ---------------------------------------------------------------------------

const MODEL_URL = "https://phoneme-alias.invalid/model.onnx";
let configText = JSON.stringify(aliasConfig());

async function serve(input) {
  const url = new URL(typeof input === "object" && input.url ? input.url : String(input));
  if (url.href === `${MODEL_URL}.json`) {
    return new globalThis.Response(configText, {
      headers: { "content-type": "application/json" },
    });
  }
  if (url.protocol === "file:") {
    try {
      const bytes = await readFile(fileURLToPath(url));
      const type = url.pathname.endsWith(".wasm") ? "application/wasm" : "application/octet-stream";
      return new globalThis.Response(bytes, { headers: { "content-type": type } });
    } catch {
      return new globalThis.Response(null, { status: 404, statusText: "Not Found" });
    }
  }
  throw new Error(`unexpected fetch in phoneme alias test: ${url.href}`);
}

/** Feeds of every session run, in order. */
let runs = [];
let sessionsCreated = 0;
let realSession = null;

const recordingOrt = {
  Tensor: ort.Tensor,
  InferenceSession: {
    create: async () => {
      sessionsCreated++;
      return {
        inputNames: realSession.inputNames,
        outputNames: realSession.outputNames,
        inputMetadata: realSession.inputMetadata,
        run: async (feeds) => {
          runs.push(feeds);
          return realSession.run(feeds);
        },
        // The real session is shared by the tests and released in after().
        release: async () => {},
      };
    },
  },
};

async function initialize(text = JSON.stringify(aliasConfig())) {
  configText = text;
  return PiperPlus.initialize({
    model: MODEL_URL,
    ort: recordingOrt,
    showModelNotice: false,
    warmup: false,
  });
}

const inputIds = (feeds) => [...feeds.input.data].map(Number);

const origFetch = globalThis.fetch;

before(async () => {
  assert.ok(existsSync(MODEL_PATH), `test model missing: ${MODEL_PATH}`);
  assert.ok(
    existsSync(join(WASM_DIR, "piper_plus_wasm.js")) &&
      existsSync(join(WASM_DIR, "piper_plus_wasm_bg.wasm")),
    `Rust WASM G2P is not built in ${WASM_DIR}; run npm run build:wasm:multilingual`
  );
  realSession = await ort.InferenceSession.create(readFileSync(MODEL_PATH), {
    executionProviders: ["wasm"],
  });
  globalThis.fetch = serve;
});

after(async () => {
  globalThis.fetch = origFetch;
  await realSession?.release();
});

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe("phoneme aliases: a model trained with aliases (phoneme-alias-contract)", () => {
  let piper;

  before(async () => {
    piper = await initialize();
  });

  after(() => {
    piper?.dispose();
  });

  it("loads the config and keeps phoneme_id_aliases", () => {
    assert.deepEqual(piper.config.phoneme_id_aliases, ALIASES);
    assert.deepEqual(piper.config.phoneme_id_map, FIXTURE.phoneme_id_map);
    assert.equal(piper._unavailableLanguages.size, 0, "every model language has a G2P");
  });

  describe("[encoding] token_cases: tokens -> ids", () => {
    for (const c of FIXTURE.token_cases) {
      it(c.name, () => {
        // The encoder of the JS G2P path (JsG2pAdapter -> G2P.encode).
        const encoder = new Encoder(piper.config.phoneme_id_map);
        assert.deepEqual(encoder.encode(c.tokens).phonemeIds, c.phoneme_ids);
      });
    }
  });

  describe("[encoding] text_cases: language + text -> the ids fed to the model", () => {
    for (const c of FIXTURE.text_cases) {
      it(`${c.language}: ${JSON.stringify(c.text)} (synthesizeSsml, one unit)`, async () => {
        runs = [];
        await piper.synthesizeSsml(`<speak>${c.text}</speak>`, { language: c.language });
        assert.equal(runs.length, 1, "one inference");
        assert.deepEqual(inputIds(runs[0]), c.phoneme_ids);
      });

      if (TextChunker.split(c.text).length === 1) {
        it(`${c.language}: ${JSON.stringify(c.text)} (synthesize)`, async () => {
          runs = [];
          await piper.synthesize(c.text, { language: c.language });
          assert.equal(runs.length, 1, "one sentence, one inference");
          assert.deepEqual(inputIds(runs[0]), c.phoneme_ids);
        });
      }
    }
  });

  describe("[reverse_map] an id shows its canonical key, never an alias key", () => {
    it("buildPhonemeIdToTokenMap with the aliases gives reverse_map_collisions", () => {
      const reverse = buildPhonemeIdToTokenMap(FIXTURE.phoneme_id_map, null, ALIASES);
      const got = Object.fromEntries(
        Object.keys(FIXTURE.reverse_map_collisions).map((id) => [id, reverse[Number(id)]])
      );
      assert.deepEqual(got, FIXTURE.reverse_map_collisions);
    });

    const collisions = FIXTURE.reverse_map_collisions;
    for (const c of FIXTURE.text_cases) {
      it(`${c.language}: AudioResult.timing and timingToTsv of ${JSON.stringify(c.text)}`, async () => {
        runs = [];
        const result = await piper.synthesize(c.text, { language: c.language });
        assert.ok(result.timing, "the test model has a durations output");
        const names = result.timing.phonemes.map((p) => p.phoneme);
        assert.deepEqual(
          names.filter((name) => Object.hasOwn(ALIASES, name)),
          [],
          `names: ${names.join(" ")}`
        );

        // The entries are the fed ids that are not PAD / BOS / EOS, in
        // order (no text case is short enough to be padded).
        const ids = runs.flatMap(inputIds).filter((id) => !SPECIAL_IDS.has(id));
        assert.equal(names.length, ids.length, "one entry per id");
        const expected = names.map((name, i) => collisions[String(ids[i])] ?? name);
        assert.deepEqual(names, expected);

        const tsvNames = timingToTsv(result.timing)
          .trimEnd()
          .split("\n")
          .slice(1)
          .map((row) => row.split("\t")[3]);
        assert.deepEqual(tsvNames, expected, "timingToTsv");
      });
    }

    it("the text cases reach the ids an alias key would name", async () => {
      const reached = new Set();
      for (const c of FIXTURE.text_cases) {
        for (const id of c.phoneme_ids) {
          if (!SPECIAL_IDS.has(id) && String(id) in collisions) {
            reached.add(String(id));
          }
        }
      }
      // id 0 (PAD) is dropped from the timing, so only the others show.
      assert.deepEqual(
        [...reached].sort(),
        Object.keys(collisions)
          .filter((id) => !SPECIAL_IDS.has(Number(id)))
          .sort()
      );
    });
  });
});

describe("phoneme aliases: [config] an invalid phoneme_id_aliases fails the load", () => {
  // [corruption, what the line says after the prefix]
  const corruptions = {
    "not string -> string": [
      (config) => {
        config.phoneme_id_aliases = { " ": 7 };
      },
      '" " is integer, expected a string',
    ],
    "not an object": [
      (config) => {
        config.phoneme_id_aliases = [[" ", "#"]];
      },
      "is array, expected an object of strings",
    ],
    "alias key missing from phoneme_id_map": [
      (config) => {
        config.phoneme_id_aliases["@"] = "_";
      },
      'alias "@" is not a phoneme_id_map key',
    ],
    "canonical key missing from phoneme_id_map": [
      (config) => {
        delete config.phoneme_id_map["#"];
      },
      'canonical key "#" of " " is not a phoneme_id_map key',
    ],
    "alias with other ids than its canonical key": [
      (config) => {
        config.phoneme_id_map[" "] = [8];
      },
      '" " has ids [8], its canonical key "#" has [7]',
    ],
    // The reverse map skips alias keys, so a canonical key that is itself an
    // alias would leave its id without a name.
    "alias of itself": [
      (config) => {
        // A key no other alias points at, so its own entry is the one refused.
        config.phoneme_id_map["@"] = [...config.phoneme_id_map["#"]];
        config.phoneme_id_aliases["@"] = "@";
      },
      'canonical key "@" of "@" is itself an alias',
    ],
    "alias chain": [
      (config) => {
        // "@" -> " " -> "#".
        config.phoneme_id_map["@"] = [...config.phoneme_id_map[" "]];
        config.phoneme_id_aliases["@"] = " ";
      },
      'canonical key " " of "@" is itself an alias',
    ],
  };

  for (const [name, [corrupt, detail]] of Object.entries(corruptions)) {
    it(name, async () => {
      const config = aliasConfig();
      corrupt(config);
      sessionsCreated = 0;
      await assert.rejects(initialize(JSON.stringify(config)), (err) => {
        assert.equal(err.message, `${ERROR_PREFIX}${detail}`);
        return true;
      });
      assert.equal(sessionsCreated, 0, "refused before the model is read");
    });
  }

  it("a null phoneme_id_aliases is no aliases", async () => {
    const config = aliasConfig();
    config.phoneme_id_aliases = null;
    const piper = await initialize(JSON.stringify(config));
    piper.dispose();
  });

  it("a config without phoneme_id_aliases loads as before", async () => {
    const config = aliasConfig();
    delete config.phoneme_id_aliases;
    const piper = await initialize(JSON.stringify(config));
    try {
      assert.equal(piper.config.phoneme_id_aliases, undefined);
      runs = [];
      const result = await piper.synthesize("Lui, huit nuits.", { language: "fr" });
      assert.ok(result.timing);
    } finally {
      piper.dispose();
    }
  });
});
