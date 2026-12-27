/**
 * Language codes at the public entries of PiperPlus (Issue #1399 / #1019).
 *
 * docs/spec/pt-dialect-contract.toml [language_codes] lists the Portuguese
 * codes every runtime accepts: `pt` / `pt-BR` / `pt-br` read Brazilian
 * Portuguese and `pt-PT` / `pt-pt` European Portuguese. All five take the
 * language id of `pt` from the model's language_id_map (the map has no
 * dialect keys); the dialect only picks the phonemizer.
 *
 * - The tokens synthesize() feeds the model for each fixture word
 *   (tests/fixtures/g2p/pt_dialect_parity.json) are the fixture's `br` / `eu`
 *   tokens, with `lid` = the id of `pt`. Before, only `pt` was known: `pt-PT`
 *   reached a JS G2P that had no European phonemizer, and no code but `pt`
 *   got a language id.
 * - A code the model's language_id_map does not hold is an error at every
 *   entry that takes `options.language` (before, the request went on with no
 *   `lid`, so the model read it in its default language).
 * - A model without language_id_map (single language) warns once when a
 *   language is given and goes on without a language id; it does not warn
 *   when none is given. Its graph still declares `lid` here, so `lid` is fed
 *   as 0 (docs/spec/onnx-io-signature.toml [runtime_feed] lid: whenever
 *   declared, the language id, else 0; case lid-without-language-map).
 *
 * The session is a fake that records its feeds; the G2P is the real
 * `@piper-plus/g2p` (the local package in CI).
 *
 * Run: node --test test/js/test-piper-plus-language-codes.js
 */

import { describe, it, beforeEach, afterEach } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { PUA_MAP } from "@piper-plus/g2p";

const __dirname = dirname(fileURLToPath(import.meta.url));
// test/js -> test -> openjtalk-web -> wasm -> src -> repo
const REPO_ROOT = join(__dirname, "..", "..", "..", "..", "..");
const FIXTURE = JSON.parse(
  readFileSync(join(REPO_ROOT, "tests", "fixtures", "g2p", "pt_dialect_parity.json"), "utf-8")
);
const EXAMPLES = FIXTURE.test_cases.flatMap((tc) => tc.examples);

/** The fixture spells tʃ / dʒ in IPA; the G2P holds them as one PUA codepoint. */
const toPua = (token) => PUA_MAP[token] ?? token;

// ---------------------------------------------------------------------------
// Model: phoneme_id_map with every fixture token, ids as a 6lang model's.
// ---------------------------------------------------------------------------

const PAD = 0;
const BOS = 1;
const EOS = 2;
const PHONEME_ID_MAP = { _: [PAD], "^": [BOS], $: [EOS] };
for (const ex of EXAMPLES) {
  for (const token of [...ex.br, ...ex.eu].map(toPua)) {
    PHONEME_ID_MAP[token] ??= [Object.keys(PHONEME_ID_MAP).length];
  }
}
const ID_TO_TOKEN = new Map(Object.entries(PHONEME_ID_MAP).map(([t, [id]]) => [id, t]));

const PT_ID = 5;
const BASE_CONFIG = {
  audio: { sample_rate: 22050, hop_size: 256 },
  inference: { noise_scale: 0.4, length_scale: 1.0, noise_w: 0.5 },
  phoneme_id_map: PHONEME_ID_MAP,
  num_speakers: 1,
};
// No ja / zh, so the phonemizer is the JS G2P alone.
const LATIN_CONFIG = {
  ...BASE_CONFIG,
  num_languages: 6,
  language_id_map: { en: 1, es: 3, fr: 4, pt: PT_ID },
};
const SIX_LANG_CONFIG = {
  ...BASE_CONFIG,
  num_languages: 6,
  language_id_map: { ja: 0, en: 1, zh: 2, es: 3, fr: 4, pt: PT_ID },
};

const PT_CODES = [
  ["pt", "br"],
  ["pt-BR", "br"],
  ["pt-br", "br"],
  ["pt-PT", "eu"],
  ["pt-pt", "eu"],
];

// ---------------------------------------------------------------------------
// Global mocks (before PiperPlus is imported)
// ---------------------------------------------------------------------------

const _origFetch = globalThis.fetch;
const _origOrt = globalThis.ort;
const _origIndexedDB = globalThis.indexedDB;

let mockConfig = LATIN_CONFIG;
/** Feeds of every session run, in order. */
let runs = [];

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

// Model URL -> ONNX bytes, config URL -> mockConfig.
globalThis.fetch = async () => ({
  ok: true,
  status: 200,
  statusText: "OK",
  json: async () => JSON.parse(JSON.stringify(mockConfig)),
  arrayBuffer: async () => new ArrayBuffer(16),
});

globalThis.ort = {
  InferenceSession: {
    create: async () => ({
      inputNames: ["input", "input_lengths", "scales", "lid"],
      outputNames: ["output"],
      run: async (feeds) => {
        runs.push(feeds);
        return { output: { data: new Float32Array(2205), dims: [1, 1, 2205] } };
      },
      release: () => {},
    }),
  },
  Tensor: FakeTensor,
};

globalThis.indexedDB = {
  open: () => {
    const req = {};
    setTimeout(() => {
      req.result = {
        objectStoreNames: { contains: () => true },
        transaction: () => ({
          objectStore: () => ({
            get: () => {
              const r = {};
              setTimeout(() => r.onsuccess?.(), 0);
              return r;
            },
            put: () => {
              const r = {};
              setTimeout(() => r.onsuccess?.(), 0);
              return r;
            },
          }),
        }),
      };
      req.onsuccess?.();
    }, 0);
    return req;
  },
};

const { PiperPlus } = await import("../../src/index.js");

/** Mock Rust WASM: records the language hint of each phonemize call. */
function mockWasmModule(hints) {
  return {
    default: async () => {},
    WasmPhonemizer: class {
      phonemize(_text, language) {
        hints.push(language);
        return {
          phonemeIds: new Int32Array([BOS, PAD, EOS]),
          prosodyFeatures: new Int32Array(9),
          free() {},
        };
      }
      detectLanguage() {
        return "ja";
      }
      getSupportedLanguages() {
        return ["ja", "en", "zh", "es", "fr", "pt"];
      }
      free() {}
    },
  };
}

// `warmup: false`: these tests count the model's runs, and the ORT warmup
// (tested in test-piper-plus-init-integration.js) would add its own.
async function initPiper(config, options = {}) {
  mockConfig = config;
  return PiperPlus.initialize({
    model: "https://example.invalid/model.onnx",
    ort: globalThis.ort,
    showModelNotice: false,
    warmup: false,
    ...options,
  });
}

/** Tokens of the last run's `input`, without PAD / BOS / EOS. */
function lastTokens() {
  const feeds = runs.at(-1);
  return [...feeds.input.data]
    .map(Number)
    .filter((id) => id !== PAD && id !== BOS && id !== EOS)
    .map((id) => ID_TO_TOKEN.get(id));
}

function lastLid() {
  const lid = runs.at(-1).lid;
  return lid === undefined ? undefined : Number(lid.data[0]);
}

/** console.warn calls while `fn` runs. */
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

describe("PiperPlus language codes", () => {
  beforeEach(() => {
    runs = [];
  });

  afterEach(() => {
    runs = [];
  });

  describe("Portuguese dialect codes (pt-dialect-contract [language_codes])", () => {
    it("fixture is not empty", () => {
      assert.ok(EXAMPLES.length > 0);
    });

    for (const [code, dialect] of PT_CODES) {
      it(`synthesize(language: ${code}) feeds the fixture's ${dialect} tokens with lid of pt`, async () => {
        const piper = await initPiper(LATIN_CONFIG);
        try {
          for (const ex of EXAMPLES) {
            await piper.synthesize(ex.word, { language: code });
            assert.deepEqual(lastTokens(), ex[dialect].map(toPua), `${code} / ${ex.word}`);
            assert.equal(lastLid(), PT_ID, `${code} / ${ex.word}: lid`);
            assert.deepEqual(await piper.findDroppedSymbols(ex.word, { language: code }), []);
          }
        } finally {
          piper.dispose();
        }
      });
    }

    for (const [code, dialect] of PT_CODES) {
      it(`synthesizeStreaming / synthesizeSsml (language: ${code}) read ${dialect}`, async () => {
        const piper = await initPiper(LATIN_CONFIG);
        try {
          const ex = EXAMPLES[0];
          await piper.synthesizeStreaming(`${ex.word}.`, { language: code, onChunk: () => {} });
          assert.deepEqual(lastTokens(), ex[dialect].map(toPua), "streaming");
          assert.equal(lastLid(), PT_ID, "streaming lid");
          await piper.synthesizeSsml(`<speak>${ex.word}</speak>`, { language: code });
          assert.deepEqual(lastTokens(), ex[dialect].map(toPua), "ssml");
          assert.equal(lastLid(), PT_ID, "ssml lid");
        } finally {
          piper.dispose();
        }
      });
    }

    it("a 6lang model (Rust WASM G2P) reads pt-PT as European, pt-BR as the WASM's pt", async () => {
      const hints = [];
      const piper = await initPiper(SIX_LANG_CONFIG, {
        wasmLoader: async () => mockWasmModule(hints),
      });
      try {
        for (const ex of EXAMPLES) {
          for (const code of ["pt-PT", "pt-pt"]) {
            await piper.synthesize(ex.word, { language: code });
            assert.deepEqual(lastTokens(), ex.eu.map(toPua), `${code} / ${ex.word}`);
            assert.equal(lastLid(), PT_ID);
          }
        }
        assert.deepEqual(hints, [], "European Portuguese must not reach the WASM's BR phonemizer");
        for (const code of ["pt", "pt-BR", "pt-br"]) {
          await piper.synthesize("noite", { language: code });
          assert.equal(lastLid(), PT_ID);
        }
        assert.deepEqual(hints, ["pt", "pt", "pt"]);
      } finally {
        piper.dispose();
      }
    });

    it("other spellings of the region subtag are not language codes", async () => {
      const piper = await initPiper(LATIN_CONFIG);
      try {
        for (const code of ["PT-pt", "PT", "pt_PT", "Pt-Br"]) {
          await assert.rejects(
            piper.synthesize("noite", { language: code }),
            /unknown-language-code/
          );
        }
      } finally {
        piper.dispose();
      }
    });
  });

  describe("a code not in language_id_map is an error (#1019)", () => {
    const entries = {
      synthesize: (p, language) => p.synthesize("noite", { language }),
      synthesizeStreaming: (p, language) =>
        p.synthesizeStreaming("noite.", { language, onChunk: () => {} }),
      synthesizeSsml: (p, language) => p.synthesizeSsml("<speak>noite</speak>", { language }),
      "synthesize (SSML text)": (p, language) => p.synthesize("<speak>noite</speak>", { language }),
      synthesizeWithVoiceCloning: (p, language) =>
        p.synthesizeWithVoiceCloning("noite", new Float32Array(4).fill(0.5), { language }),
      findDroppedSymbols: (p, language) => p.findDroppedSymbols("noite", { language }),
    };

    for (const [name, call] of Object.entries(entries)) {
      it(`${name} rejects "de" and names it and the codes the model has`, async () => {
        const piper = await initPiper(LATIN_CONFIG);
        try {
          await assert.rejects(call(piper, "de"), (err) => {
            assert.match(err.message, /^piper-plus: language_id: unknown-language-code/);
            assert.match(err.message, /"de"/);
            for (const code of ["en", "es", "fr", "pt", "pt-BR", "pt-PT"]) {
              assert.ok(err.message.includes(code), `${code} in: ${err.message}`);
            }
            return true;
          });
          assert.equal(runs.length, 0, "the model must not run");
        } finally {
          piper.dispose();
        }
      });
    }

    it("pt codes are errors for a model without pt", async () => {
      const piper = await initPiper({ ...LATIN_CONFIG, language_id_map: { en: 0, es: 1 } });
      try {
        for (const code of ["pt", "pt-BR", "pt-PT"]) {
          await assert.rejects(
            piper.synthesize("noite", { language: code }),
            /unknown-language-code/
          );
        }
      } finally {
        piper.dispose();
      }
    });

    it("auto-detection is unchanged", async () => {
      const piper = await initPiper(LATIN_CONFIG);
      try {
        await piper.synthesize("hello");
        assert.equal(lastLid(), 1);
      } finally {
        piper.dispose();
      }
    });
  });

  describe("a model without language_id_map", () => {
    // The real G2P set-up: before, the JS G2P was created with every language,
    // and ja needs an OpenJTalk module that piper-plus never passes, so such
    // a model could not be initialized at all.
    it("initializes without an OpenJTalk module", async () => {
      const piper = await initPiper(BASE_CONFIG);
      try {
        assert.equal(piper.isInitialized, true);
      } finally {
        piper.dispose();
      }
    });

    it("warns once when a language is given and feeds no language id (declared lid = 0)", async () => {
      const piper = await initPiper(BASE_CONFIG);
      try {
        const ex = EXAMPLES[0];
        const warnings = await captureWarnings(async () => {
          await piper.synthesize(ex.word, { language: "pt-PT" });
          assert.deepEqual(lastTokens(), ex.eu.map(toPua));
          assert.equal(lastLid(), 0);
          await piper.synthesize(ex.word, { language: "pt-br" });
          assert.deepEqual(lastTokens(), ex.br.map(toPua));
          assert.equal(lastLid(), 0);
        });
        const languageWarnings = warnings.filter((w) => w.includes("language_id_map"));
        assert.equal(languageWarnings.length, 1, warnings.join("\n"));
        assert.match(languageWarnings[0], /pt-PT/);
      } finally {
        piper.dispose();
      }
    });

    // docs/spec/cli-flag-contract.toml [language_resolution] empty_map:
    // "language_id_map": {} is no map (shared case empty-map-code-en). Before,
    // it was read as a map holding no code, so every code was
    // unknown-language-code with "available: " and nothing after it.
    it("an empty language_id_map is no map: warns once and feeds lid 0", async () => {
      const piper = await initPiper({ ...BASE_CONFIG, language_id_map: {} });
      try {
        const ex = EXAMPLES[0];
        const warnings = await captureWarnings(async () => {
          await piper.synthesize(ex.word, { language: "pt-PT" });
          assert.deepEqual(lastTokens(), ex.eu.map(toPua));
          assert.equal(lastLid(), 0);
          await piper.synthesize(ex.word, { language: "en" });
          assert.equal(lastLid(), 0);
        });
        const languageWarnings = warnings.filter((w) => w.includes("language_id_map"));
        assert.equal(languageWarnings.length, 1, warnings.join("\n"));
        assert.match(languageWarnings[0], /pt-PT/);
      } finally {
        piper.dispose();
      }
    });

    it("does not warn when no language is given", async () => {
      const piper = await initPiper(BASE_CONFIG);
      try {
        const warnings = await captureWarnings(() => piper.synthesize("noite"));
        assert.deepEqual(
          warnings.filter((w) => w.includes("language_id_map")),
          []
        );
      } finally {
        piper.dispose();
      }
    });

    // docs/spec/cli-flag-contract.toml [language_resolution]
    // no_map_unknown_text_code: without a map, a code no G2P of the package
    // reads stops text input with unknown-language-code before inference, at
    // every entry that sends text to the G2P. "Reads" is decided by the
    // code, not by phoneme_type, and the package's G2P takes no combination.
    // Before, the code was warned about and then failed inside the JS G2P
    // ("G2P: language "xx" is not initialised"), or, for an openjtalk model,
    // was ignored and the text read in Japanese.
    describe("a code no G2P reads is unknown-language-code (no_map_unknown_text_code)", () => {
      const entries = {
        synthesize: (p, language) => p.synthesize("noite", { language }),
        synthesizeStreaming: (p, language) =>
          p.synthesizeStreaming("noite.", { language, onChunk: () => {} }),
        synthesizeSsml: (p, language) => p.synthesizeSsml("<speak>noite</speak>", { language }),
        "synthesize (SSML text)": (p, language) =>
          p.synthesize("<speak>noite</speak>", { language }),
        synthesizeWithVoiceCloning: (p, language) =>
          p.synthesizeWithVoiceCloning("noite", new Float32Array(4).fill(0.5), { language }),
        findDroppedSymbols: (p, language) => p.findDroppedSymbols("noite", { language }),
      };
      const models = {
        "no map": [BASE_CONFIG, {}],
        "empty map {}": [{ ...BASE_CONFIG, language_id_map: {} }, {}],
        "openjtalk, no map": [
          { ...BASE_CONFIG, phoneme_type: "openjtalk" },
          { wasmLoader: async () => mockWasmModule([]) },
        ],
      };
      for (const [modelName, [config, options]] of Object.entries(models)) {
        for (const [name, call] of Object.entries(entries)) {
          for (const code of ["xx", "de", "en-es", "ja-en"]) {
            it(`${modelName}: ${name} rejects "${code}" before inference`, async () => {
              const piper = await initPiper(config, options);
              try {
                const warnings = await captureWarnings(async () => {
                  await assert.rejects(call(piper, code), (err) => {
                    assert.match(err.message, /^piper-plus: language_id: unknown-language-code/);
                    assert.ok(err.message.includes(`"${code}"`), err.message);
                    return true;
                  });
                });
                assert.equal(runs.length, 0, "the model must not run");
                assert.deepEqual(
                  warnings.filter((w) => w.includes("language_id_map")),
                  [],
                  "no no_map warning for a refused code"
                );
              } finally {
                piper.dispose();
              }
            });
          }
        }
      }

      it("a code the G2P reads still warns once and goes on after a refused one", async () => {
        const piper = await initPiper(BASE_CONFIG);
        try {
          const warnings = await captureWarnings(async () => {
            await assert.rejects(piper.synthesize("noite", { language: "xx" }));
            await piper.synthesize("noite", { language: "es" });
            assert.equal(lastLid(), 0);
            await piper.synthesize("noite", { language: "pt-br" });
          });
          const languageWarnings = warnings.filter((w) => w.includes("language_id_map"));
          assert.equal(languageWarnings.length, 1, warnings.join("\n"));
          assert.match(languageWarnings[0], /"es"/);
        } finally {
          piper.dispose();
        }
      });
    });

    it("reads Chinese with the JS G2P and refuses Japanese with the reason", async () => {
      const piper = await initPiper(BASE_CONFIG);
      try {
        await piper.synthesize("你好");
        assert.equal(runs.length, 1, "Chinese text is synthesized");
        // No language id without the map; the declared lid is fed as 0.
        assert.equal(lastLid(), 0);
        for (const call of [
          () => piper.synthesize("こんにちは"),
          () => piper.synthesize("こんにちは", { language: "ja" }),
        ]) {
          await assert.rejects(call(), (err) => {
            assert.match(err.message, /Cannot synthesize "ja"/);
            assert.match(err.message, /language_id_map/);
            return true;
          });
        }
        assert.equal(runs.length, 1, "the model must not run for Japanese");
      } finally {
        piper.dispose();
      }
    });
  });

  describe('language "" is no language (rule 8)', () => {
    const entries = {
      synthesize: (p, text, language) => p.synthesize(text, { language }),
      synthesizeStreaming: (p, text, language) =>
        p.synthesizeStreaming(`${text}.`, { language, onChunk: () => {} }),
      synthesizeSsml: (p, text, language) =>
        p.synthesizeSsml(`<speak>${text}</speak>`, { language }),
    };

    for (const [name, call] of Object.entries(entries)) {
      it(`${name}: "" reads like an omitted language`, async () => {
        for (const config of [LATIN_CONFIG, BASE_CONFIG]) {
          const piper = await initPiper(config);
          try {
            const warnings = await captureWarnings(async () => {
              await call(piper, "noite", undefined);
              const auto = { tokens: lastTokens(), lid: lastLid() };
              await call(piper, "noite", "");
              assert.deepEqual(lastTokens(), auto.tokens, name);
              assert.equal(lastLid(), auto.lid, name);
            });
            assert.deepEqual(
              warnings.filter((w) => w.includes("language_id_map")),
              [],
              `${name}: no warning for ""`
            );
          } finally {
            piper.dispose();
          }
        }
      });
    }

    it('a 6lang model (Rust WASM G2P) detects the language for ""', async () => {
      const hints = [];
      const piper = await initPiper(SIX_LANG_CONFIG, {
        wasmLoader: async () => mockWasmModule(hints),
      });
      try {
        await piper.synthesize("こんにちは", { language: "" });
        await piper.synthesize("こんにちは");
        assert.deepEqual(hints, ["ja", "ja"]);
        assert.equal(lastLid(), 0);
      } finally {
        piper.dispose();
      }
    });
  });

  describe("combined codes are not language codes (rule 9)", () => {
    for (const code of ["en-es", "es-pt-PT", "ja-en", "pt-PT-es"]) {
      it(`"${code}" is unknown-language-code at every entry, even when each part is in the map`, async () => {
        const piper = await initPiper(LATIN_CONFIG);
        try {
          for (const call of [
            () => piper.synthesize("noite", { language: code }),
            () => piper.synthesizeStreaming("noite.", { language: code, onChunk: () => {} }),
            () => piper.synthesizeSsml("<speak>noite</speak>", { language: code }),
          ]) {
            await assert.rejects(call(), new RegExp(`unknown-language-code \\("${code}"`));
          }
          assert.equal(runs.length, 0);
        } finally {
          piper.dispose();
        }
      });
    }
  });

  describe("the Rust WASM G2P refusing a language (#1019)", () => {
    /** A WASM that refuses `es` as the current build refuses codes outside the map. */
    function refusingWasmModule(hints) {
      const module = mockWasmModule(hints);
      const Base = module.WasmPhonemizer;
      module.WasmPhonemizer = class extends Base {
        phonemize(text, language) {
          if (language === "es") {
            const err = new Error('language "es" is not in the model\'s language_id_map');
            err.code = "UNSUPPORTED_LANGUAGE";
            throw err;
          }
          return super.phonemize(text, language);
        }
      };
      return module;
    }

    for (const [name, call] of Object.entries({
      synthesize: (p) => p.synthesize("hola", { language: "es" }),
      synthesizeStreaming: (p) =>
        p.synthesizeStreaming("hola.", { language: "es", onChunk: () => {} }),
      synthesizeSsml: (p) => p.synthesizeSsml("<speak>hola</speak>", { language: "es" }),
    })) {
      it(`${name} rejects with the WASM's error and does not read another language`, async () => {
        const hints = [];
        const piper = await initPiper(SIX_LANG_CONFIG, {
          wasmLoader: async () => refusingWasmModule(hints),
        });
        try {
          await assert.rejects(call(piper), (err) => err.code === "UNSUPPORTED_LANGUAGE");
          assert.deepEqual(hints, [], "no other language was read instead");
          assert.equal(runs.length, 0, "the model must not run");
        } finally {
          piper.dispose();
        }
      });
    }
  });
});

process.on("exit", () => {
  globalThis.fetch = _origFetch;
  globalThis.ort = _origOrt;
  globalThis.indexedDB = _origIndexedDB;
});
