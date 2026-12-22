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
 *   language is given and goes on without `lid`; it does not warn when none
 *   is given.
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

import { G2P, PUA_MAP } from "@piper-plus/g2p";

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

async function initPiper(config, options = {}) {
  mockConfig = config;
  return PiperPlus.initialize({
    model: "https://example.invalid/model.onnx",
    ort: globalThis.ort,
    showModelNotice: false,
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
    // Without language_id_map the JS G2P is created with every language, and
    // ja needs an OpenJTalk module that Node does not have. Leave out the
    // languages that need one; pt and pt-PT are what these tests read.
    const origCreate = G2P.create;
    beforeEach(() => {
      G2P.create = (opts) =>
        origCreate.call(G2P, {
          ...opts,
          languages: opts.languages ?? ["en", "es", "fr", "pt", "pt-PT", "sv"],
        });
    });
    afterEach(() => {
      G2P.create = origCreate;
    });

    it("warns once when a language is given and feeds no lid", async () => {
      const piper = await initPiper(BASE_CONFIG);
      try {
        const ex = EXAMPLES[0];
        const warnings = await captureWarnings(async () => {
          await piper.synthesize(ex.word, { language: "pt-PT" });
          assert.deepEqual(lastTokens(), ex.eu.map(toPua));
          assert.equal(lastLid(), undefined);
          await piper.synthesize(ex.word, { language: "pt-br" });
          assert.deepEqual(lastTokens(), ex.br.map(toPua));
          assert.equal(lastLid(), undefined);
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
  });
});

process.on("exit", () => {
  globalThis.fetch = _origFetch;
  globalThis.ort = _origOrt;
  globalThis.indexedDB = _origIndexedDB;
});
