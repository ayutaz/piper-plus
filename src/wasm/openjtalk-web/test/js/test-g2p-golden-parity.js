/**
 * G2P golden parity for the `piper-plus` npm package (runtime "wasm").
 *
 * Compares the phonemes a browser user gets from `piper-plus` with
 * `tests/fixtures/g2p/phoneme_test_cases_golden.json`, which Python's
 * `MultilingualPhonemizer` generates with the case language as the Latin
 * default.
 *
 * What is compared is the browser path itself: `PiperPlus.initialize()` with
 * a model whose `language_id_map` holds all eight languages, the Rust WASM G2P
 * loaded from `dist/rust-wasm/` by its default URL, the pinyin dictionaries
 * fetched from `assets/`, and then `_textToPhonemeIds(text, language)` -- the
 * call `synthesize({ language })` makes before inference. Only `fetch` (served
 * from the package files on disk) and the ONNX session are stand-ins. With
 * such a model the package routes `en` to the JS G2P (`@piper-plus/g2p`) and
 * the other languages to the Rust WASM G2P; the routing is asserted below so
 * the record in `known_divergences.json` keeps describing the same code. The
 * zh cases with digits ("0", "100", "123") also check that the Rust WASM gets
 * the CMU dictionary of `@piper-plus/g2p` for the English segment it splits
 * out of Chinese text, instead of reading it digit by digit (#847).
 *
 * The output is phoneme IDs, so the test gives every phoneme its own ID and
 * reads the tokens back from the IDs between the PAD separators. The IDs are
 * where both G2Ps apply the PUA encoding, so multi-codepoint phonemes (rr, tʃ,
 * tone3) are one PUA character here and spelled out in the golden. Only the
 * golden side is mapped with `pua.json`, so output that forgets the PUA
 * encoding still fails.
 *
 * Cases known to differ are listed in `tests/fixtures/g2p/known_divergences.json`
 * for the `wasm` runtime. A difference that is not listed fails, and so does a
 * listed case that now matches, so the list shrinks as the linked issues are
 * fixed. English words that must never phonemize to nothing are listed in
 * `tests/fixtures/g2p/english_no_drop_words.json` and follow the same rule.
 *
 * Nothing is skipped: a missing WASM build, a missing dictionary or an empty
 * comparison fails. Build the WASM first with `npm run build:wasm:multilingual`
 * (CI: the `npm-package-tests` job of ci.yml). Japanese needs the OpenJTalk
 * dictionary, and Korean lacks some of g2pk2's sound changes (see
 * docs/design/g2p-golden-parity-across-runtimes-2026-10-23.md), so both are left out.
 *
 * Run: node --test test/js/test-g2p-golden-parity.js
 */

import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { PiperPlus } from "../../src/index.js";
import { RustWasmAdapter } from "../../src/phonemizer/rust-wasm-adapter.js";
import { JsG2pAdapter } from "../../src/phonemizer/js-g2p-adapter.js";

const RUNTIME = "wasm";
const LANGUAGES = ["en", "es", "fr", "pt", "sv", "zh"];
/** Which phonemizer the package uses for each compared language. */
const EXPECTED_ROUTING = {
  en: JsG2pAdapter,
  es: RustWasmAdapter,
  fr: RustWasmAdapter,
  pt: RustWasmAdapter,
  sv: RustWasmAdapter,
  zh: RustWasmAdapter,
};
const NOT_SPOKEN = new Set(["_", " ", ".", ",", "!", "?", ";", ":", "'", '"', "-"]);

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, "..", "..", "..", "..", "..");
const WASM_DIR = join(__dirname, "..", "..", "dist", "rust-wasm");

function loadJson(relative) {
  return JSON.parse(readFileSync(join(REPO_ROOT, relative), "utf-8"));
}

/** Maps the golden spelling of multi-codepoint phonemes to their PUA character. */
function puaTable() {
  const doc = loadJson("src/python/g2p/piper_plus_g2p/data/pua.json");
  return new Map(
    doc.entries.map((e) => [e.token, String.fromCodePoint(parseInt(e.codepoint, 16))])
  );
}

/**
 * Tokens are joined with one space; a word boundary token " " therefore
 * appears as three spaces (two empty parts when split).
 */
function splitPhonemes(s) {
  const tokens = [];
  if (!s) {
    return tokens;
  }
  let emptyParts = 0;
  for (const part of s.split(" ")) {
    if (part) {
      emptyParts = 0;
      tokens.push(part);
    } else if (++emptyParts === 2) {
      emptyParts = 0;
      tokens.push(" ");
    }
  }
  return tokens;
}

/**
 * A phoneme_id_map with one ID per character, wide enough that neither G2P
 * drops a symbol it emits (both skip symbols missing from the map).
 */
function buildIdMap(pua) {
  const map = { _: [0], "^": [1], $: [2] };
  const symbols = new Map([
    [0, "_"],
    [1, "^"],
    [2, "$"],
  ]);
  const add = (ch) => {
    if (!(ch in map)) {
      map[ch] = [symbols.size];
      symbols.set(symbols.size, ch);
    }
  };
  const ranges = [
    [0x20, 0x7e], // ASCII
    [0xa0, 0x36f], // Latin-1, Latin Extended, IPA, modifiers, combining marks
    [0x370, 0x3ff], // Greek (θ, β, χ)
    [0x1d00, 0x1dbf], // Phonetic extensions
    [0x2000, 0x206f], // General punctuation
    [0x3000, 0x303f], // CJK punctuation
    [0x4e00, 0x9fff], // CJK ideographs (character-level fallback)
    [0xe000, 0xe0ff], // PUA phonemes
    [0xff00, 0xffef], // Fullwidth forms
  ];
  for (const [first, last] of ranges) {
    for (let cp = first; cp <= last; cp++) {
      add(String.fromCodePoint(cp));
    }
  }
  for (const ch of pua.values()) {
    add(ch);
  }
  return { map, symbols };
}

/**
 * Read the tokens back from `BOS PAD (id PAD)* EOS`, the training layout both
 * encoders write (Issue #1069). Every symbol has one ID here, so each ID is
 * one token. The pause `_` is PAD itself and gets no PAD after it, so a PAD
 * that does not follow an ID is a pause. A dropped symbol leaves no ID.
 */
function decodeIds(phonemeIds, symbols) {
  const tokens = [];
  let afterId = false;
  for (const id of phonemeIds.slice(2, -1)) {
    if (id !== 0) {
      tokens.push(symbols.get(id) ?? `<${id}>`);
      afterId = true;
    } else if (afterId) {
      afterId = false;
    } else {
      tokens.push("_");
    }
  }
  return tokens;
}

/** Spells PUA characters as the golden does, for readable failure messages. */
function spell(tokens) {
  return tokens.map((t) => PUA_SPELLING.get(t) ?? t).join(" ");
}

function listsRuntime(entry) {
  return Array.isArray(entry.runtimes) && entry.runtimes.includes(RUNTIME);
}

// ---------------------------------------------------------------------------
// Browser stand-ins: package files served from disk, a fake ONNX session.
// ---------------------------------------------------------------------------

const MODEL_URL = "https://golden-parity.invalid/model.onnx";
const PUA = puaTable();
const PUA_SPELLING = new Map([...PUA].map(([token, ch]) => [ch, token]));
const ID_MAP = buildIdMap(PUA);
const CONFIG = {
  audio: { sample_rate: 22050 },
  inference: { noise_scale: 0.667, length_scale: 1.0, noise_w: 0.8 },
  phoneme_type: "multilingual",
  num_speakers: 1,
  num_languages: 8,
  // extended_language_id_map (Python id_maps.py): the 8-language layout.
  language_id_map: { ja: 0, en: 1, zh: 2, es: 3, fr: 4, pt: 5, sv: 6, ko: 7 },
  phoneme_id_map: ID_MAP.map,
};

// The training-layout check uses the real 6-language test model config.
const LAYOUT_FIXTURE = loadJson("tests/fixtures/g2p/encode_training_layout.json");
const LAYOUT_CONFIG = loadJson(LAYOUT_FIXTURE.phoneme_id_map);
const LAYOUT_MODEL_URL = "https://training-layout.invalid/model.onnx";

// The openjtalk check uses the single-language openjtalk config of the
// Python fixtures and the ids the Python runtime writes with it.
const OPENJTALK_IDS = loadJson("tests/fixtures/g2p/ja_openjtalk_runtime_ids.json");
const OPENJTALK_CONFIG = loadJson("tests/fixtures/preprocess/legacy_paths_golden.json").cases.ja
  .config;
const OPENJTALK_MODEL_URL = "https://openjtalk-layout.invalid/model.onnx";

async function servePackageFiles(input) {
  const url = new URL(typeof input === "object" && input.url ? input.url : String(input));
  if (url.href === `${MODEL_URL}.json`) {
    return new globalThis.Response(JSON.stringify(CONFIG), {
      headers: { "content-type": "application/json" },
    });
  }
  if (url.href === `${LAYOUT_MODEL_URL}.json`) {
    return new globalThis.Response(JSON.stringify(LAYOUT_CONFIG), {
      headers: { "content-type": "application/json" },
    });
  }
  if (url.href === `${OPENJTALK_MODEL_URL}.json`) {
    return new globalThis.Response(JSON.stringify(OPENJTALK_CONFIG), {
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
  throw new Error(`unexpected fetch in G2P golden parity test: ${url.href}`);
}

// The fake session has no run(): these tests only phonemize, so they pass
// `warmup: false` to initialize().
const fakeOrt = {
  InferenceSession: {
    create: async () => ({
      inputNames: ["input", "input_lengths", "scales", "lid"],
      outputNames: ["output"],
      release: async () => {},
    }),
  },
  Tensor: class {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  },
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe(`G2P golden parity: piper-plus npm (runtime "${RUNTIME}")`, () => {
  let piper;
  const warnings = [];
  const origFetch = globalThis.fetch;
  const origWarn = console.warn;

  before(async () => {
    assert.ok(
      existsSync(join(WASM_DIR, "piper_plus_wasm.js")) &&
        existsSync(join(WASM_DIR, "piper_plus_wasm_bg.wasm")),
      `Rust WASM G2P is not built in ${WASM_DIR}; run npm run build:wasm:multilingual`
    );
    globalThis.fetch = servePackageFiles;
    console.warn = (...args) => warnings.push(args.join(" "));
    try {
      piper = await PiperPlus.initialize({ model: MODEL_URL, ort: fakeOrt, warmup: false });
    } finally {
      console.warn = origWarn;
    }
  });

  after(() => {
    globalThis.fetch = origFetch;
    piper?.dispose();
  });

  it("loads the Rust WASM G2P and the pinyin dictionaries without warnings", () => {
    assert.deepEqual(warnings, []);
    assert.equal(piper._unavailableLanguages.size, 0);
  });

  it("routes each compared language to the expected phonemizer", () => {
    for (const [language, adapter] of Object.entries(EXPECTED_ROUTING)) {
      const phonemizer = piper._phonemizer._phonemizers.get(language);
      assert.ok(
        phonemizer instanceof adapter,
        `${language} is phonemized by ${phonemizer?.constructor?.name}, not ${adapter.name}`
      );
    }
  });

  async function phonemize(text, language) {
    const { phonemeIds } = await piper._textToPhonemeIds(text, language);
    return decodeIds(phonemeIds, ID_MAP.symbols);
  }

  it("matches the Python golden except the cases in known_divergences.json", async () => {
    const registry = loadJson("tests/fixtures/g2p/known_divergences.json");
    const golden = loadJson("tests/fixtures/g2p/phoneme_test_cases_golden.json");
    const known = new Set(
      registry.divergences.filter(listsRuntime).map((e) => JSON.stringify([e.language, e.input]))
    );

    let verified = 0;
    let knownCount = 0;
    const failures = [];
    for (const c of golden.test_cases) {
      if (!LANGUAGES.includes(c.language)) {
        continue;
      }
      const expected = splitPhonemes(c.expected_phonemes).map((t) => PUA.get(t) ?? t);
      let actual = null;
      let error = null;
      try {
        actual = await phonemize(c.input, c.language);
      } catch (e) {
        error = e;
      }
      const matches = actual !== null && JSON.stringify(expected) === JSON.stringify(actual);
      verified++;

      const label = `[${c.language}] ${JSON.stringify(c.input)}`;
      const listed = known.has(JSON.stringify([c.language, c.input]));
      if (matches && listed) {
        failures.push(`${label} now matches; remove it from known_divergences.json`);
      } else if (!matches && listed) {
        knownCount++;
      } else if (!matches) {
        const got = error ? `(phonemize failed: ${error.message})` : spell(actual);
        failures.push(`${label}\n  expected: ${c.expected_phonemes}\n  actual:   ${got}`);
      }
    }

    assert.ok(verified > 0, "no golden case compared");
    assert.equal(
      failures.length,
      0,
      `${failures.length} failure(s), ${knownCount} known, ${verified} cases:\n${failures.join("\n")}`
    );
  });

  it("does not drop the English words in english_no_drop_words.json", async () => {
    const list = loadJson("tests/fixtures/g2p/english_no_drop_words.json");
    const knownDrops = new Set(list.known_drops.filter(listsRuntime).map((e) => e.word));

    let checked = 0;
    const failures = [];
    for (const word of list.words) {
      let tokens = [];
      try {
        tokens = await phonemize(word, "en");
      } catch {
        tokens = [];
      }
      const spoken = tokens.some((t) => !NOT_SPOKEN.has(t));
      checked++;
      const listed = knownDrops.has(word);
      if (spoken && listed) {
        failures.push(`'${word}' is now spoken; remove it from known_drops`);
      } else if (!spoken && !listed) {
        failures.push(`'${word}' produced no phoneme: '${spell(tokens)}'`);
      }
    }

    assert.ok(checked > 0, "english_no_drop_words.json has no words");
    assert.equal(failures.length, 0, failures.join("\n"));
  });
});

/**
 * Issue #1069: the IDs the package gives the model are the IDs the training
 * side wrote. `tests/fixtures/g2p/encode_training_layout.json` holds texts and
 * the IDs `_post_process_ids` (prepare_multilingual_dataset.py) wrote for
 * them with the real 6-language phoneme_id_map
 * (src/python/tests/test_encode_training_layout_fixture.py checks them):
 * `BOS, PAD, (id, PAD)..., EOS`, one PAD for a pause. With that model the
 * package sends en to the JS G2P and zh/es/fr/pt to the Rust WASM G2P, so
 * both encoders are compared. Japanese needs the OpenJTalk dictionary and is
 * compared by the piper-plus-wasm crate tests instead.
 */
describe("training layout: piper-plus npm text -> phoneme IDs (Issue #1069)", () => {
  let piper;
  const origFetch = globalThis.fetch;

  before(async () => {
    globalThis.fetch = servePackageFiles;
    piper = await PiperPlus.initialize({ model: LAYOUT_MODEL_URL, ort: fakeOrt, warmup: false });
  });

  after(() => {
    globalThis.fetch = origFetch;
    piper?.dispose();
  });

  it("routes en to the JS G2P and zh/es/fr/pt to the Rust WASM G2P", () => {
    const routing = { en: JsG2pAdapter, zh: RustWasmAdapter, es: RustWasmAdapter };
    for (const [language, adapter] of Object.entries(routing)) {
      assert.ok(piper._phonemizer._phonemizers.get(language) instanceof adapter, language);
    }
  });

  it("writes the training IDs for the fixture texts", async () => {
    let compared = 0;
    for (const c of LAYOUT_FIXTURE.cases) {
      if (c.text === null || c.language === "ja") {
        continue;
      }
      const { phonemeIds } = await piper._textToPhonemeIds(c.text, c.language);
      assert.deepEqual(Array.from(phonemeIds), c.expected_ids, `[${c.language}] ${c.text}`);
      compared++;
    }
    assert.ok(compared >= 5, `only ${compared} fixture texts compared`);
  });
});

/**
 * A config with `phoneme_type: "openjtalk"` (Issue #1082): the package reads
 * every text with the Japanese phonemizer of the Rust WASM G2P, whatever
 * language the caller names, and writes the openjtalk layout `BOS, id...,
 * EOS` with no PAD, as the Python runtime does (`PiperVoice.phonemize` ->
 * `phonemes_to_ids`). The expected ids and prosody rows are those of
 * tests/fixtures/g2p/ja_openjtalk_runtime_ids.json, one per sentence.
 *
 * The sentences in JA_G2P_DIVERGENCES differ in the G2P itself: the Rust
 * Japanese phonemizer (jpreprocess) places accents and reads numbers, pauses
 * and fillers unlike pyopenjtalk-plus. The layout of those sentences is
 * checked on the Python phonemes by the piper-plus-wasm crate test
 * `test_openjtalk_layout_matches_the_python_runtime`, which lists the same
 * sentences in `test_openjtalk_ids_match_the_python_runtime`.
 */
const JA_G2P_DIVERGENCES = new Set([
  "今日はいい天気ですね、散歩に行きましょう。",
  "そうなんですか…",
  "3度",
  "2026年12月18日、気温は-3度でした。",
  "ギットハブ",
  "ゴーゲンゴ入門",
  "apiキー",
  "こんにちは こんにちは",
  "数字は 1、 2、 3 です。",
]);

describe("phoneme_type openjtalk: piper-plus npm text -> phoneme IDs (Issue #1082)", () => {
  let piper;
  const origFetch = globalThis.fetch;

  before(async () => {
    assert.equal(OPENJTALK_CONFIG.phoneme_type, "openjtalk");
    globalThis.fetch = servePackageFiles;
    piper = await PiperPlus.initialize({ model: OPENJTALK_MODEL_URL, ort: fakeOrt });
  });

  after(() => {
    globalThis.fetch = origFetch;
    piper?.dispose();
  });

  it("routes every language to the Rust WASM Japanese phonemizer", () => {
    assert.equal(piper.phonemeType, "openjtalk");
    assert.deepEqual(piper._phonemizer.supportedLanguages, ["ja"]);
    assert.ok(piper._phonemizer._phonemizers.get("ja") instanceof RustWasmAdapter);
    for (const text of ["hello", "你好", "こんにちは"]) {
      assert.equal(piper._detectLanguage(text), "ja", text);
    }
  });

  it("writes the Python runtime's ids and prosody for the fixture sentences", async () => {
    let compared = 0;
    for (const c of OPENJTALK_IDS.cases) {
      for (const sentence of c.sentences) {
        if (JA_G2P_DIVERGENCES.has(sentence.text)) {
          continue;
        }
        // "en" and "zh" must not pick another phonemizer.
        for (const language of [undefined, "en", "zh"]) {
          const { phonemeIds, prosodyFeatures } = await piper._textToPhonemeIds(
            sentence.text,
            language
          );
          const label = `${sentence.text} (language ${language})`;
          assert.deepEqual(Array.from(phonemeIds), sentence.phoneme_ids, label);
          assert.deepEqual(
            prosodyFeatures.map((row) => Array.from(row)),
            sentence.prosody,
            label
          );
        }
        compared++;
      }
    }
    assert.ok(compared >= 8, `only ${compared} fixture sentences compared`);
  });
});
