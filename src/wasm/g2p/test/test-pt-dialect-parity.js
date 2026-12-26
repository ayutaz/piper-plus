/**
 * Portuguese BR / EU dialect parity (`docs/spec/pt-dialect-contract.toml`).
 *
 * Reads `tests/fixtures/g2p/pt_dialect_parity.json`, the tokens the canonical
 * Python `PortuguesePhonemizer` gives for each word under BR and EU. Every
 * runtime has the same test. The fixture spells the affricates `tʃ` / `dʒ` in
 * IPA; this package holds them as one PUA codepoint, which the EU rules must
 * still treat as a consonant (estilo, altitude).
 *
 * Run: node --test test/test-pt-dialect-parity.js
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { G2P } from "../src/index.js";
import { EuropeanPortugueseG2P, PortugueseG2P } from "../src/pt/index.js";
import { mapToken } from "../src/pua-map.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
// test/ -> g2p/ -> wasm/ -> src/ -> repo
const REPO_ROOT = join(__dirname, "..", "..", "..", "..");
const FIXTURE = JSON.parse(
  readFileSync(join(REPO_ROOT, "tests", "fixtures", "g2p", "pt_dialect_parity.json"), "utf-8")
);

const examples = FIXTURE.test_cases.flatMap((tc) =>
  tc.examples.map((ex) => ({ phenomenon: tc.phenomenon, ...ex }))
);

describe("pt dialect parity: fixture", () => {
  it("is not empty", () => {
    assert.ok(examples.length > 0);
  });
});

for (const [dialect, g2p] of [
  ["br", new PortugueseG2P()],
  ["eu", new EuropeanPortugueseG2P()],
]) {
  describe(`pt dialect parity: ${dialect.toUpperCase()}`, () => {
    for (const ex of examples) {
      it(`${ex.phenomenon} / ${ex.word}`, () => {
        const want = ex[dialect].map(mapToken);
        assert.deepEqual(g2p.phonemizeWithProsody(ex.word).tokens, want);
        // phonemize() has the shape of every language class: { tokens, prosody }.
        assert.deepEqual(g2p.phonemize(ex.word), {
          tokens: want,
          prosody: new Array(want.length).fill(null),
        });
      });
    }
  });
}

describe("pt dialect parity: G2P facade", () => {
  // Every code of the contract's [language_codes]: pt / pt-BR / pt-br read
  // BR and pt-PT / pt-pt read EU, both in G2P.create({ languages }) and in
  // the language option. The result names the canonical code.
  for (const [dialect, language, canonical] of [
    ["br", "pt", "pt"],
    ["br", "pt-BR", "pt"],
    ["br", "pt-br", "pt"],
    ["eu", "pt-PT", "pt-PT"],
    ["eu", "pt-pt", "pt-PT"],
  ]) {
    it(`phonemize / phonemizeWithProsody with language ${language}`, async () => {
      const g2p = await G2P.create({ languages: [language] });
      for (const ex of examples) {
        const want = ex[dialect].map(mapToken);
        const result = g2p.phonemize(ex.word, { language });
        assert.deepEqual(result.tokens, want, ex.word);
        assert.equal(result.language, canonical, ex.word);
        assert.deepEqual(g2p.phonemizeWithProsody(ex.word, { language }).tokens, want, ex.word);
      }
    });
  }

  it("the other dialect's code reads its own dialect on a G2P with both", async () => {
    const g2p = await G2P.create({ languages: ["pt-BR", "pt-pt"] });
    const ex = examples[0];
    assert.deepEqual(g2p.phonemize(ex.word, { language: "pt-br" }).tokens, ex.br.map(mapToken));
    assert.deepEqual(g2p.phonemize(ex.word, { language: "pt-PT" }).tokens, ex.eu.map(mapToken));
  });

  it("other spellings of the region subtag are not language codes", async () => {
    const g2p = await G2P.create({ languages: ["pt", "pt-PT"] });
    for (const language of ["PT-pt", "Pt-Br", "pt_PT"]) {
      assert.throws(() => g2p.phonemize("noite", { language }), /not initialised/, language);
    }
  });
});
