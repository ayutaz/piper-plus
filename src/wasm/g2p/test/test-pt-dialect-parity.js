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
        const { tokens } = g2p.phonemizeWithProsody(ex.word);
        assert.deepEqual(tokens, ex[dialect].map(mapToken));
      });
    }
  });
}
