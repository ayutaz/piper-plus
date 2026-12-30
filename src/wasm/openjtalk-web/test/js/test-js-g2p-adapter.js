/**
 * JsG2pAdapter dropped-symbol reporting.
 *
 * The npm package depends on `@piper-plus/g2p` by semver range, so a consumer
 * can get a release whose encode() predates `droppedSymbols` (0.4.2 and
 * earlier). findDroppedSymbols() then threw for every JS G2P language, which
 * broke the zero-shot demo only in the installed-tarball run of CI. The
 * adapter works the symbols out itself, so this must hold for both shapes.
 *
 * Run: node --test test/js/test-js-g2p-adapter.js
 */

import { strict as assert } from "node:assert";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import { PUA_MAP } from "@piper-plus/g2p";
import { JsG2pAdapter } from "../../src/phonemizer/js-g2p-adapter.js";

// test/js/ -> openjtalk-web/ -> wasm/ -> src/ -> repo
const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "..", "..");

const PHONEME_ID_MAP = {
  _: [0],
  "^": [1],
  $: [2],
  h: [3],
  a: [4],
  [PUA_MAP["tʃ"]]: [5],
};

// The public surface of @piper-plus/g2p 0.4.2: encode() has no
// droppedSymbols, phonemizeWithProsody() returns the tokens.
function g2pLike042(tokens) {
  return {
    phonemizeWithProsody: () => ({ tokens, prosody: tokens.map(() => null), language: "en" }),
    encode: () => ({ phonemeIds: [1, 3, 0, 2], prosodyFlat: null }),
    dispose() {},
  };
}

describe("JsG2pAdapter droppedSymbols", () => {
  it("reports symbols missing from the map with a g2p that predates droppedSymbols", () => {
    const adapter = new JsG2pAdapter(g2pLike042(["h", "ɥ", "a", "ɥ", "ã"]), PHONEME_ID_MAP, ["en"]);
    const { phonemeIds, droppedSymbols } = adapter.encode("ignored", "en");
    assert.deepEqual(droppedSymbols, ["ɥ", "ã"]);
    assert.deepEqual(phonemeIds, [1, 3, 0, 2]);
  });

  it("treats a token whose PUA form is in the map as known", () => {
    const adapter = new JsG2pAdapter(g2pLike042(["tʃ", "a"]), PHONEME_ID_MAP, ["en"]);
    assert.deepEqual(adapter.encode("ignored", "en").droppedSymbols, []);
  });

  it("uses the g2p's own report when it has one", () => {
    const g2p = {
      ...g2pLike042(["h"]),
      encode: () => ({ phonemeIds: [1, 2], prosodyFlat: null, droppedSymbols: ["ʁ"] }),
    };
    const adapter = new JsG2pAdapter(g2p, PHONEME_ID_MAP, ["fr"]);
    assert.deepEqual(adapter.encode("ignored", "fr").droppedSymbols, ["ʁ"]);
  });

  it("matches the real G2P for English", async () => {
    const adapter = await JsG2pAdapter.create(["en"], PHONEME_ID_MAP);
    try {
      const { droppedSymbols } = adapter.encode("Hello world", "en");
      assert.ok(droppedSymbols.includes(" "), droppedSymbols.join(" "));
      assert.ok(!droppedSymbols.includes("h"), droppedSymbols.join(" "));
    } finally {
      adapter.dispose();
    }
  });
});

// The texts, ids and prosody rows the training side writes for a
// multilingual model (tests/fixtures/g2p/text_prosody_cases.json, made by the
// training-side Python G2P). The package reads Portuguese with this adapter
// when the model has no ja/zh (no Rust WASM G2P) and for pt-PT always, so the
// adapter must give the training ids and A1/A2/A3 rows. The pt cases pin the
// stress (A2) of falling diphthongs and hiatuses.
describe("JsG2pAdapter text -> ids and prosody rows of the training side", () => {
  const FIXTURE = JSON.parse(
    readFileSync(join(REPO_ROOT, "tests", "fixtures", "g2p", "text_prosody_cases.json"), "utf8")
  );
  const config = FIXTURE.configs.multilingual6;
  const cases = FIXTURE.cases.filter((c) => c.config === "multilingual6" && c.language === "pt");

  it("has Portuguese cases", () => {
    assert.ok(cases.length >= 2, `only ${cases.length} pt cases`);
  });

  for (const c of cases) {
    it(`[pt] ${JSON.stringify(c.text)}`, async () => {
      const adapter = await JsG2pAdapter.create(["pt"], config.phoneme_id_map);
      try {
        const { phonemeIds, prosodyFeatures } = adapter.encode(c.text, "pt");
        assert.deepEqual(Array.from(phonemeIds), c.phoneme_ids, "phoneme_ids");
        assert.deepEqual(prosodyFeatures, c.prosody_features, "prosody_features");
      } finally {
        adapter.dispose();
      }
    });
  }
});
