/**
 * Stress (A2) placement on Portuguese diphthongs and hiatuses.
 *
 * The word lists are those of the canonical Python test
 * `src/python/g2p/tests/test_portuguese_diphthong_stress.py`, whose expected
 * values come from Portuguese syllabification and stress rules:
 *
 * - A falling diphthong (vowel + unstressed `i`/`u`, and the nasal
 *   `ãe`/`ão`/`õe`) is one syllable whose nucleus is the first vowel, so the
 *   stress mark goes on the first vowel: `mais` -> m **a** i s.
 * - `iu`/`ui` are falling diphthongs too (`partiu`, `fui`); in `caiu` the `i`
 *   starts the `iu` diphthong and is in hiatus with the `a` before it.
 * - `i`/`u` stay in hiatus when accented (`país`), before `nh` (`rainha`),
 *   before a nasal coda (`ainda`, `ruim`) and before an `l`/`r`/`z` coda
 *   (`Raul`, `cair`, `juiz`).
 * - An acute or circumflex accent marks the stress even when a later
 *   syllable carries a tilde (`órgão`).
 * - Rising sequences (`dia`) are two syllables.
 *
 * The phoneme lists pin that moving the stress mark does not change the
 * phonemes. They spell the affricates `tʃ` / `dʒ` in IPA; this package holds
 * them as one PUA codepoint.
 *
 * The words go through the public `G2P` API with every Portuguese code of
 * docs/spec/pt-dialect-contract.toml [language_codes].
 *
 * Run: node --test test/test-pt-diphthong-stress.js
 */

import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";

import { G2P } from "../src/index.js";
import { mapToken } from "../src/pua-map.js";

// [word, BR phonemes, index of the phoneme that carries A2=2]
const BR_CASES = [
  // falling oral diphthongs, oxytone by the default rule
  ["mais", ["m", "a", "i", "s"], 1],
  ["pai", ["p", "a", "i"], 1],
  ["teu", ["t", "e", "u"], 1],
  ["meu", ["m", "e", "u"], 1],
  ["sei", ["s", "e", "i"], 1],
  ["foi", ["f", "o", "i"], 1],
  ["dois", ["d", "o", "i", "s"], 1],
  ["fui", ["f", "u", "i"], 1],
  ["viu", ["v", "i", "u"], 1],
  ["azuis", ["a", "z", "u", "i", "s"], 2],
  ["quais", ["k", "w", "a", "i", "s"], 2],
  ["cantei", ["k", "ã", "t", "e", "i"], 3],
  ["partiu", ["p", "a", "ʁ", "tʃ", "i", "u"], 4],
  ["falou", ["f", "a", "l", "o"], 3],
  // falling diphthong in the penultimate (paroxytone) syllable
  ["muito", ["m", "u", "i", "t", "u"], 1],
  ["noite", ["n", "o", "i", "tʃ", "i"], 1],
  ["coisa", ["k", "o", "i", "z", "a"], 1],
  ["queijo", ["k", "e", "i", "ʒ", "u"], 1],
  ["praia", ["p", "ʁ", "a", "i", "a"], 2],
  ["saia", ["s", "a", "i", "a"], 1],
  ["ideia", ["i", "d", "e", "i", "a"], 2],
  ["Europa", ["e", "u", "ɾ", "o", "p", "a"], 3],
  // accented first vowel of a falling diphthong
  ["céu", ["s", "ɛ", "u"], 1],
  ["chapéu", ["ʃ", "a", "p", "ɛ", "u"], 3],
  ["herói", ["e", "ɾ", "ɔ", "i"], 2],
  // nasal diphthongs
  ["mãe", ["m", "ã", "i"], 1],
  ["pão", ["p", "ã", "u"], 1],
  ["põe", ["p", "õ", "i"], 1],
  ["órgão", ["ɔ", "ʁ", "ɡ", "ã", "u"], 0],
  // hiatus: accented i/u
  ["país", ["p", "a", "i", "s"], 2],
  ["saída", ["s", "a", "i", "d", "a"], 2],
  ["ruído", ["ʁ", "u", "i", "d", "u"], 2],
  // hiatus without an accent mark
  ["caiu", ["k", "a", "i", "u"], 2],
  ["rainha", ["ʁ", "a", "i", "ɲ", "a"], 2],
  ["ainda", ["a", "ĩ", "d", "a"], 1],
  ["ruim", ["ʁ", "u", "ĩ"], 2],
  ["Raul", ["ʁ", "a", "u", "w"], 2],
  ["cair", ["k", "a", "i", "ʁ"], 2],
  ["juiz", ["ʒ", "u", "i", "z"], 2],
  // rising sequence: two syllables
  ["dia", ["dʒ", "i", "a"], 1],
];

// [word, EU phonemes, index of the phoneme that carries A2=2]
const EU_CASES = [
  ["mais", ["m", "a", "i", "ʃ"], 1],
  ["teu", ["t", "e", "u"], 1],
  ["noite", ["n", "o", "i", "t", "ɨ"], 1],
  ["cantei", ["k", "ã", "t", "e", "i"], 3],
  ["pão", ["p", "ã", "u"], 1],
  ["país", ["p", "a", "i", "ʃ"], 2],
];

const BR_CODES = ["pt", "pt-BR", "pt-br"];
const EU_CODES = ["pt-PT", "pt-pt"];

function stressPositions(prosody) {
  const positions = [];
  prosody.forEach((info, i) => {
    if (info !== null && info.a2 === 2) {
      positions.push(i);
    }
  });
  return positions;
}

function checkWord(g2p, code, [word, phonemes, stress]) {
  const { tokens, prosody } = g2p.phonemizeWithProsody(word, { language: code });
  assert.deepEqual(tokens, phonemes.map(mapToken), `${word} [${code}] phonemes`);
  const got = stressPositions(prosody);
  assert.deepEqual(
    got,
    [stress],
    `${word} [${code}]: A2=2 on ${JSON.stringify(got.map((i) => tokens[i]))}, ` +
      `expected on ${JSON.stringify(tokens[stress])} at ${stress}`
  );
}

describe("Portuguese diphthong stress (A2)", () => {
  let g2p;

  before(async () => {
    g2p = await G2P.create({ languages: ["pt", "pt-PT"] });
  });

  after(() => {
    g2p?.dispose();
  });

  for (const code of BR_CODES) {
    for (const c of BR_CASES) {
      it(`${c[0]} [${code}]: stress on the syllable nucleus`, () => {
        checkWord(g2p, code, c);
      });
    }
  }

  for (const code of EU_CODES) {
    for (const c of EU_CASES) {
      it(`${c[0]} [${code}]: stress on the syllable nucleus`, () => {
        checkWord(g2p, code, c);
      });
    }
  }

  it("one stress per word in a phrase", () => {
    const { tokens, prosody } = g2p.phonemizeWithProsody("Meu pai, mais muito.", {
      language: "pt",
    });
    // prettier-ignore
    assert.deepEqual(tokens, [
      "m", "e", "u", " ",
      "p", "a", "i", ",", " ",
      "m", "a", "i", "s", " ",
      "m", "u", "i", "t", "u", ".",
    ]);
    assert.deepEqual(stressPositions(prosody), [1, 5, 10, 15]);
  });
});
