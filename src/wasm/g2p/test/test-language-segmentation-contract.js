/**
 * Cross-runtime language segmentation contract (Issue #1095).
 *
 * Loads `test/fixtures/language_segmentation_cases.json`, a byte-for-byte
 * copy of the canonical fixture named in
 * docs/spec/language-segmentation-mirrors.toml (kept in sync by
 * scripts/check_language_segmentation_consistency.py). For every case it
 * builds a `UnicodeLanguageDetector` with `languages` and
 * `{ defaultLatinLanguage: default_latin }`, runs `segmentText(text)`, and
 * checks that the `(language, text)` list equals `expected` exactly.
 *
 * Cases listed under `known_divergences.wasm` must still differ; when one
 * starts to match, the test fails so the entry gets removed (stale check).
 *
 * The sister tests in Python / Rust×2 / Go / C++ / C# read the same cases.
 *
 * Run: node --test test/test-language-segmentation-contract.js
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { UnicodeLanguageDetector } from "../src/detect.js";

const RUNTIME = "wasm";
const __dirname = dirname(fileURLToPath(import.meta.url));
const FIXTURE_PATH = join(__dirname, "fixtures", "language_segmentation_cases.json");
const FIXTURE = JSON.parse(readFileSync(FIXTURE_PATH, "utf-8"));

/** @param {{ languages: string[], default_latin: string, text: string }} c */
function segment(c) {
  const detector = new UnicodeLanguageDetector(c.languages, {
    defaultLatinLanguage: c.default_latin,
  });
  return detector.segmentText(c.text).map((s) => ({ language: s.language, text: s.text }));
}

function divergences() {
  return (FIXTURE.known_divergences ?? {})[RUNTIME] ?? {};
}

describe("language_segmentation_cases.json fixture (cross-runtime)", () => {
  it("has schema_version 1 and a non-empty `cases` array", () => {
    assert.equal(FIXTURE.schema_version, 1, "unexpected schema_version");
    assert.ok(Array.isArray(FIXTURE.cases), "fixture must have a `cases` array");
    assert.ok(FIXTURE.cases.length > 0, "fixture `cases` must not be empty");
  });

  it("names only existing case ids in known_divergences.wasm", () => {
    const ids = new Set(FIXTURE.cases.map((c) => c.id));
    const unknown = Object.keys(divergences()).filter((id) => !ids.has(id));
    assert.deepEqual(unknown, [], "known_divergences.wasm names case ids that do not exist");
  });

  it("segments every case exactly as `expected`", () => {
    const known = divergences();
    const failures = [];
    let checked = 0;
    for (const c of FIXTURE.cases) {
      const actual = segment(c);
      const matches = JSON.stringify(actual) === JSON.stringify(c.expected);
      if (Object.hasOwn(known, c.id)) {
        if (matches) {
          failures.push(
            `[${c.id}] now matches expected; remove it from known_divergences.${RUNTIME} ` +
              `(reason was: ${known[c.id]})`
          );
        }
        continue;
      }
      checked += 1;
      if (!matches) {
        failures.push(
          `[${c.id}] text=${JSON.stringify(c.text)} languages=${JSON.stringify(c.languages)} ` +
            `default_latin=${c.default_latin}\n` +
            `    expected=${JSON.stringify(c.expected)}\n` +
            `    actual  =${JSON.stringify(actual)}`
        );
      }
    }
    assert.ok(checked > 0, "no case was checked");
    assert.equal(
      failures.length,
      0,
      `${failures.length} language segmentation case(s) failed:\n${failures.join("\n")}`
    );
  });
});
