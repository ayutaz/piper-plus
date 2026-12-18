/**
 * JSONL `prosody_features` in the Node CLI bin (Issue #1086).
 *
 * Contract: docs/spec/inference-input-contract.toml [prosody_features.jsonl].
 * Parser cases: tests/fixtures/phoneme_input/jsonl_prosody_cases.json, read
 * here directly (every valid and invalid case runs, none are copied by hand).
 * CLI lines: tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl.
 *
 * Regression focus: bin/piper-cli.js ignored the field and fed zeros, so a
 * JSONL line with prosody produced the same audio as one without it, and a
 * malformed field was accepted silently.
 */

import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import {
  PROSODY_ERROR_PREFIX,
  parseJsonlProsodyFeatures,
  prosodyFeedData,
} from "../../src/jsonl-prosody.js";
import { padPhonemeIds } from "../../src/short-text.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, "..", "..", "..", "..", "..");
const CASES = JSON.parse(
  readFileSync(
    join(REPO_ROOT, "tests", "fixtures", "phoneme_input", "jsonl_prosody_cases.json"),
    "utf8"
  )
);
const CLI_JSONL = join(
  REPO_ROOT,
  "tests",
  "fixtures",
  "audio-corpus",
  "parity",
  "prosody_phoneme_ids.jsonl"
);
const BIN = join(__dirname, "..", "..", "bin", "piper-cli.js");
const MODEL = join(REPO_ROOT, "test", "models", "multilingual-test-medium.onnx");
const MODEL_CONFIG = `${MODEL}.json`;

function parseLine(line) {
  const entry = JSON.parse(line);
  return parseJsonlProsodyFeatures(entry.prosody_features, entry.phoneme_ids.length);
}

describe("JSONL prosody_features parser (jsonl_prosody_cases.json)", () => {
  it("the fixture has valid and invalid cases", () => {
    assert.ok(CASES.valid.length > 0);
    assert.ok(CASES.invalid.length > 0);
  });

  for (const testCase of CASES.valid) {
    it(`valid: ${testCase.name}`, () => {
      assert.deepEqual(parseLine(testCase.line), testCase.expected);
    });
  }

  for (const testCase of CASES.invalid) {
    it(`invalid: ${testCase.name} -> ${testCase.error_code}`, () => {
      assert.throws(
        () => parseLine(testCase.line),
        (err) => {
          assert.ok(err instanceof Error);
          assert.equal(err.code, testCase.error_code);
          assert.ok(
            err.message.startsWith(PROSODY_ERROR_PREFIX),
            `message lacks the prefix: ${err.message}`
          );
          assert.ok(
            err.message.includes(testCase.error_code),
            `message lacks the code: ${err.message}`
          );
          return true;
        }
      );
    });
  }
});

describe("JSONL prosody_features parser: values JSON can carry beyond the fixture", () => {
  const ids = [1, 3, 2];

  it("booleans are not integers", () => {
    assert.throws(() => parseJsonlProsodyFeatures([null, [true, 0, 0], null], ids.length), {
      code: "invalid-element",
    });
    assert.throws(
      () => parseJsonlProsodyFeatures([null, { a1: 0, a2: false, a3: 0 }, null], ids.length),
      { code: "invalid-element" }
    );
  });

  it("integers past 2^53 are rejected rather than rounded", () => {
    assert.throws(() => parseJsonlProsodyFeatures([null, [2 ** 53, 0, 0], null], ids.length), {
      code: "invalid-element",
    });
  });

  it("negative integers pass through (A1 is signed)", () => {
    assert.deepEqual(parseJsonlProsodyFeatures([null, [-2, 1, 5], null], ids.length), [
      [0, 0, 0],
      [-2, 1, 5],
      [0, 0, 0],
    ]);
  });

  it("a string or number field is not-a-list", () => {
    assert.throws(() => parseJsonlProsodyFeatures("1,2,3", 3), { code: "not-a-list" });
    assert.throws(() => parseJsonlProsodyFeatures(0, 3), { code: "not-a-list" });
  });

  it("undefined (field absent) and null mean no prosody", () => {
    assert.equal(parseJsonlProsodyFeatures(undefined, 3), null);
    assert.equal(parseJsonlProsodyFeatures(null, 3), null);
  });
});

describe("prosody rows through short-text padding and the int64 feed", () => {
  const valid = CASES.valid.find((c) => c.name === "object_form");

  it("padding inserts zero rows alongside the pad ids", () => {
    const entry = JSON.parse(valid.line);
    const rows = parseLine(valid.line);
    const padded = padPhonemeIds(entry.phoneme_ids, rows);
    assert.equal(padded.wasPadded, true, "the 12-id fixture line is short-text padded");
    assert.equal(padded.prosodyFeatures.length, padded.phonemeIds.length);
    const { frontPad, backPad } = padded;
    const expected = [
      rows[0],
      ...Array.from({ length: frontPad }, () => [0, 0, 0]),
      ...rows.slice(1, -1),
      ...Array.from({ length: backPad }, () => [0, 0, 0]),
      rows[rows.length - 1],
    ];
    assert.deepEqual(padded.prosodyFeatures, expected);
  });

  it("prosodyFeedData flattens rows to int64 and fills zeros for no prosody", () => {
    assert.deepEqual(
      [
        ...prosodyFeedData(
          [
            [-2, 1, 5],
            [0, 0, 0],
          ],
          2
        ),
      ],
      [-2n, 1n, 5n, 0n, 0n, 0n]
    );
    assert.deepEqual([...prosodyFeedData(null, 2)], [0n, 0n, 0n, 0n, 0n, 0n]);
  });

  it("prosodyFeedData refuses rows that do not match the id count", () => {
    assert.throws(() => prosodyFeedData([[0, 0, 0]], 2), { code: "wrong-shape-time-dim" });
  });
});

async function ortAvailable() {
  try {
    await import("onnxruntime-node");
    return true;
  } catch {
    return false;
  }
}

function runBin(args, input) {
  return spawnSync(process.execPath, [BIN, ...args], {
    input: Buffer.from(input),
    timeout: 120_000,
  });
}

const DETERMINISTIC = ["--noise-scale", "0", "--noise-w", "0", "--length-scale", "1"];

describe("piper-plus bin: JSONL prosody_features end to end (prosody_phoneme_ids.jsonl)", () => {
  it("object / array / null-mixed lines write identical audio that differs from no prosody", async (t) => {
    if (!existsSync(MODEL) || !existsSync(MODEL_CONFIG)) {
      t.skip(`model not found: ${MODEL}`);
      return;
    }
    if (!(await ortAvailable())) {
      t.skip("onnxruntime-node is not installed");
      return;
    }
    const tmp = mkdtempSync(join(tmpdir(), "piper-cli-prosody-"));
    const lines = readFileSync(CLI_JSONL, "utf8")
      .split("\n")
      .filter((line) => line.trim());
    assert.equal(lines.length, 3);
    const ids = JSON.parse(lines[0]).phoneme_ids;
    const withOutput = (entry, name) =>
      JSON.stringify({ ...entry, output_file: join(tmp, `${name}.wav`) });
    const input = [
      ...lines.map((line, i) => withOutput(JSON.parse(line), `prosody-${i}`)),
      withOutput({ phoneme_ids: ids, language_id: 0 }, "absent"),
      withOutput(
        { phoneme_ids: ids, language_id: 0, prosody_features: ids.map(() => null) },
        "all-null"
      ),
    ].join("\n");

    const out = runBin(
      ["--model", MODEL, "--config", MODEL_CONFIG, "--json-input", ...DETERMINISTIC],
      `${input}\n`
    );
    assert.equal(out.status, 0, out.stderr.toString());

    const wav = (name) => readFileSync(join(tmp, `${name}.wav`));
    const reference = wav("prosody-0");
    assert.ok(reference.length > 44, "the WAV has samples");
    for (let i = 1; i < lines.length; i++) {
      assert.ok(reference.equals(wav(`prosody-${i}`)), `line ${i} differs from line 0`);
    }
    assert.ok(
      !reference.equals(wav("absent")),
      "prosody did not reach the model: audio equals the no-prosody line"
    );
    assert.ok(wav("absent").equals(wav("all-null")), "all-null rows must equal no prosody");
  });

  it("a malformed line exits 2 with the error code before synthesis", async (t) => {
    if (!existsSync(MODEL) || !existsSync(MODEL_CONFIG)) {
      t.skip(`model not found: ${MODEL}`);
      return;
    }
    if (!(await ortAvailable())) {
      t.skip("onnxruntime-node is not installed");
      return;
    }
    const tmp = mkdtempSync(join(tmpdir(), "piper-cli-prosody-"));
    const bad = CASES.invalid.find((c) => c.error_code === "wrong-shape-time-dim");
    const entry = { ...JSON.parse(bad.line), output_file: join(tmp, "bad.wav") };
    const out = runBin(
      ["--model", MODEL, "--config", MODEL_CONFIG, "--json-input", ...DETERMINISTIC],
      `${JSON.stringify(entry)}\n`
    );
    assert.equal(out.status, 2, out.stderr.toString());
    const err = out.stderr.toString();
    assert.match(err, /piper-plus: prosody_features: /);
    assert.match(err, /wrong-shape-time-dim/);
    assert.equal(existsSync(join(tmp, "bad.wav")), false);
  });
});

// The fixture-free structural pins the parity gate also reads.
describe("piper-plus bin: prosody source contract", () => {
  it("parses the JSONL field before padding and pads it with the ids", () => {
    const content = readFileSync(BIN, "utf8");
    assert.match(content, /from ['"]\.\.\/src\/jsonl-prosody\.js['"]/);
    const parse = content.indexOf("parseJsonlProsodyFeatures(");
    const pad = content.indexOf("padPhonemeIds(originalIds");
    assert.ok(parse > 0 && pad > parse, "prosody is parsed before padPhonemeIds");
    assert.doesNotMatch(content, /padPhonemeIds\(originalIds,\s*null\)/);
  });
});
