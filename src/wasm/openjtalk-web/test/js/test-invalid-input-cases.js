/**
 * Invalid inference inputs are refused before synthesis, through the shipped
 * entry points (docs/spec/onnx-io-signature.toml [runtime_feed.invalid_input],
 * [runtime_feed.cli], [runtime_feed.jsonl_ids],
 * [runtime_feed.jsonl_speaker_embedding]; inference-input-contract.toml
 * [phoneme_ids.jsonl], [jsonl], [model_file], [speaker_embedding.api]).
 *
 * The cases and their expected outcomes come from the shared fixture
 * tests/fixtures/onnx_io_kinds/invalid_input_cases.json, made by running the
 * training-side canonical `python -m piper_train.infer_onnx` on each case
 * (build_invalid_input_cases.py). Nothing here is copied from this runtime's
 * output.
 *   - CLI: every case whose applies_to names wasm_npm runs bin/piper-cli.js as
 *     shipped, on onnxruntime-node, with a `node --import` preload
 *     (helpers/record-ort-node-feeds.mjs) that records every session.run. An
 *     error must be exit 1 with exactly one stderr line starting with the
 *     case's line_prefix, no session.run, and the existing output file left
 *     as it was; a success must be exit 0 with the case's conditioning feed.
 *   - API: every api_cases entry for wasm_npm calls PiperPlus.synthesize /
 *     synthesizeStreaming / synthesizeSsml / synthesizeWithVoiceCloning on
 *     real ORT Web and must throw an Error starting with line_prefix before
 *     any session.run.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { PiperPlus } from "../../src/index.js";

ort.env.wasm.numThreads = 1;

const RUNTIME = "wasm_npm";
const REPO_ROOT = fileURLToPath(new URL("../../../../../", import.meta.url));
const FIXTURE_DIR = join(REPO_ROOT, "tests/fixtures/onnx_io_kinds");
const FIXTURE = JSON.parse(readFileSync(join(FIXTURE_DIR, "invalid_input_cases.json"), "utf8"));
const BIN = fileURLToPath(new URL("../../bin/piper-cli.js", import.meta.url));
const FEED_RECORDER = fileURLToPath(
  new URL("./helpers/record-ort-node-feeds.mjs", import.meta.url)
);
const CONDITIONING_INPUTS = ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"];
// build_invalid_input_cases.py NOT_ONNX: the --model of model_file "not-onnx".
const NOT_ONNX = "this file is not an ONNX model\n";
const EXISTING = Buffer.from("existing contents");

assert.equal(FIXTURE.schema_version, 1, "invalid_input_cases.json schema_version");
assert.ok(FIXTURE.runtimes.cli.includes(RUNTIME), "the fixture lists the npm CLI");
assert.ok(FIXTURE.runtimes.api.includes(RUNTIME), "the fixture lists the npm library");

const appliesHere = (testCase) => testCase.applies_to.includes(RUNTIME);
const CLI_CASES = FIXTURE.cases.filter(appliesHere);
const API_CASES = FIXTURE.api_cases.filter(appliesHere);
assert.ok(CLI_CASES.length > 0, "CLI cases for wasm_npm");
assert.ok(API_CASES.length > 0, "API cases for wasm_npm");

/** The line prefixes this runtime may print for an error case. */
function acceptedPrefixes(expect) {
  const any = expect.expect_any;
  return any && any.runtimes.includes(RUNTIME) ? any.line_prefixes : [expect.line_prefix];
}

/**
 * Stage one CLI case as the generator does (run_canonical): the model and its
 * config, or the replacements config_text / config_drop / config /
 * model_file name. Returns the paths and the stdin bytes.
 */
function stageCase(testCase, dir) {
  let model = join(FIXTURE_DIR, `${testCase.model}.onnx`);
  let config = join(FIXTURE_DIR, `${testCase.model}.onnx.json`);
  if ("config_text" in testCase) {
    config = join(dir, "config.json");
    writeFileSync(config, testCase.config_text);
  }
  if ("config_drop" in testCase) {
    const data = JSON.parse(readFileSync(config, "utf8"));
    for (const key of testCase.config_drop) {
      assert.ok(key in data, `${testCase.id}: config has ${key}`);
      delete data[key];
    }
    config = join(dir, "config.json");
    writeFileSync(config, JSON.stringify(data));
  }
  if (testCase.model_file === "not-onnx") {
    model = join(dir, "model.onnx");
    writeFileSync(model, NOT_ONNX);
  } else if (testCase.model_file === "nonexistent") {
    model = join(dir, "none", "model.onnx");
  } else {
    assert.equal(testCase.model_file, undefined, `${testCase.id}: model_file`);
  }
  if (testCase.config === "directory") {
    config = join(dir, "config.json");
    mkdirSync(config);
  } else if (testCase.config === "nonexistent") {
    config = join(dir, "none", "config.json");
  } else {
    // "absent" needs a CLI without --config: --config is required here, so
    // those cases list wasm_npm in not_applies.
    assert.equal(testCase.config, undefined, `${testCase.id}: config`);
  }
  assert.equal(testCase.entry, "jsonl", `${testCase.id}: the npm CLI reads JSONL only`);
  assert.deepEqual(testCase.flags ?? {}, {}, `${testCase.id}: the npm CLI has no such flags`);
  const stdin =
    "stdin_hex" in testCase
      ? Buffer.from(testCase.stdin_hex, "hex")
      : Buffer.from(`${testCase.jsonl_text}\n`, "utf8");
  return { model, config, stdin };
}

/** bin/piper-cli.js as shipped, with the feed recorder preloaded. */
function runCli({ model, config, stdin }, outputFile, dir) {
  const feedLog = join(dir, "feeds.jsonl");
  const result = spawnSync(
    process.execPath,
    [
      "--import",
      FEED_RECORDER,
      BIN,
      "--model",
      model,
      "--config",
      config,
      "--json-input",
      "--output-file",
      outputFile,
    ],
    {
      input: stdin,
      timeout: 60_000,
      env: { ...process.env, PIPER_PLUS_FEED_LOG: feedLog },
    }
  );
  const feeds = existsSync(feedLog)
    ? readFileSync(feedLog, "utf8")
        .split("\n")
        .filter(Boolean)
        .map((l) => JSON.parse(l))
    : [];
  return { status: result.status, stderr: result.stderr.toString("utf8"), feeds };
}

/** An expected value as a comparable bigint (int64) or float32 number. */
function expectedValue(dtype, value) {
  return dtype === "int64" ? BigInt(value) : Math.fround(value);
}

/** The recorded conditioning inputs against the case's `feed` (cases.json form). */
function assertConditioningFeed(label, feeds, expected) {
  assert.deepEqual(
    CONDITIONING_INPUTS.filter((n) => n in feeds),
    CONDITIONING_INPUTS.filter((n) => n in expected),
    `${label}: conditioning inputs fed`
  );
  for (const [name, want] of Object.entries(expected)) {
    const tensor = feeds[name];
    assert.equal(tensor.type, want.dtype, `${label}: ${name} dtype`);
    assert.deepEqual(Array.from(tensor.dims), want.shape, `${label}: ${name} shape`);
    const size = want.shape.reduce((a, b) => a * b, 1);
    const got = Array.from(tensor.data, (v) => (want.dtype === "int64" ? BigInt(v) : v));
    assert.deepEqual(
      got,
      new Array(size).fill(expectedValue(want.dtype, want.fill)),
      `${label}: ${name} values`
    );
  }
}

describe("invalid_input_cases.json: bin/piper-cli.js ([runtime_feed.invalid_input])", () => {
  for (const testCase of CLI_CASES) {
    const { expect } = testCase;
    const outcome =
      expect.exit === 0 ? "synthesizes" : `exits ${expect.exit}: ${expect.line_prefix}`;
    it(`${testCase.id}: ${outcome}`, () => {
      const dir = mkdtempSync(join(tmpdir(), "invalid-input-"));
      try {
        const staged = stageCase(testCase, dir);
        const out = join(dir, "out.wav");
        if (expect.exit !== 0) {
          // An existing file shows both: no file written, none truncated.
          writeFileSync(out, EXISTING);
        }
        const result = runCli(staged, out, dir);
        assert.equal(result.status, expect.exit, `exit status; stderr:\n${result.stderr}`);
        if (expect.exit === 0) {
          assert.equal(result.feeds.length, 1, `one session.run; stderr:\n${result.stderr}`);
          assertConditioningFeed(testCase.id, result.feeds[0], expect.feed);
          assert.ok(readFileSync(out).length > 44, "the WAV carries samples");
          return;
        }
        const lines = result.stderr.split("\n").filter((l) => l.length > 0);
        assert.equal(
          lines.length,
          expect.stderr_error_lines,
          `${expect.stderr_error_lines} stderr line(s), got:\n${result.stderr}`
        );
        const prefixes = acceptedPrefixes(expect);
        assert.ok(
          prefixes.some((p) => lines[0].startsWith(p)),
          `"${lines[0]}" starts with one of ${JSON.stringify(prefixes)}`
        );
        assert.doesNotMatch(result.stderr, /^\s+at /m, "no stack trace");
        if (expect.jsonl_line !== undefined) {
          assert.ok(
            lines[0].endsWith(`[JSONL line ${expect.jsonl_line}]`),
            `"${lines[0]}" names JSONL line ${expect.jsonl_line}`
          );
        }
        assert.equal(expect.inference, false, `${testCase.id}: refused before inference`);
        assert.equal(result.feeds.length, 0, "no session.run");
        assert.deepEqual(readFileSync(out), EXISTING, "the existing output file is unchanged");
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }
});

describe("bin/piper-cli.js: stdin without a JSONL line", () => {
  // The canonical (python -m piper_train.infer_onnx < /dev/null) synthesizes
  // nothing and exits 0 without an error line; so does this CLI, for an
  // empty stdin and for one of blank lines only (B-2).
  for (const [label, text] of [
    ["empty", ""],
    ["blank lines only", "\n   \n\t\n"],
  ]) {
    it(`${label}: exit 0, no error line, no session.run, no file`, () => {
      const dir = mkdtempSync(join(tmpdir(), "invalid-input-empty-"));
      try {
        const model = join(FIXTURE_DIR, "legacy-upstream-multispeaker.onnx");
        const out = join(dir, "out.wav");
        const result = runCli(
          { model, config: `${model}.json`, stdin: Buffer.from(text, "utf8") },
          out,
          dir
        );
        assert.equal(result.status, 0, `exit status; stderr:\n${result.stderr}`);
        assert.doesNotMatch(result.stderr, /^piper-plus: /m, "no piper-plus line");
        assert.equal(result.feeds.length, 0, "no session.run");
        assert.equal(existsSync(out), false, "no output file");
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }
});

/**
 * PiperPlus on the case's model through the public entry point, every feed
 * recorded into `runs`; the G2P is replaced by the fixture phoneme ids.
 */
async function initializeModel(modelName) {
  const bytes = readFileSync(join(FIXTURE_DIR, `${modelName}.onnx`));
  const config = JSON.parse(readFileSync(join(FIXTURE_DIR, `${modelName}.onnx.json`), "utf8"));
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  const runs = [];
  const tracked = {
    inputNames: session.inputNames,
    outputNames: session.outputNames,
    inputMetadata: session.inputMetadata,
    outputMetadata: session.outputMetadata,
    run: async (feeds) => {
      runs.push(feeds);
      return session.run(feeds);
    },
    release: () => session.release(),
  };
  const savedFetch = globalThis.fetch;
  const savedWarn = console.warn;
  globalThis.fetch = async () => ({ ok: true, json: async () => config });
  console.warn = () => {};
  let piper;
  try {
    piper = await PiperPlus.initialize({
      model: "https://models.test/model.onnx",
      ort: { Tensor: ort.Tensor, InferenceSession: { create: async () => tracked } },
    });
    await piper._warmupPromise;
  } finally {
    globalThis.fetch = savedFetch;
    console.warn = savedWarn;
  }
  piper._textToPhonemeIds = async () => ({
    phonemeIds: [...FIXTURE.phoneme_ids],
    prosodyFeatures: null,
  });
  return { piper, runs };
}

/**
 * The api_cases call's speaker_embedding as this API takes it: a
 * Float32Array of numbers (the npm library's type), or the array as given
 * when its elements are not numbers (a JS caller can pass anything).
 */
function callEmbedding(value) {
  const width = FIXTURE.embedding_files.width;
  const caller = Math.fround(1 / Math.sqrt(width));
  if (Array.isArray(value)) {
    return value.every((v) => typeof v === "number") ? Float32Array.from(value) : value;
  }
  if (value && typeof value === "object" && value.fill === "caller") {
    const embedding = new Float32Array(width).fill(caller);
    if (value.first !== undefined) {
      embedding[0] = { "+inf": Infinity, "-inf": -Infinity, nan: NaN }[value.first];
    }
    return embedding;
  }
  throw new Error(`unknown api_cases speaker_embedding ${JSON.stringify(value)}`);
}

const ENTRY_POINTS = {
  synthesize: (piper, speakerEmbedding) => piper.synthesize("abc", { speakerEmbedding }),
  synthesizeStreaming: (piper, speakerEmbedding) =>
    piper.synthesizeStreaming("abc", { speakerEmbedding, onChunk: () => {} }),
  synthesizeSsml: (piper, speakerEmbedding) =>
    piper.synthesizeSsml("<speak>abc</speak>", { speakerEmbedding }),
  synthesizeWithVoiceCloning: (piper, speakerEmbedding) =>
    piper.synthesizeWithVoiceCloning("abc", speakerEmbedding),
};

describe("invalid_input_cases.json api_cases: PiperPlus public API ([speaker_embedding.api])", () => {
  for (const apiCase of API_CASES) {
    const keys = Object.keys(apiCase.call);
    assert.deepEqual(keys, ["speaker_embedding"], `${apiCase.id}: the npm API takes no speaker id`);
    for (const [entry, call] of Object.entries(ENTRY_POINTS)) {
      it(`${apiCase.id}: ${entry} throws ${apiCase.expect.line_prefix}`, async () => {
        const { piper, runs } = await initializeModel(apiCase.model);
        try {
          runs.length = 0;
          await assert.rejects(
            call(piper, callEmbedding(apiCase.call.speaker_embedding)),
            (err) => {
              assert.ok(err instanceof Error, `an Error, got ${err}`);
              assert.ok(
                err.message.startsWith(apiCase.expect.line_prefix),
                `"${err.message}" starts with "${apiCase.expect.line_prefix}"`
              );
              assert.doesNotMatch(err.message, /\n/, "one line");
              return true;
            }
          );
          assert.equal(runs.length, 0, "no session.run");
        } finally {
          piper.dispose();
        }
      });
    }
  }
});
