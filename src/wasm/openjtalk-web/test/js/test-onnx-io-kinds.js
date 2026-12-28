/**
 * Every ONNX model kind runs through the shipped entry points
 * (docs/spec/onnx-io-signature.toml [runtime_feed], [runtime_feed.cli],
 * [runtime_feed.jsonl_ids]).
 *
 * The cases, models and configs come from tests/fixtures/onnx_io_kinds
 * (built from export_onnx.py by build_fixtures.py). For each case:
 *   - PiperPlus.initialize() (warmup included) and synthesize() /
 *     synthesizeStreaming() / synthesizeSsml() / synthesizeWithVoiceCloning()
 *     run on real ORT Web (wasm), with the G2P replaced by the fixture
 *     phoneme ids; every session.run is recorded;
 *   - bin/piper-cli.js runs on onnxruntime-node with phoneme_ids JSONL lines,
 *     started as shipped with a `node --import` preload
 *     (helpers/record-ort-node-feeds.mjs) that records every feed it passes.
 * The recorded feeds are compared, value by value, with the case's
 * `expected_feed` (made by the training-side reference
 * piper_train.ort_utils.build_conditioning_feed): exactly the declared
 * inputs, sid / lid values, the speaker_embedding width and contents, and
 * the mask's 1 / 0. Error cases must fail with the contract prefix
 * (`cases.json` `errors` / `warnings`), the CLI as one stderr line and
 * without leaving an output file. `load-error` cases (a dynamic
 * speaker_embedding width without config.json speaker_embedding_dim) must
 * fail PiperPlus.initialize() and the CLI's model load (exit 1) before any
 * session.run.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  copyFileSync,
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { PiperPlus } from "../../src/index.js";

ort.env.wasm.numThreads = 1;

const REPO_ROOT = fileURLToPath(new URL("../../../../../", import.meta.url));
const CASES_PATH = join(REPO_ROOT, "tests/fixtures/onnx_io_kinds/cases.json");
const FIXTURE = JSON.parse(readFileSync(CASES_PATH, "utf8"));
const BIN = fileURLToPath(new URL("../../bin/piper-cli.js", import.meta.url));
const FEED_RECORDER = fileURLToPath(
  new URL("./helpers/record-ort-node-feeds.mjs", import.meta.url)
);
const CONDITIONING_INPUTS = ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"];
const WRONG_DIM_PREFIX = FIXTURE.errors["speaker-embedding-wrong-dim"];
const WRONG_DTYPE_PREFIX = "piper-plus: speaker_embedding: wrong-dtype";
const DURATIONS_WARNING_PREFIX = FIXTURE.warnings["durations-dtype"];

assert.equal(FIXTURE.schema_version, 2, "cases.json schema_version");
assert.equal(FIXTURE.cases.length, 13, "cases.json lists 13 cases");
assert.ok(
  FIXTURE.cases.some((c) => c.expect === "load-error"),
  "cases.json has a load-error case"
);
/** Cases that load: load-error cases are checked by their own tests. */
const LOADING_CASES = FIXTURE.cases.filter((c) => c.expect !== "load-error");
const LOAD_ERROR_CASES = FIXTURE.cases.filter((c) => c.expect === "load-error");

/** Matcher: an Error whose message starts with `prefix`. */
function startsWith(prefix) {
  return (err) => {
    assert.ok(err instanceof Error, `expected an Error, got ${err}`);
    assert.ok(
      err.message.startsWith(prefix),
      `expected a message starting with "${prefix}", got "${err.message}"`
    );
    return true;
  };
}

/** The contract message prefix of an error case. */
function errorPrefix(testCase) {
  const prefix = FIXTURE.errors[testCase.error];
  assert.ok(prefix, `${testCase.name}: cases.json errors has ${testCase.error}`);
  return prefix;
}

/** Whether the case's graph has a float32 durations output (timing expected). */
function hasFloat32Durations(testCase) {
  return testCase.outputs.durations?.dtype === "float32";
}

/** The caller embedding of cases.json: 1/sqrt(width) in every element. */
function callerEmbedding(width) {
  return new Float32Array(width).fill(1 / Math.sqrt(width));
}

/** An expected value as a comparable bigint (int64) or float32 number. */
function expectedValue(dtype, value) {
  return dtype === "int64" ? BigInt(value) : Math.fround(value);
}

function actualValues(dtype, data) {
  return Array.from(data, (v) => (dtype === "int64" ? BigInt(v) : v));
}

/**
 * Compare one run's feeds (ORT tensors, or the CLI's recorded
 * { type, dims, data }) with the case's graph and expected_feed[scenario].
 * `overrides` replaces the fill of an expected input (lid 0 when no language
 * is passed: the expected_feed values assume one).
 */
function assertFeedsMatchExpected(testCase, feeds, scenario, overrides = {}) {
  const label = `${testCase.name} [${scenario}]`;
  assert.deepEqual(
    Object.keys(feeds).sort(),
    Object.keys(testCase.inputs).sort(),
    `${label}: feed exactly the declared inputs`
  );
  for (const [name, decl] of Object.entries(testCase.inputs)) {
    const tensor = feeds[name];
    assert.equal(tensor.type, decl.dtype, `${label}: ${name} dtype`);
    assert.equal(tensor.dims.length, decl.shape.length, `${label}: ${name} rank`);
    decl.shape.forEach((dim, i) => {
      if (typeof dim === "number") {
        assert.equal(tensor.dims[i], dim, `${label}: ${name} dim ${i}`);
      }
    });
  }
  const expected = testCase.expected_feed[scenario];
  assert.ok(expected, `${label}: cases.json has expected_feed.${scenario}`);
  assert.deepEqual(
    CONDITIONING_INPUTS.filter((n) => n in feeds),
    CONDITIONING_INPUTS.filter((n) => n in expected),
    `${label}: conditioning inputs`
  );
  for (const [name, want] of Object.entries(expected)) {
    const tensor = feeds[name];
    assert.equal(tensor.type, want.dtype, `${label}: ${name} dtype`);
    assert.deepEqual(Array.from(tensor.dims), want.shape, `${label}: ${name} shape`);
    const size = want.shape.reduce((a, b) => a * b, 1);
    const got = actualValues(want.dtype, tensor.data);
    assert.equal(got.length, size, `${label}: ${name} element count`);
    let wantValues;
    if (name in overrides) {
      wantValues = new Array(size).fill(expectedValue(want.dtype, overrides[name]));
    } else if ("fill" in want) {
      wantValues = new Array(size).fill(expectedValue(want.dtype, want.fill));
    } else {
      wantValues = want.values.flat(Infinity).map((v) => expectedValue(want.dtype, v));
    }
    assert.deepEqual(got, wantValues, `${label}: ${name} values`);
  }
}

/** lid 0 when the run passes no language (warmup, a JSONL line without ids). */
function noLanguageOverrides(testCase) {
  return testCase.expected_feed.default.lid ? { lid: 0 } : {};
}

/** The case's config.json, with `configOverride` keys replaced. */
function caseConfig(testCase, configOverride = {}) {
  return {
    ...JSON.parse(readFileSync(join(REPO_ROOT, testCase.config), "utf8")),
    ...configOverride,
  };
}

/**
 * Initialize PiperPlus on the case's model through the public entry point,
 * recording every feed (into `runs`) and every console.warn (warmup failures
 * are warned). `configOverride` replaces keys of the case's config.json.
 */
async function initializeCase(testCase, { configOverride, configText, runs = [] } = {}) {
  const bytes = readFileSync(join(REPO_ROOT, testCase.model));
  const config = caseConfig(testCase, configOverride);
  // configText: the body of config.json as served (a Response has both).
  const response =
    configText === undefined
      ? { ok: true, json: async () => config }
      : { ok: true, json: async () => JSON.parse(configText), text: async () => configText };
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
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
  const warnings = [];
  const warmupErrors = [];
  const savedWarn = console.warn;
  const savedFetch = globalThis.fetch;
  console.warn = (...args) => {
    const text = args.map(String).join(" ");
    warnings.push(text);
    if (text.includes("warmup")) {
      warmupErrors.push(...args.filter((a) => a instanceof Error));
    }
  };
  globalThis.fetch = async () => response;
  let piper;
  try {
    piper = await PiperPlus.initialize({
      model: "https://models.test/model.onnx",
      ort: { Tensor: ort.Tensor, InferenceSession: { create: async () => tracked } },
    });
    // The warmup runs in the background; synthesize() awaits it, so await it
    // here to observe its runs and warnings in isolation.
    await piper._warmupPromise;
  } finally {
    globalThis.fetch = savedFetch;
    console.warn = savedWarn;
  }
  // The G2P is not under test: hand the fixture ids to every entry point.
  piper._textToPhonemeIds = async () => ({
    phonemeIds: [...FIXTURE.phoneme_ids],
    prosodyFeatures: null,
  });
  return {
    piper,
    runs,
    // The warmup's own warnings: initialize() also warns when an optional
    // G2P backend (e.g. an unbuilt dist/rust-wasm) is missing.
    warmupWarnings: warnings.filter((w) => w.includes("warmup")),
    durationsWarnings: warnings.filter((w) => w.includes(DURATIONS_WARNING_PREFIX)),
    warmupErrors,
  };
}

/** Run `fn` with console.warn recorded; returns the result and the warnings. */
async function withWarnings(fn) {
  const warnings = [];
  const savedWarn = console.warn;
  console.warn = (...args) => warnings.push(args.map(String).join(" "));
  try {
    return { result: await fn(), warnings };
  } finally {
    console.warn = savedWarn;
  }
}

function assertAudio(samples) {
  assert.ok(samples.length > 0, "audio samples are produced");
  assert.ok(samples.every(Number.isFinite), "audio samples are finite");
}

/** The durations warning of one synthesis call: once for int64-durations, never otherwise. */
function assertDurationsWarnings(testCase, warnings) {
  const found = warnings.filter((w) => w.includes(DURATIONS_WARNING_PREFIX));
  if (testCase.warning === "durations-dtype") {
    assert.equal(found.length, 1, `one durations warning per call: ${warnings.join("\n")}`);
    assert.match(found[0], /^\[piper-plus\] piper-plus: durations: wrong-dtype/);
  } else {
    assert.deepEqual(found, [], "no durations warning");
  }
}

describe("onnx_io_kinds: PiperPlus public API on real ORT Web", () => {
  for (const testCase of LOAD_ERROR_CASES) {
    it(`${testCase.name}: initialize() fails with ${testCase.error} before any session.run`, async () => {
      const runs = [];
      await assert.rejects(initializeCase(testCase, { runs }), startsWith(errorPrefix(testCase)));
      assert.equal(runs.length, 0, "no warmup run");
    });
  }
  for (const testCase of LOADING_CASES) {
    const options = testCase.language ? { language: testCase.language } : {};
    const width = testCase.speaker_embedding_width;

    it(`${testCase.name}: initialize (warmup) feeds the graph inputs`, async () => {
      const { piper, runs, warmupWarnings, durationsWarnings, warmupErrors } =
        await initializeCase(testCase);
      try {
        assert.ok(runs.length > 0, "warmup ran");
        if (testCase.expect === "error") {
          // The warmup must not read another output, or float16 bits, as
          // float32 audio: its run fails with the contract error (warned, as
          // warmup failures are) and the model still loads.
          assert.equal(runs.length, 1, "warmup stops at the failing run");
          assert.ok(
            warmupErrors.some(startsWith(errorPrefix(testCase))),
            `warmup reports ${testCase.error}: ${warmupWarnings.join("\n")}`
          );
        } else {
          assert.deepEqual(warmupWarnings, [], "warmup does not fail");
        }
        // The warmup skips the durations warning ([runtime_feed]).
        assert.deepEqual(durationsWarnings, [], "warmup logs no durations warning");
        // Warmup passes no language: lid is 0 when declared.
        for (const run of runs) {
          assertFeedsMatchExpected(testCase, run, "default", noLanguageOverrides(testCase));
        }
      } finally {
        piper.dispose();
      }
    });

    it(`${testCase.name}: synthesize()`, async () => {
      const { piper, runs } = await initializeCase(testCase);
      try {
        runs.length = 0;
        if (testCase.expect === "error") {
          await assert.rejects(piper.synthesize("abc", options), startsWith(errorPrefix(testCase)));
        } else {
          const { result, warnings } = await withWarnings(() => piper.synthesize("abc", options));
          assertAudio(result.samples);
          assertDurationsWarnings(testCase, warnings);
          // Durations that are not float32 are absent: no timing.
          if (hasFloat32Durations(testCase)) {
            assert.ok(result.timing, "float32 durations give a timing");
          } else {
            assert.equal(result.timing, null, "no timing without float32 durations");
          }
        }
        assert.equal(runs.length, 1);
        assertFeedsMatchExpected(testCase, runs[0], "default");
      } finally {
        piper.dispose();
      }
    });

    if (width) {
      it(`${testCase.name}: synthesize() with a ${width}-wide speaker embedding`, async () => {
        const { piper, runs } = await initializeCase(testCase);
        try {
          runs.length = 0;
          const speakerEmbedding = callerEmbedding(width);
          const run = () => piper.synthesize("abc", { ...options, speakerEmbedding });
          if (testCase.expect === "error") {
            await assert.rejects(run, startsWith(errorPrefix(testCase)));
          } else {
            assertAudio((await run()).samples);
          }
          assert.equal(runs.length, 1);
          assertFeedsMatchExpected(testCase, runs[0], "with_embedding");
        } finally {
          piper.dispose();
        }
      });

      it(`${testCase.name}: synthesizeWithVoiceCloning()`, async () => {
        const { piper, runs } = await initializeCase(testCase);
        try {
          runs.length = 0;
          const run = () =>
            piper.synthesizeWithVoiceCloning("abc", callerEmbedding(width), options);
          if (testCase.expect === "error") {
            await assert.rejects(run, startsWith(errorPrefix(testCase)));
          } else {
            assertAudio((await run()).samples);
          }
          assert.equal(runs.length, 1);
          assertFeedsMatchExpected(testCase, runs[0], "with_embedding");
        } finally {
          piper.dispose();
        }
      });

      it(`${testCase.name}: a ${testCase.wrong_dim_width}-wide embedding is wrong-dim before the session runs`, async () => {
        const { piper, runs } = await initializeCase(testCase);
        try {
          runs.length = 0;
          const speakerEmbedding = callerEmbedding(testCase.wrong_dim_width);
          const calls = [
            () => piper.synthesize("abc", { ...options, speakerEmbedding }),
            () => piper.synthesizeStreaming("abc.", { ...options, speakerEmbedding }),
            () => piper.synthesizeSsml("<speak>abc</speak>", { ...options, speakerEmbedding }),
            () => piper.synthesizeWithVoiceCloning("abc", speakerEmbedding, options),
          ];
          for (const call of calls) {
            await assert.rejects(call, startsWith(WRONG_DIM_PREFIX));
          }
          assert.equal(runs.length, 0, "no session.run with a wrong-dim embedding");
        } finally {
          piper.dispose();
        }
      });
    }

    it(`${testCase.name}: synthesizeStreaming()`, async () => {
      const { piper, runs } = await initializeCase(testCase);
      try {
        runs.length = 0;
        const chunks = [];
        // Two sentences: two runs, and at most one durations warning.
        const run = () =>
          piper.synthesizeStreaming("abc. abc.", {
            ...options,
            onChunk: (chunk) => chunks.push(chunk),
          });
        if (testCase.expect === "error") {
          await assert.rejects(run, startsWith(errorPrefix(testCase)));
          assert.equal(runs.length, 1, "the first sentence fails");
        } else {
          const { warnings } = await withWarnings(run);
          assert.equal(chunks.length, 2);
          chunks.forEach(assertAudio);
          assertDurationsWarnings(testCase, warnings);
          assert.equal(runs.length, 2);
        }
        for (const feeds of runs) {
          assertFeedsMatchExpected(testCase, feeds, "default");
        }
      } finally {
        piper.dispose();
      }
    });

    it(`${testCase.name}: synthesizeSsml()`, async () => {
      const { piper, runs } = await initializeCase(testCase);
      try {
        runs.length = 0;
        const run = () => piper.synthesizeSsml("<speak>abc</speak>", options);
        if (testCase.expect === "error") {
          await assert.rejects(run, startsWith(errorPrefix(testCase)));
        } else {
          const { result, warnings } = await withWarnings(run);
          assertAudio(result.samples);
          assertDurationsWarnings(testCase, warnings);
        }
        assert.equal(runs.length, 1);
        assertFeedsMatchExpected(testCase, runs[0], "default");
      } finally {
        piper.dispose();
      }
    });
  }
});

/**
 * Run bin/piper-cli.js as shipped, with the feed recorder preloaded.
 * `raw` replaces the JSONL lines with stdin text as is; `modelPath` replaces
 * the case's model (a copy in a temporary directory).
 * @returns {{ status: number|null, stderr: string, feeds: object[] }}
 */
function runCli(
  testCase,
  jsonlLines,
  outputFile,
  configPath = join(REPO_ROOT, testCase.config),
  { raw, modelPath = join(REPO_ROOT, testCase.model) } = {}
) {
  const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-feeds-"));
  const feedLog = join(dir, "feeds.jsonl");
  try {
    const result = spawnSync(
      process.execPath,
      [
        "--import",
        FEED_RECORDER,
        BIN,
        "--model",
        modelPath,
        "--config",
        configPath,
        "--json-input",
        "--output-file",
        outputFile,
      ],
      {
        // raw: the stdin text as is (literals JSON.stringify cannot write, such as 1.0).
        input: raw ?? jsonlLines.map((l) => `${JSON.stringify(l)}\n`).join(""),
        encoding: "utf8",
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
    return { status: result.status, stderr: result.stderr, feeds };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/** A CLI error: non-zero exit, one stderr line with the prefix, no stack trace. */
function assertCliErrorLine(result, prefix) {
  assert.notEqual(result.status, 0, `non-zero exit; stderr:\n${result.stderr}`);
  const lines = result.stderr.split("\n").filter((l) => l.length > 0);
  assert.equal(lines.length, 1, `one stderr line, got:\n${result.stderr}`);
  assert.ok(lines[0].startsWith(prefix), `"${lines[0]}" starts with "${prefix}"`);
  assert.doesNotMatch(result.stderr, /^\s+at /m, "no stack trace");
}

describe("onnx_io_kinds: bin/piper-cli.js JSONL phoneme_ids on onnxruntime-node", () => {
  for (const testCase of LOAD_ERROR_CASES) {
    it(`${testCase.name}: the model load exits 1 with ${testCase.error}`, () => {
      const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-"));
      const out = join(dir, "out.wav");
      const existing = join(dir, "existing.wav");
      const before = Buffer.from("existing contents");
      writeFileSync(existing, before);
      try {
        for (const target of [out, existing]) {
          const result = runCli(testCase, [{ phoneme_ids: FIXTURE.phoneme_ids }], target);
          assertCliErrorLine(result, errorPrefix(testCase));
          assert.equal(result.status, 1, "a model / config error exits 1");
          assert.equal(result.feeds.length, 0, "no session.run");
        }
        assert.equal(existsSync(out), false, "no output file");
        assert.deepEqual(readFileSync(existing), before, "the existing file is unchanged");
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }
  for (const testCase of LOADING_CASES) {
    const config = JSON.parse(readFileSync(join(REPO_ROOT, testCase.config), "utf8"));
    // The language's id. Kinds whose graph declares no lid get the config's
    // id for cases.json "language" too: it must not be fed.
    const lineLanguageId = testCase.language_id ?? config.language_id_map?.[testCase.language];
    const scenarios = [
      {
        label: "without ids",
        entry: { phoneme_ids: FIXTURE.phoneme_ids },
        expected: "default",
        overrides: noLanguageOverrides(testCase),
      },
      {
        label: "with language_id",
        entry: { phoneme_ids: FIXTURE.phoneme_ids, language_id: lineLanguageId },
        expected: "default",
        overrides: {},
      },
    ];
    if (testCase.expected_feed.with_speaker_id_1) {
      scenarios.push({
        label: "with speaker_id 1",
        entry: { phoneme_ids: FIXTURE.phoneme_ids, speaker_id: 1, language_id: lineLanguageId },
        expected: "with_speaker_id_1",
        overrides: {},
      });
    }
    for (const { label, entry, expected, overrides } of scenarios) {
      it(`${testCase.name}: ${label}`, () => {
        const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-"));
        const out = join(dir, "out.wav");
        try {
          const result = runCli(testCase, [entry], out);
          assert.equal(result.feeds.length, 1, `one recorded run; stderr:\n${result.stderr}`);
          assertFeedsMatchExpected(testCase, result.feeds[0], expected, overrides);
          if (testCase.expect === "error") {
            assertCliErrorLine(result, errorPrefix(testCase));
            assert.equal(existsSync(out), false, "a failed synthesis leaves no output file");
          } else {
            assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
            assert.ok(statSync(out).size > 44, "WAV carries samples");
            const warnings = result.stderr
              .split("\n")
              .filter((l) => l.startsWith(DURATIONS_WARNING_PREFIX));
            assert.equal(
              warnings.length,
              testCase.warning === "durations-dtype" ? 1 : 0,
              `durations warnings:\n${result.stderr}`
            );
          }
        } finally {
          rmSync(dir, { recursive: true, force: true });
        }
      });
    }

    if (testCase.expect === "error") {
      it(`${testCase.name}: an existing output file is not truncated`, () => {
        const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-"));
        const out = join(dir, "out.wav");
        const before = Buffer.from("existing contents");
        writeFileSync(out, before);
        try {
          const result = runCli(testCase, [{ phoneme_ids: FIXTURE.phoneme_ids }], out);
          assertCliErrorLine(result, errorPrefix(testCase));
          assert.deepEqual(readFileSync(out), before, "the existing file is unchanged");
        } finally {
          rmSync(dir, { recursive: true, force: true });
        }
      });
    }
  }
});

describe("bin/piper-cli.js JSONL speaker_id / language_id ([runtime_feed.jsonl_ids])", () => {
  // The sid of fixture-426-sid-mask and the lid of zero-shot-multilingual-prosody.
  const sidCase = FIXTURE.cases.find((c) => c.name === "fixture-426-sid-mask");
  const lidCase = FIXTURE.cases.find((c) => c.name === "zero-shot-multilingual-prosody");
  const ids = FIXTURE.phoneme_ids;
  const refused = [
    [sidCase, "speaker_id", '"1"', "piper-plus: speaker_id: wrong-dtype"],
    [sidCase, "speaker_id", "1.0", "piper-plus: speaker_id: wrong-dtype"],
    [sidCase, "speaker_id", "1.5", "piper-plus: speaker_id: wrong-dtype"],
    [sidCase, "speaker_id", "true", "piper-plus: speaker_id: wrong-dtype"],
    [sidCase, "speaker_id", "[1]", "piper-plus: speaker_id: wrong-dtype"],
    [sidCase, "speaker_id", "-1", "piper-plus: speaker_id: out-of-range"],
    [lidCase, "language_id", '"1"', "piper-plus: language_id: wrong-dtype"],
    [lidCase, "language_id", "1e0", "piper-plus: language_id: wrong-dtype"],
    [lidCase, "language_id", "-1", "piper-plus: language_id: out-of-range"],
  ];
  for (const [testCase, key, raw, prefix] of refused) {
    it(`${key} ${raw} is refused with ${prefix.slice("piper-plus: ".length)}`, () => {
      const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-ids-"));
      const out = join(dir, "out.wav");
      try {
        const result = spawnSync(
          process.execPath,
          [
            BIN,
            "--model",
            join(REPO_ROOT, testCase.model),
            "--config",
            join(REPO_ROOT, testCase.config),
            "--json-input",
            "--output-file",
            out,
          ],
          {
            input: `{"phoneme_ids": ${JSON.stringify(ids)}, "${key}": ${raw}}\n`,
            encoding: "utf8",
            timeout: 60_000,
          }
        );
        assertCliErrorLine(result, prefix);
        assert.equal(existsSync(out), false, "no output file");
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }

  it("null ids are not given: sid 0 / lid 0", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-ids-"));
    try {
      for (const testCase of [sidCase, lidCase]) {
        const out = join(dir, `${testCase.name}.wav`);
        const result = runCli(
          testCase,
          [{ phoneme_ids: ids, speaker_id: null, language_id: null }],
          out
        );
        assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
        assertFeedsMatchExpected(
          testCase,
          result.feeds[0],
          "default",
          noLanguageOverrides(testCase)
        );
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("a refused line keeps the files of the lines before it and writes none after", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-ids-"));
    const first = join(dir, "first.wav");
    const second = join(dir, "second.wav");
    const third = join(dir, "third.wav");
    try {
      const result = runCli(
        sidCase,
        [
          { phoneme_ids: ids, output_file: first },
          { phoneme_ids: ids, speaker_id: "1", output_file: second },
          { phoneme_ids: ids, output_file: third },
        ],
        join(dir, "unused.wav")
      );
      assert.notEqual(result.status, 0);
      const errors = result.stderr.split("\n").filter((l) => l.startsWith("piper-plus: "));
      assert.equal(errors.length, 1, result.stderr);
      assert.match(errors[0], /^piper-plus: speaker_id: wrong-dtype/);
      assert.ok(statSync(first).size > 44, "the line before the failure was written");
      assert.equal(existsSync(second), false);
      assert.equal(existsSync(third), false);
      assert.equal(result.feeds.length, 1, "the refused line runs no session");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("bin/piper-cli.js JSONL language_id against the config's languages ([language_resolution])", () => {
  // docs/spec/cli-flag-contract.toml [language_resolution], as the other
  // CLIs read a language: a model with language_id_map refuses an id outside
  // [0, N) (N = num_languages, else the map's size) before anything runs, and
  // so does a model without the map and with num_languages > 1 (N =
  // num_languages); a model without the map and with at most one language
  // warns once and feeds no id (a declared lid is 0). An id inside [0, N) is
  // fed as given: the feed layer never clamps it (createIdFeeds,
  // test-onnx-input-contract.js).
  const mapCase = FIXTURE.cases.find((c) => c.name === "multilingual-prosody"); // M2
  const mapLessCase = FIXTURE.cases.find((c) => c.name === "lid-without-language-map"); // M0
  const ids = FIXTURE.phoneme_ids;
  const WARNING_PREFIX = "piper-plus: warning: language_id ";
  const warningLines = (stderr) => stderr.split("\n").filter((l) => l.startsWith(WARNING_PREFIX));

  it("M2 (map {ja:0, en:1}, num_languages 2): language_id 1 feeds lid 1", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lang-"));
    try {
      const out = join(dir, "out.wav");
      const result = runCli(mapCase, [{ phoneme_ids: ids, language_id: 1 }], out);
      assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
      assert.deepEqual(warningLines(result.stderr), [], "no warning");
      assert.equal(result.feeds.length, 1);
      assertFeedsMatchExpected(mapCase, result.feeds[0], "default", { lid: 1 });
      assert.ok(statSync(out).size > 44);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  for (const languageId of [2, 4]) {
    it(`M2: language_id ${languageId} is out-of-range before any session.run and writes no file`, () => {
      const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lang-"));
      const out = join(dir, "out.wav");
      const existing = join(dir, "existing.wav");
      const before = Buffer.from("existing contents");
      writeFileSync(existing, before);
      try {
        for (const target of [out, existing]) {
          const result = runCli(mapCase, [{ phoneme_ids: ids, language_id: languageId }], target);
          assertCliErrorLine(result, "piper-plus: language_id: out-of-range");
          assert.equal(result.status, 1, "an input error exits 1");
          assert.equal(result.feeds.length, 0, "no session.run");
        }
        assert.equal(existsSync(out), false, "no output file");
        assert.deepEqual(readFileSync(existing), before, "the existing file is unchanged");
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }

  it("a map without num_languages takes the map's size as N", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lang-"));
    try {
      const config = join(dir, "config.json");
      const body = caseConfig(mapCase);
      delete body.num_languages;
      writeFileSync(config, JSON.stringify(body));
      const ok = runCli(
        mapCase,
        [{ phoneme_ids: ids, language_id: 1 }],
        join(dir, "a.wav"),
        config
      );
      assert.equal(ok.status, 0, `stderr:\n${ok.stderr}`);
      assertFeedsMatchExpected(mapCase, ok.feeds[0], "default", { lid: 1 });
      const bad = runCli(
        mapCase,
        [{ phoneme_ids: ids, language_id: 2 }],
        join(dir, "b.wav"),
        config
      );
      assertCliErrorLine(bad, "piper-plus: language_id: out-of-range");
      assert.equal(bad.feeds.length, 0, "no session.run");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("M0 (lid, no map, no num_languages): language_id 1 warns once per run and feeds lid 0", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lang-"));
    try {
      const first = join(dir, "first.wav");
      const second = join(dir, "second.wav");
      const result = runCli(
        mapLessCase,
        [
          { phoneme_ids: ids, language_id: 1, output_file: first },
          { phoneme_ids: ids, language_id: 1, output_file: second },
        ],
        join(dir, "unused.wav")
      );
      assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
      assert.equal(warningLines(result.stderr).length, 1, `one warning:\n${result.stderr}`);
      assert.equal(
        result.stderr.split("\n").filter((l) => l.startsWith("piper-plus: ")).length,
        1,
        `no other piper-plus line:\n${result.stderr}`
      );
      assert.equal(result.feeds.length, 2);
      for (const feeds of result.feeds) {
        assertFeedsMatchExpected(mapLessCase, feeds, "default", { lid: 0 });
      }
      assert.ok(statSync(first).size > 44);
      assert.ok(statSync(second).size > 44);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("M0 with num_languages 1: language_id 4 warns and feeds lid 0", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lang-"));
    try {
      const config = join(dir, "config.json");
      writeFileSync(config, JSON.stringify(caseConfig(mapLessCase, { num_languages: 1 })));
      const result = runCli(
        mapLessCase,
        [{ phoneme_ids: ids, language_id: 4 }],
        join(dir, "out.wav"),
        config
      );
      assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
      assert.equal(warningLines(result.stderr).length, 1, result.stderr);
      assertFeedsMatchExpected(mapLessCase, result.feeds[0], "default", { lid: 0 });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("M0 without language_id does not warn", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lang-"));
    try {
      const result = runCli(mapLessCase, [{ phoneme_ids: ids }], join(dir, "out.wav"));
      assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
      assert.deepEqual(warningLines(result.stderr), [], "no warning");
      assertFeedsMatchExpected(mapLessCase, result.feeds[0], "default", { lid: 0 });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("no map and num_languages 3: language_id 1 (inside [0, 3)) is fed as 1, no warning", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lang-"));
    try {
      const config = join(dir, "config.json");
      writeFileSync(config, JSON.stringify(caseConfig(mapLessCase, { num_languages: 3 })));
      const result = runCli(
        mapLessCase,
        [{ phoneme_ids: ids, language_id: 1 }],
        join(dir, "out.wav"),
        config
      );
      assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
      assert.deepEqual(warningLines(result.stderr), [], "no warning");
      assertFeedsMatchExpected(mapLessCase, result.feeds[0], "default", { lid: 1 });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  // The dtype / sign checks come first, for M2 and M0 alike.
  for (const testCase of [mapCase, mapLessCase]) {
    for (const [raw, prefix] of [
      ['"1"', "piper-plus: language_id: wrong-dtype"],
      ["1.0", "piper-plus: language_id: wrong-dtype"],
      ["true", "piper-plus: language_id: wrong-dtype"],
      ["-1", "piper-plus: language_id: out-of-range"],
    ]) {
      it(`${testCase.name}: language_id ${raw} is refused with ${prefix.slice("piper-plus: ".length)}`, () => {
        const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lang-"));
        const out = join(dir, "out.wav");
        try {
          const result = runCli(testCase, [], out, join(REPO_ROOT, testCase.config), {
            raw: `{"phoneme_ids": ${JSON.stringify(ids)}, "language_id": ${raw}}\n`,
          });
          assertCliErrorLine(result, prefix);
          assert.equal(result.status, 1, "an input error exits 1");
          assert.equal(result.feeds.length, 0, "no session.run");
          assert.equal(existsSync(out), false, "no output file");
        } finally {
          rmSync(dir, { recursive: true, force: true });
        }
      });
    }
  }
});

describe("bin/piper-cli.js JSONL language_id: jsonl_language_id_cases.json ([language_resolution.jsonl_language_id])", () => {
  // The shared cases (built from the training-side reference
  // piper_train.infer_onnx._resolve_jsonl_languages): each runs a copy of
  // <model>.onnx with <model>.onnx.json after config_patch (null removes the
  // key) in a temporary directory, so nothing is written next to the
  // fixtures. This CLI has neither --quiet nor --streaming: only the plain
  // JSONL entry is run.
  const LID_CASES_PATH = join(
    REPO_ROOT,
    "tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json"
  );
  const LID_CASES = JSON.parse(readFileSync(LID_CASES_PATH, "utf8"));
  assert.equal(LID_CASES.schema_version, 1, "jsonl_language_id_cases.json schema_version");
  assert.ok(LID_CASES.cases.length > 0, "jsonl_language_id_cases.json lists cases");
  const FIXTURE_DIR = join(REPO_ROOT, "tests/fixtures/onnx_io_kinds");
  const piperLines = (stderr) => stderr.split("\n").filter((l) => l.startsWith("piper-plus: "));

  /** Copy the case's model and its patched config into `dir`. */
  function stageModel(lidCase, dir) {
    const modelPath = join(dir, `${lidCase.model}.onnx`);
    copyFileSync(join(FIXTURE_DIR, `${lidCase.model}.onnx`), modelPath);
    const config = JSON.parse(
      readFileSync(join(FIXTURE_DIR, `${lidCase.model}.onnx.json`), "utf8")
    );
    for (const [key, value] of Object.entries(lidCase.config_patch)) {
      if (value === null) {
        delete config[key];
      } else {
        config[key] = value;
      }
    }
    const configPath = `${modelPath}.json`;
    writeFileSync(configPath, JSON.stringify(config));
    return { modelPath, configPath };
  }

  for (const lidCase of LID_CASES.cases) {
    const { result: want, lid, line_prefix: linePrefix } = lidCase.expect;
    // The warning names what the line gave: its language_id (which wins over
    // a "language" code on the same line), else its "language" code
    // ([language_resolution] jsonl_language_code).
    const warningPrefix =
      "language_id" in lidCase.jsonl
        ? "piper-plus: warning: language_id "
        : "piper-plus: warning: language ";
    it(`${lidCase.id}: ${want}${want === "error" ? "" : ` (lid ${lid})`}`, () => {
      const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-lid-"));
      try {
        const { modelPath, configPath } = stageModel(lidCase, dir);
        const out = join(dir, "out.wav");
        const existing = join(dir, "existing.wav");
        const before = Buffer.from("existing contents");
        writeFileSync(existing, before);
        const targets = want === "error" ? [out, existing] : [out];
        for (const target of targets) {
          const result = runCli(null, [lidCase.jsonl], target, configPath, { modelPath });
          if (want === "error") {
            assert.ok(linePrefix, `${lidCase.id}: an error case names its line_prefix`);
            assertCliErrorLine(result, linePrefix);
            assert.equal(result.status, 1, "an input error exits 1");
            assert.equal(result.feeds.length, 0, "no session.run");
            continue;
          }
          assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
          const lines = piperLines(result.stderr);
          if (want === "warn") {
            assert.equal(lines.length, 1, `one warning line:\n${result.stderr}`);
            assert.ok(lines[0].startsWith(warningPrefix), lines[0]);
          } else {
            assert.deepEqual(lines, [], "no warning");
          }
          assert.equal(result.feeds.length, 1, "one session.run");
          assert.ok("lid" in result.feeds[0], "the graph declares lid");
          assert.deepEqual(result.feeds[0].lid.data, [String(lid)], "lid value");
          assert.ok(statSync(target).size > 44, "audio written");
        }
        if (want === "error") {
          assert.equal(existsSync(out), false, "no output file");
          assert.deepEqual(readFileSync(existing), before, "the existing file is unchanged");
        }
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }
});

describe("speaker_embedding width resolved at load from the graph and config.json (Issue #1082)", () => {
  const symbolicCase = FIXTURE.cases.find((c) => c.name === "symbolic-embedding-width");
  const staticCase = FIXTURE.cases.find((c) => c.name === "zero-shot-multilingual-prosody");
  const options = { language: symbolicCase.language };

  it("PiperPlus: a dynamic width takes speaker_embedding_dim, not 192", async () => {
    // The graph computes with 192 values, so a 256-wide feed fails inside
    // onnxruntime; what is checked is the width fed and refused.
    const { piper, runs } = await initializeCase(symbolicCase, {
      configOverride: { speaker_embedding_dim: 256 },
    });
    try {
      assert.ok(runs.length > 0, "warmup ran");
      assert.deepEqual(Array.from(runs[0].speaker_embedding.dims), [1, 256]);
      assert.equal(runs[0].speaker_embedding.data.length, 256);
      runs.length = 0;
      await assert.rejects(
        piper.synthesize("abc", { ...options, speakerEmbedding: callerEmbedding(192) }),
        startsWith(`${WRONG_DIM_PREFIX} (expected 256 values, got 192)`)
      );
      assert.equal(runs.length, 0);
    } finally {
      piper.dispose();
    }
  });

  for (const [testCase, value, code] of [
    [staticCase, 256, "config-dim-mismatch"],
    [staticCase, "192", "invalid-config-dim"],
    [symbolicCase, 0, "invalid-config-dim"],
    [symbolicCase, 192.5, "invalid-config-dim"],
  ]) {
    const prefix = `piper-plus: speaker_embedding: ${code}`;
    it(`PiperPlus: ${testCase.name} with speaker_embedding_dim ${JSON.stringify(value)} fails the load with ${code}`, async () => {
      const runs = [];
      await assert.rejects(
        initializeCase(testCase, { configOverride: { speaker_embedding_dim: value }, runs }),
        startsWith(prefix)
      );
      assert.equal(runs.length, 0, "no warmup run");
    });

    it(`CLI: ${testCase.name} with speaker_embedding_dim ${JSON.stringify(value)} exits 1 with ${code}`, () => {
      const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-dim-"));
      const out = join(dir, "out.wav");
      const configPath = join(dir, "config.json");
      writeFileSync(
        configPath,
        JSON.stringify(caseConfig(testCase, { speaker_embedding_dim: value }))
      );
      try {
        const result = runCli(testCase, [{ phoneme_ids: FIXTURE.phoneme_ids }], out, configPath);
        assertCliErrorLine(result, prefix);
        assert.equal(result.status, 1);
        assert.equal(result.feeds.length, 0, "no session.run");
        assert.equal(existsSync(out), false);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }

  // JSON.parse gives 192.0 as the number 192, so the literal is what is
  // checked: like Python, Go and C++, a non-integer literal is refused.
  /** config.json text of the case with speaker_embedding_dim written as `literal`. */
  function configTextWithDim(testCase, literal) {
    const text = JSON.stringify(caseConfig(testCase, { speaker_embedding_dim: 7 }));
    assert.ok(text.includes('"speaker_embedding_dim":7'));
    return text.replace('"speaker_embedding_dim":7', `"speaker_embedding_dim":${literal}`);
  }
  for (const [testCase, literal] of [
    [staticCase, "192.0"],
    [staticCase, "1.92e2"],
    [symbolicCase, "192.0"],
    [symbolicCase, "192E0"],
  ]) {
    const prefix = "piper-plus: speaker_embedding: invalid-config-dim";
    it(`PiperPlus: ${testCase.name} with speaker_embedding_dim ${literal} in config.json fails the load with invalid-config-dim`, async () => {
      const runs = [];
      await assert.rejects(
        initializeCase(testCase, { configText: configTextWithDim(testCase, literal), runs }),
        startsWith(`${prefix} (config speaker_embedding_dim ${literal} must be a positive integer)`)
      );
      assert.equal(runs.length, 0, "no warmup run");
    });

    it(`CLI: ${testCase.name} with speaker_embedding_dim ${literal} in config.json exits 1 with invalid-config-dim`, () => {
      const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-dim-"));
      const out = join(dir, "out.wav");
      const configPath = join(dir, "config.json");
      writeFileSync(configPath, configTextWithDim(testCase, literal));
      try {
        const result = runCli(testCase, [{ phoneme_ids: FIXTURE.phoneme_ids }], out, configPath);
        assertCliErrorLine(result, prefix);
        assert.equal(result.status, 1);
        assert.equal(result.feeds.length, 0, "no session.run");
        assert.equal(existsSync(out), false);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }

  it("PiperPlus / CLI: the integer literal 192 in config.json still loads", async () => {
    const text = configTextWithDim(staticCase, "192");
    const { piper } = await initializeCase(staticCase, { configText: text });
    piper.dispose();
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-dim-"));
    const configPath = join(dir, "config.json");
    writeFileSync(configPath, text);
    try {
      const result = runCli(
        staticCase,
        [{ phoneme_ids: FIXTURE.phoneme_ids }],
        join(dir, "out.wav"),
        configPath
      );
      assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("CLI: a dynamic width feeds speaker_embedding_dim zeros, not 192", () => {
    const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-dim-"));
    const out = join(dir, "out.wav");
    const configPath = join(dir, "config.json");
    writeFileSync(
      configPath,
      JSON.stringify(caseConfig(symbolicCase, { speaker_embedding_dim: 256 }))
    );
    try {
      const result = runCli(symbolicCase, [{ phoneme_ids: FIXTURE.phoneme_ids }], out, configPath);
      assert.equal(result.feeds.length, 1, result.stderr);
      assert.deepEqual(result.feeds[0].speaker_embedding.dims, [1, 256]);
      assert.equal(result.feeds[0].speaker_embedding.data.length, 256);
      // The 192-wide graph refuses it inside onnxruntime (whose native
      // logger also writes its own line): exit 1.
      assert.equal(result.status, 1, result.stderr);
      assert.match(result.stderr, /^piper-plus: .*Dimension mismatch/m);
      assert.equal(existsSync(out), false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("a speakerEmbedding that is not a Float32Array is wrong-dtype at every entry", () => {
  const testCase = FIXTURE.cases.find((c) => c.name === "zero-shot-multilingual-prosody");
  const options = { language: testCase.language };
  for (const [label, value] of [
    ["an Array", Array.from(callerEmbedding(192))],
    ["a Float64Array", Float64Array.from(callerEmbedding(192))],
  ]) {
    it(`${label} is refused before the session runs`, async () => {
      const { piper, runs } = await initializeCase(testCase);
      try {
        runs.length = 0;
        const calls = [
          () => piper.synthesize("abc", { ...options, speakerEmbedding: value }),
          () => piper.synthesizeStreaming("abc.", { ...options, speakerEmbedding: value }),
          () => piper.synthesizeSsml("<speak>abc</speak>", { ...options, speakerEmbedding: value }),
          () => piper.synthesizeWithVoiceCloning("abc", value, options),
        ];
        for (const call of calls) {
          await assert.rejects(call, (err) => {
            assert.ok(err instanceof TypeError, `TypeError, got ${err}`);
            return startsWith(WRONG_DTYPE_PREFIX)(err);
          });
        }
        assert.equal(runs.length, 0, "no session.run");
      } finally {
        piper.dispose();
      }
    });
  }

  it("synthesizeWithVoiceCloning() without an embedding is wrong-dtype", async () => {
    const { piper, runs } = await initializeCase(testCase);
    try {
      runs.length = 0;
      for (const value of [undefined, null]) {
        await assert.rejects(
          piper.synthesizeWithVoiceCloning("abc", value, options),
          startsWith(WRONG_DTYPE_PREFIX)
        );
      }
      assert.equal(runs.length, 0);
    } finally {
      piper.dispose();
    }
  });
});
