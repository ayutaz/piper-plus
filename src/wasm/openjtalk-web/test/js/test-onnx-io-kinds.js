/**
 * Every ONNX model kind runs through the shipped entry points
 * (docs/spec/onnx-io-signature.toml [runtime_feed]).
 *
 * The cases, models and configs come from tests/fixtures/onnx_io_kinds
 * (built from export_onnx.py by build_fixtures.py). For each case:
 *   - PiperPlus.initialize() (warmup included) and synthesize() /
 *     synthesizeStreaming() / synthesizeSsml() run on real ORT Web (wasm),
 *     with the G2P replaced by the fixture phoneme ids;
 *   - bin/piper-cli.js runs on onnxruntime-node with a phoneme_ids JSONL line.
 * The feeds must match the graph inputs of cases.json (names, dtypes, the
 * declared speaker_embedding width, sid / lid whenever declared), and an
 * audio output that is not float32 must fail with
 * `piper-plus: output: wrong-dtype`.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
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
const DTYPE_ERROR_PREFIX = /^piper-plus: output: wrong-dtype/;
/** The Error's message starts with the contract prefix. */
const DTYPE_ERROR = (err) => err instanceof Error && DTYPE_ERROR_PREFIX.test(err.message);

const BIGINT_TYPES = new Set(["int64"]);

/** Compare one run's feeds with the inputs the case's graph declares. */
function assertFeedsMatchGraph(testCase, feeds, { languageId, embedding }) {
  assert.deepEqual(
    Object.keys(feeds).sort(),
    Object.keys(testCase.inputs).sort(),
    `${testCase.name}: feed exactly the declared inputs`
  );
  for (const [name, decl] of Object.entries(testCase.inputs)) {
    const tensor = feeds[name];
    assert.equal(tensor.type, decl.dtype, `${testCase.name}: ${name} dtype`);
    assert.equal(tensor.dims.length, decl.shape.length, `${testCase.name}: ${name} rank`);
    decl.shape.forEach((dim, i) => {
      if (typeof dim === "number") {
        assert.equal(tensor.dims[i], dim, `${testCase.name}: ${name} dim ${i}`);
      }
    });
  }
  if (feeds.speaker_embedding) {
    assert.deepEqual(feeds.speaker_embedding.dims, [1, testCase.speaker_embedding_dim]);
  }
  if (feeds.speaker_embedding_mask) {
    assert.equal(feeds.speaker_embedding_mask.data[0], embedding ? 1n : 0n);
  }
  if (feeds.sid) {
    assert.equal(feeds.sid.data[0], 0n, `${testCase.name}: sid defaults to 0`);
  }
  if (feeds.lid) {
    assert.ok(BIGINT_TYPES.has(feeds.lid.type));
    assert.equal(feeds.lid.data[0], BigInt(languageId), `${testCase.name}: lid value`);
  }
}

/**
 * Initialize PiperPlus on the case's model through the public entry point,
 * recording every feed and every console.warn (warmup failures are warned).
 */
async function initializeCase(testCase) {
  const bytes = readFileSync(join(REPO_ROOT, testCase.model));
  const config = JSON.parse(readFileSync(join(REPO_ROOT, testCase.config), "utf8"));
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
  globalThis.fetch = async () => ({ ok: true, json: async () => config });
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
  // Only the warmup's own warnings: initialize() also warns when an optional
  // G2P backend (e.g. an unbuilt dist/rust-wasm) is missing.
  return {
    piper,
    runs,
    warnings: warnings.filter((w) => w.includes("warmup")),
    warmupErrors,
  };
}

function assertAudio(samples) {
  assert.ok(samples.length > 0, "audio samples are produced");
  assert.ok(samples.every(Number.isFinite), "audio samples are finite");
}

describe("onnx_io_kinds: PiperPlus public API on real ORT Web", () => {
  for (const testCase of FIXTURE.cases) {
    const options = testCase.language ? { language: testCase.language } : {};
    const languageId = testCase.language_id ?? 0;

    it(`${testCase.name}: initialize (warmup) feeds the graph inputs`, async () => {
      const { piper, runs, warnings, warmupErrors } = await initializeCase(testCase);
      try {
        assert.ok(runs.length > 0, "warmup ran");
        if (testCase.expect === "error") {
          // The warmup must not read the float16 bits as float32 audio: its
          // run fails with the contract error (warned, as warmup failures are).
          assert.equal(runs.length, 1, "warmup stops at the failing run");
          assert.ok(
            warmupErrors.some(DTYPE_ERROR),
            `warmup reports the dtype error: ${warnings.join("\n")}`
          );
        } else {
          assert.deepEqual(warnings, [], "warmup does not fail");
        }
        // Warmup passes no language: lid is 0 when declared.
        assertFeedsMatchGraph(testCase, runs[0], { languageId: 0, embedding: false });
      } finally {
        piper.dispose();
      }
    });

    it(`${testCase.name}: synthesize()`, async () => {
      const { piper, runs } = await initializeCase(testCase);
      try {
        runs.length = 0;
        if (testCase.expect === "error") {
          await assert.rejects(piper.synthesize("abc", options), DTYPE_ERROR);
        } else {
          const result = await piper.synthesize("abc", options);
          assertAudio(result.samples);
        }
        assert.equal(runs.length, 1);
        assertFeedsMatchGraph(testCase, runs[0], { languageId, embedding: false });
      } finally {
        piper.dispose();
      }
    });

    if (testCase.speaker_embedding_dim) {
      it(`${testCase.name}: synthesize() with a speaker embedding`, async () => {
        const { piper, runs } = await initializeCase(testCase);
        try {
          runs.length = 0;
          const speakerEmbedding = new Float32Array(testCase.speaker_embedding_dim).fill(0.05);
          const run = () => piper.synthesize("abc", { ...options, speakerEmbedding });
          if (testCase.expect === "error") {
            await assert.rejects(run, DTYPE_ERROR);
          } else {
            assertAudio((await run()).samples);
          }
          assertFeedsMatchGraph(testCase, runs[0], { languageId, embedding: true });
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
        const run = () =>
          piper.synthesizeStreaming("abc.", {
            ...options,
            onChunk: (chunk) => chunks.push(chunk),
          });
        if (testCase.expect === "error") {
          await assert.rejects(run, DTYPE_ERROR);
        } else {
          await run();
          assert.ok(chunks.length > 0);
          assertAudio(chunks[0]);
        }
        assertFeedsMatchGraph(testCase, runs[0], { languageId, embedding: false });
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
          await assert.rejects(run, DTYPE_ERROR);
        } else {
          assertAudio((await run()).samples);
        }
        assertFeedsMatchGraph(testCase, runs[0], { languageId, embedding: false });
      } finally {
        piper.dispose();
      }
    });
  }
});

describe("onnx_io_kinds: bin/piper-cli.js JSONL phoneme_ids on onnxruntime-node", () => {
  for (const testCase of FIXTURE.cases) {
    // A line without ids, and one with the language's id. Kinds whose graph
    // declares no lid get the config's id for cases.json "language" too: it
    // must not be fed.
    const config = JSON.parse(readFileSync(join(REPO_ROOT, testCase.config), "utf8"));
    const lineLanguageId = testCase.language_id ?? config.language_id_map[testCase.language];
    const lines = [
      { phoneme_ids: FIXTURE.phoneme_ids },
      { phoneme_ids: FIXTURE.phoneme_ids, language_id: lineLanguageId },
    ];
    for (const entry of lines) {
      const label = "language_id" in entry ? "with language_id" : "without ids";
      it(`${testCase.name}: ${label}`, () => {
        const dir = mkdtempSync(join(tmpdir(), "onnx-io-kinds-"));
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
            { input: `${JSON.stringify(entry)}\n`, encoding: "utf8", timeout: 60_000 }
          );
          if (testCase.expect === "error") {
            assert.notEqual(result.status, 0, "fp16 audio output must fail");
            assert.match(result.stderr, /piper-plus: output: wrong-dtype/);
          } else {
            assert.equal(result.status, 0, `stderr:\n${result.stderr}`);
            assert.ok(statSync(out).size > 44, "WAV carries samples");
          }
        } finally {
          rmSync(dir, { recursive: true, force: true });
        }
      });
    }
  }
});
