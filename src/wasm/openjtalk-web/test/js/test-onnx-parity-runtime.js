/**
 * scripts/onnx-parity-runtime.mjs (#1442): the WASM dump of the ONNX
 * compatibility cases. Runs the runner as a child process on a few cases of
 * tests/fixtures/audio-corpus/parity/onnx_compat_cases.json and checks the
 * dump against what scripts/onnx_parity_driver.py validate-dump requires
 * (onnx-compat-dump/1) and the exit codes.
 */

import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  caseEnv,
  languageForIds,
  parseArgs,
  run,
  selectCases,
} from "../../scripts/onnx-parity-runtime.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PACKAGE_DIR = join(__dirname, "..", "..");
const REPO_ROOT = join(PACKAGE_DIR, "..", "..", "..");
const RUNNER = join(PACKAGE_DIR, "scripts", "onnx-parity-runtime.mjs");
const FIXTURE_PATH = join(REPO_ROOT, "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json");
const FIXTURE = JSON.parse(readFileSync(FIXTURE_PATH, "utf8"));

// scripts/onnx_parity_driver.py REPORT_KEYS / CASE_KEYS / CASE_STATUSES.
const REPORT_KEYS = [
  "schema",
  "runtime",
  "runtime_version",
  "ort_version",
  "provider",
  "commit",
  "fixture",
  "fixture_sha256",
  "seed",
  "seed_note",
  "models",
  "cases",
];
const CASE_KEYS = [
  "key",
  "status",
  "reason",
  "wav",
  "timing",
  "sha256",
  "frames",
  "sample_rate",
  "command",
  "env",
  "returncode",
  "seconds",
  "stderr_tail",
];
const CASE_STATUSES = new Set(["ok", "failed", "skipped"]);

// Small graphs (tests/fixtures/onnx_io_kinds), the speaker embedding path,
// a fixed-ID stream and the timing of a text case.
const OK_KEYS = [
  "kinds-multilingual-prosody-default",
  "kinds-zero-shot-multilingual-prosody-with_embedding",
  "kinds-lid-without-language-map-default",
  "streaming-en",
  "e2e-es",
];
// The synthesis API has no speaker id (feature-matrix speaker_select).
const SKIPPED_KEY = "kinds-sid-single-speaker-config-with_speaker_id_1";

function runRunner(args) {
  return spawnSync(process.execPath, [RUNNER, ...args], {
    cwd: REPO_ROOT,
    encoding: "utf8",
    timeout: 300_000,
    env: { ...process.env, GITHUB_SHA: "" },
  });
}

function sha256(path) {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

/** The checks of onnx_parity_driver.load_dump, on a dump directory. */
function checkDump(dir) {
  const report = JSON.parse(readFileSync(join(dir, "report.json"), "utf8"));
  assert.deepEqual(Object.keys(report), REPORT_KEYS);
  assert.equal(report.schema, "onnx-compat-dump/1");
  assert.equal(report.runtime, "wasm");
  assert.equal(report.fixture, "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json");
  assert.equal(report.fixture_sha256, sha256(FIXTURE_PATH));
  assert.equal(report.seed, null);
  assert.match(report.runtime_version, /^piper-plus \d+\.\d+\.\d+/);
  assert.match(report.ort_version, /^\d+\.\d+/);
  const known = new Set(FIXTURE.cases.map((c) => c.key));
  const seen = new Set();
  for (const entry of report.cases) {
    assert.deepEqual(Object.keys(entry), CASE_KEYS, entry.key);
    assert.ok(CASE_STATUSES.has(entry.status), entry.status);
    assert.ok(known.has(entry.key), entry.key);
    assert.ok(!seen.has(entry.key), `${entry.key} twice`);
    seen.add(entry.key);
    assert.ok(Array.isArray(entry.command) && entry.command.every((s) => typeof s === "string"));
    assert.equal(entry.env.PIPER_PLUS_DISABLE_WARMUP, "1");
    if (entry.status !== "ok") {
      assert.equal(typeof entry.reason, "string");
      assert.equal(entry.wav, null);
      continue;
    }
    const wav = join(dir, entry.wav);
    assert.equal(entry.wav, `${entry.key}/audio.wav`);
    assert.equal(sha256(wav), entry.sha256);
    const bytes = readFileSync(wav);
    assert.equal(bytes.toString("ascii", 0, 4), "RIFF");
    assert.equal(bytes.readUInt32LE(24), entry.sample_rate);
    assert.equal(bytes.readUInt32LE(40) / 2, entry.frames);
    assert.ok(entry.frames > 0);
    if (entry.timing !== null) {
      assert.ok(existsSync(join(dir, entry.timing)), entry.timing);
    }
  }
  return report;
}

describe("onnx-parity-runtime.mjs", () => {
  let work;

  before(() => {
    work = mkdtempSync(join(tmpdir(), "onnx-parity-runtime-"));
  });

  after(() => {
    rmSync(work, { recursive: true, force: true });
  });

  it("writes a valid dump and exits 0 when every case is ok", () => {
    const out = join(work, "ok");
    const done = runRunner(["--out", out, "--keys", OK_KEYS.join(","), "--commit", "abc123"]);
    assert.equal(done.status, 0, done.stderr);
    const report = checkDump(out);
    assert.equal(report.commit, "abc123");
    // In the fixture's order, as the driver writes them.
    const order = FIXTURE.cases.map((c) => c.key).filter((key) => OK_KEYS.includes(key));
    assert.deepEqual(
      report.cases.map((e) => [e.key, e.status]),
      order.map((key) => [key, "ok"])
    );
    assert.deepEqual(Object.keys(report.models).sort(), [
      "kinds/lid-without-language-map",
      "kinds/multilingual-prosody",
      "kinds/zero-shot-multilingual-prosody",
      "multilingual-test-medium",
    ]);
    const byKey = Object.fromEntries(report.cases.map((e) => [e.key, e]));
    // The text case writes the phoneme timing the compare job reads.
    assert.equal(byKey["e2e-es"].timing, "e2e-es/timing.json");
    const timing = JSON.parse(readFileSync(join(out, "e2e-es/timing.json"), "utf8"));
    assert.ok(timing.phonemes.length > 0);
    for (const row of timing.phonemes) {
      assert.equal(typeof row.phoneme, "string");
      assert.ok(row.end_ms >= row.start_ms);
    }
    assert.equal(byKey["kinds-multilingual-prosody-default"].timing, null);
    // The embedding changes the audio (it is fed).
    assert.notEqual(
      byKey["kinds-zero-shot-multilingual-prosody-with_embedding"].sha256,
      byKey["kinds-multilingual-prosody-default"].sha256
    );
    // A fixed-ID stream is one chunk: the same audio as the batch case of
    // the same ids (the compare job's same_runtime_as pair).
    assert.equal(byKey["streaming-en"].sample_rate, 22050);
    assert.ok(byKey["streaming-en"].command.includes("api=PiperPlus.synthesizeStreaming"));
  });

  it("records a case the API cannot run as skipped, keeps the report and exits 1", () => {
    const out = join(work, "skipped");
    const keys = ["kinds-multilingual-prosody-default", SKIPPED_KEY];
    const done = runRunner(["--out", out, "--keys", keys.join(",")]);
    assert.equal(done.status, 1, done.stderr);
    assert.match(done.stderr, new RegExp(`1 case\\(s\\) not ok: ${SKIPPED_KEY}`));
    const report = checkDump(out);
    const byKey = Object.fromEntries(report.cases.map((e) => [e.key, e]));
    assert.equal(byKey["kinds-multilingual-prosody-default"].status, "ok");
    assert.equal(byKey[SKIPPED_KEY].status, "skipped");
    assert.match(byKey[SKIPPED_KEY].reason, /speaker_select/);
  });

  it("feeds noise_scale 0, noise_w 0 and each case's length_scale, with no sentence silence", async () => {
    // The conditions of the native dumps (onnx_parity_driver.py run_case,
    // test_the_dump_command_runs_every_case_with_zero_noise): the `scales`
    // tensor of every session.run, recorded per case.
    assert.equal(FIXTURE.defaults.sentence_silence, 0);
    const keys = ["lang-en", "short-ja", "length-ja", "streaming-en", "e2e-es"];
    const runs = new Map();
    let current = null;
    const wrapOrt = (ort) => ({
      ...ort,
      InferenceSession: {
        ...ort.InferenceSession,
        create: async (source, options) => {
          const session = await ort.InferenceSession.create(source, options);
          return new Proxy(session, {
            get(target, prop) {
              if (prop === "run") {
                return (feeds, ...rest) => {
                  runs.get(current).push(Array.from(feeds.scales.data));
                  return target.run(feeds, ...rest);
                };
              }
              const value = Reflect.get(target, prop);
              return typeof value === "function" ? value.bind(target) : value;
            },
          });
        },
      },
    });
    const out = join(work, "scales");
    const code = await run(
      { cases: FIXTURE_PATH, out, keys, groups: null, commit: "x", wasmG2p: work, timeout: 180 },
      {
        wrapOrt,
        quiet: true,
        beforeCase: (c) => {
          current = c.key;
          runs.set(c.key, []);
        },
      }
    );
    assert.equal(code, 0);
    const byKey = Object.fromEntries(FIXTURE.cases.map((c) => [c.key, c]));
    for (const key of keys) {
      const { noise_scale: noise, noise_w: noiseW, length_scale: length } = byKey[key].scales;
      assert.equal(noise, 0, key);
      assert.equal(noiseW, 0, key);
      // One sentence, one inference, no warmup run (PIPER_PLUS_DISABLE_WARMUP);
      // the short-text Strategy B scales 0 to 0 (short-ja).
      assert.deepEqual(runs.get(key), [[0, Math.fround(length), 0]], key);
    }
    assert.equal(byKey["length-ja"].scales.length_scale, 1.3);
    // No silence after the streamed sentence: the same WAV as the batch case
    // of the same ids.
    const report = JSON.parse(readFileSync(join(out, "report.json"), "utf8"));
    const entries = Object.fromEntries(report.cases.map((e) => [e.key, e]));
    assert.equal(entries["streaming-en"].sha256, entries["lang-en"].sha256);
    assert.ok(entries["streaming-en"].command.includes("sentenceSilence=0"));
    // synthesize() puts its default 0.2 s after every sentence (#1503), so
    // the batch and text cases get the fixture's 0 too.
    for (const key of ["lang-en", "e2e-es"]) {
      assert.ok(entries[key].command.includes("sentenceSilence=0"), key);
    }
  });

  it("refuses a dump directory that is not empty (exit 2)", () => {
    const out = join(work, "busy");
    mkdirSync(out);
    writeFileSync(join(out, "left-over"), "");
    const done = runRunner(["--out", out, "--keys", OK_KEYS[0]]);
    assert.equal(done.status, 2);
    assert.match(done.stderr, /is not empty/);
    assert.ok(!existsSync(join(out, "report.json")));
  });

  it("refuses an unknown case key and a missing --out (exit 2)", () => {
    const unknown = runRunner(["--out", join(work, "unknown"), "--keys", "no-such-case"]);
    assert.equal(unknown.status, 2);
    assert.match(unknown.stderr, /unknown case key "no-such-case"/);
    const noOut = runRunner([]);
    assert.equal(noOut.status, 2);
    assert.match(noOut.stderr, /--out is required/);
  });
});

describe("onnx-parity-runtime.mjs helpers", () => {
  it("parses the CLI of runtime-parity-deep.yml", () => {
    const opts = parseArgs(["--cases", FIXTURE_PATH, "--out", "/tmp/x", "--commit", "sha"]);
    assert.equal(opts.cases, FIXTURE_PATH);
    assert.equal(opts.out, "/tmp/x");
    assert.equal(opts.commit, "sha");
    assert.throws(() => parseArgs(["--out", "/tmp/x", "--bogus"]), /unknown argument --bogus/);
    assert.throws(() => parseArgs(["--out"]), /--out needs a value/);
  });

  it("selects cases as the driver does (groups, then keys)", () => {
    const kinds = selectCases(FIXTURE, ["kinds"], null);
    assert.ok(kinds.length > 0 && kinds.every((c) => c.group === "kinds"));
    assert.deepEqual(
      selectCases(FIXTURE, null, ["lang-en", "lang-ja"]).map((c) => c.key),
      ["lang-ja", "lang-en"]
    );
    assert.equal(selectCases(FIXTURE, null, null).length, FIXTURE.cases.length);
  });

  it("builds the case environment like case_env (null removes)", () => {
    const env = caseEnv(
      { PATH: "/bin", PIPER_PLUS_DISABLE_CACHE: "0" },
      { PIPER_PLUS_DISABLE_WARMUP: "1", PIPER_PLUS_DISABLE_CACHE: "1" },
      { PIPER_PLUS_DISABLE_CACHE: null }
    );
    assert.deepEqual(env, { PATH: "/bin", PIPER_PLUS_DISABLE_WARMUP: "1" });
  });

  it("feeds the case's language_id through a code of language_id_map", () => {
    const config = { language_id_map: { ja: 0, en: 1, zh: 2 } };
    // lang-ja-lid1: language ja, language_id 1 -> the code whose id is 1.
    assert.equal(languageForIds({ language_id: 1 }, "ja", config), "en");
    assert.equal(languageForIds({ language_id: 0 }, "ja", config), "ja");
    // No language_id: lid 0, as the native JSONL inputs feed it.
    assert.equal(languageForIds({ language_id: null }, "en", config), "ja");
    assert.throws(() => languageForIds({ language_id: 7 }, "en", config), /no code .* id 7/);
    // Without the map PiperPlus feeds lid 0 and cannot feed another id.
    assert.equal(languageForIds({ language_id: 0 }, null, {}), undefined);
    assert.equal(languageForIds({ language_id: null }, "en", { language_id_map: {} }), undefined);
    assert.throws(() => languageForIds({ language_id: 1 }, null, {}), /without language_id_map/);
  });
});
